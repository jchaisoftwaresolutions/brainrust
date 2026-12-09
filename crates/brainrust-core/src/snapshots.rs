use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{sanitize_vault_name, BrainRustConfig};
use crate::vault::{Vault, VaultStats};

/// Tiered snapshot retention policy (GFS-style) covering 12h, 7d, 2w, and 1mo horizons.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRetentionPolicy {
    /// Minimum spacing in seconds between automatic periodic snapshots (default: 3600 = 1 hour).
    pub min_auto_interval_secs: i64,
    /// Keep recent hourly snapshots within the last N hours (default: 12).
    pub recent_12h_hours: i64,
    /// Keep 1 daily snapshot per day for the last N days (default: 7).
    pub daily_7d_days: i64,
    /// Keep a 2-week horizon anchor snapshot up to N days (default: 14).
    pub biweekly_14d_days: i64,
    /// Keep a 1-month horizon anchor snapshot up to N days (default: 30, with grace up to 45d).
    pub monthly_30d_days: i64,
    /// Maximum unpinned manual / pre-rollback snapshots to keep (default: 24).
    pub max_manual_snapshots: usize,
}

impl Default for SnapshotRetentionPolicy {
    fn default() -> Self {
        Self {
            min_auto_interval_secs: 3600,
            recent_12h_hours: 12,
            daily_7d_days: 7,
            biweekly_14d_days: 14,
            monthly_30d_days: 30,
            max_manual_snapshots: 24,
        }
    }
}

/// Metadata for a single AES-256-GCM encrypted `.brvault` snapshot.
/// Contains zero vault plaintext — only structural counters, integrity hash, and timestamps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub snap_id: String,
    pub vault_name: String,
    pub file_name: String,
    pub created_at: String,
    pub created_at_epoch: i64,
    /// Origin: `"auto"`, `"manual"`, `"pre_rollback"`, or custom note.
    pub reason: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub hot_chunks: i64,
    pub cold_chunks: i64,
    pub tombstoned_chunks: i64,
    pub human_overrides: i64,
    #[serde(default)]
    pub pinned: bool,
    /// Assigned retention buckets computed during pruning (`12h`, `7d`, `2w`, `1mo`, `manual`, `pre_rollback`, `pinned`).
    #[serde(default)]
    pub buckets: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SnapshotManifest {
    vault_name: String,
    snapshots: Vec<SnapshotMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotCreateOutcome {
    pub created: bool,
    pub skipped_reason: Option<String>,
    pub snapshot: Option<SnapshotMeta>,
    pub pruned_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackOutcome {
    pub vault_name: String,
    pub restored_snap_id: String,
    pub restored_created_at: String,
    pub safety_snap_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonRecommendations {
    pub last_12h: Option<String>,
    pub d7: Option<String>,
    pub w2: Option<String>,
    pub mo1: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotListResponse {
    pub vault_name: String,
    pub snapshots: Vec<SnapshotMeta>,
    pub horizons: HorizonRecommendations,
}

pub fn snapshots_root_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("snapshots")
}

pub fn vault_snapshots_dir(data_dir: &Path, vault_name: &str) -> Result<PathBuf> {
    let clean = sanitize_vault_name(vault_name)?;
    Ok(snapshots_root_dir(data_dir).join(clean))
}

fn manifest_path(dir: &Path) -> PathBuf {
    dir.join("manifest.json")
}

fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read file for hashing: {}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok((hex::encode(hasher.finalize()), bytes.len() as u64))
}

fn load_manifest(dir: &Path, vault_name: &str) -> Result<SnapshotManifest> {
    let p = manifest_path(dir);
    if !p.exists() {
        return Ok(SnapshotManifest {
            vault_name: vault_name.to_string(),
            snapshots: Vec::new(),
        });
    }
    let raw = std::fs::read_to_string(&p)
        .with_context(|| format!("Failed to read snapshot manifest {}", p.display()))?;
    let mut m: SnapshotManifest = serde_json::from_str(&raw).unwrap_or_else(|_| SnapshotManifest {
        vault_name: vault_name.to_string(),
        snapshots: Vec::new(),
    });
    if m.vault_name.is_empty() {
        m.vault_name = vault_name.to_string();
    }
    // Filter out any manifest entries whose encrypted file was manually deleted
    m.snapshots.retain(|s| dir.join(&s.file_name).exists());
    Ok(m)
}

fn save_manifest(dir: &Path, manifest: &SnapshotManifest) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let p = manifest_path(dir);
    let tmp = dir.join("manifest.json.tmp");
    let json = serde_json::to_string_pretty(manifest)?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

/// Create an encrypted point-in-time snapshot of `<data_dir>/vaults/<vault_name>.brvault`.
///
/// For `reason == "auto"`, skips creating a duplicate snapshot if the vault file's SHA-256 is
/// identical to the latest snapshot OR if `min_auto_interval_secs` has not elapsed yet.
pub fn create_vault_snapshot(
    data_dir: &Path,
    vault_name: &str,
    reason: &str,
    pinned: bool,
    stats: Option<&VaultStats>,
    now_epoch_override: Option<i64>,
    policy: &SnapshotRetentionPolicy,
) -> Result<SnapshotCreateOutcome> {
    let clean = sanitize_vault_name(vault_name)?;
    let src_path = BrainRustConfig::vault_path(data_dir, &clean)?;
    if !src_path.exists() {
        bail!("Vault '{clean}' does not exist at {}", src_path.display());
    }

    let snap_dir = vault_snapshots_dir(data_dir, &clean)?;
    std::fs::create_dir_all(&snap_dir)?;
    let mut manifest = load_manifest(&snap_dir, &clean)?;
    manifest
        .snapshots
        .sort_by(|a, b| b.created_at_epoch.cmp(&a.created_at_epoch));

    let now_epoch = now_epoch_override.unwrap_or_else(|| Utc::now().timestamp());
    let now_dt: DateTime<Utc> =
        DateTime::from_timestamp(now_epoch, 0).unwrap_or_else(Utc::now);

    let (sha256, size_bytes) = sha256_file(&src_path)?;
    let is_auto = reason.eq_ignore_ascii_case("auto");

    if is_auto {
        if let Some(latest) = manifest.snapshots.first() {
            if latest.sha256 == sha256 {
                return Ok(SnapshotCreateOutcome {
                    created: false,
                    skipped_reason: Some("Vault unchanged since latest snapshot".to_string()),
                    snapshot: None,
                    pruned_count: 0,
                });
            }
            if now_epoch - latest.created_at_epoch < policy.min_auto_interval_secs {
                return Ok(SnapshotCreateOutcome {
                    created: false,
                    skipped_reason: Some("Minimum auto-snapshot interval not reached".to_string()),
                    snapshot: None,
                    pruned_count: 0,
                });
            }
        }
    }

    let short_uid = &uuid::Uuid::new_v4().simple().to_string()[..6];
    let ts_slug = now_dt.format("%Y%m%dT%H%M%SZ");
    let snap_id = format!("snap:{ts_slug}-{short_uid}");
    let file_name = format!("{ts_slug}-{short_uid}.brvault");
    let tmp_dest = snap_dir.join(format!("{file_name}.tmp"));
    let final_dest = snap_dir.join(&file_name);

    std::fs::copy(&src_path, &tmp_dest).with_context(|| {
        format!(
            "Failed to copy encrypted vault {} to snapshot {}",
            src_path.display(),
            tmp_dest.display()
        )
    })?;
    std::fs::rename(&tmp_dest, &final_dest)?;

    let meta = SnapshotMeta {
        snap_id,
        vault_name: clean.clone(),
        file_name,
        created_at: now_dt.to_rfc3339(),
        created_at_epoch: now_epoch,
        reason: if reason.trim().is_empty() {
            "manual".to_string()
        } else {
            reason.trim().to_string()
        },
        size_bytes,
        sha256,
        hot_chunks: stats.map(|s| s.active_hot_chunks).unwrap_or(0),
        cold_chunks: stats.map(|s| s.active_cold_chunks).unwrap_or(0),
        tombstoned_chunks: stats.map(|s| s.tombstoned_chunks).unwrap_or(0),
        human_overrides: stats.map(|s| s.human_overrides).unwrap_or(0),
        pinned,
        buckets: Vec::new(),
    };

    manifest.snapshots.push(meta.clone());
    let pruned_count = prune_snapshots_in_place(&snap_dir, &mut manifest, now_epoch, policy);
    save_manifest(&snap_dir, &manifest)?;

    let saved_meta = manifest
        .snapshots
        .iter()
        .find(|s| s.snap_id == meta.snap_id)
        .cloned()
        .unwrap_or(meta);

    Ok(SnapshotCreateOutcome {
        created: true,
        skipped_reason: None,
        snapshot: Some(saved_meta),
        pruned_count,
    })
}

/// Apply tiered retention across `12h`, `7d`, `2w`, and `1mo` horizons while keeping pinned,
/// manual, and `pre_rollback` safety snapshots up to `max_manual_snapshots`.
fn prune_snapshots_in_place(
    snap_dir: &Path,
    manifest: &mut SnapshotManifest,
    now_epoch: i64,
    policy: &SnapshotRetentionPolicy,
) -> usize {
    const HOUR: i64 = 3600;
    const DAY: i64 = 86400;

    // Sort newest first
    manifest
        .snapshots
        .sort_by(|a, b| b.created_at_epoch.cmp(&a.created_at_epoch));

    let mut tags_by_id: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut keep_ids: BTreeSet<String> = BTreeSet::new();

    // 1. Always keep pinned snapshots and the single newest snapshot
    if let Some(newest) = manifest.snapshots.first() {
        keep_ids.insert(newest.snap_id.clone());
        tags_by_id
            .entry(newest.snap_id.clone())
            .or_default()
            .insert("latest".to_string());
    }
    for s in &manifest.snapshots {
        if s.pinned {
            keep_ids.insert(s.snap_id.clone());
            tags_by_id
                .entry(s.snap_id.clone())
                .or_default()
                .insert("pinned".to_string());
        }
    }

    // 2. Keep up to `max_manual_snapshots` non-auto snapshots (manual / pre_rollback)
    let mut manual_kept = 0usize;
    for s in &manifest.snapshots {
        if !s.reason.eq_ignore_ascii_case("auto") {
            if manual_kept < policy.max_manual_snapshots {
                keep_ids.insert(s.snap_id.clone());
                let tag = if s.reason.eq_ignore_ascii_case("pre_rollback") {
                    "pre_rollback"
                } else {
                    "manual"
                };
                tags_by_id
                    .entry(s.snap_id.clone())
                    .or_default()
                    .insert(tag.to_string());
                manual_kept += 1;
            }
        }
    }

    // 3. Last 12 hours: keep at most 1 snapshot per hour slot (0..12h)
    let mut seen_12h_hours: BTreeSet<i64> = BTreeSet::new();
    for s in &manifest.snapshots {
        let age = (now_epoch - s.created_at_epoch).max(0);
        if age <= policy.recent_12h_hours * HOUR {
            let hour_slot = age / HOUR;
            if seen_12h_hours.insert(hour_slot) {
                keep_ids.insert(s.snap_id.clone());
                tags_by_id
                    .entry(s.snap_id.clone())
                    .or_default()
                    .insert("12h".to_string());
            }
        }
    }

    // 4. Last 7 days: keep 1 snapshot per day bucket (day 1..=7)
    let mut seen_7d_days: BTreeSet<i64> = BTreeSet::new();
    for s in &manifest.snapshots {
        let age = (now_epoch - s.created_at_epoch).max(0);
        if age > policy.recent_12h_hours * HOUR && age <= policy.daily_7d_days * DAY {
            let day_slot = age / DAY;
            if seen_7d_days.insert(day_slot) {
                keep_ids.insert(s.snap_id.clone());
                tags_by_id
                    .entry(s.snap_id.clone())
                    .or_default()
                    .insert("7d".to_string());
            }
        }
    }

    // 5. 2-week horizon (7d < age <= 14d): keep the snapshot closest to 14 days (oldest in 7..14d)
    if let Some(s) = manifest
        .snapshots
        .iter()
        .filter(|s| {
            let age = (now_epoch - s.created_at_epoch).max(0);
            age > policy.daily_7d_days * DAY && age <= policy.biweekly_14d_days * DAY
        })
        .min_by_key(|s| ((now_epoch - s.created_at_epoch) - policy.biweekly_14d_days * DAY).abs())
    {
        keep_ids.insert(s.snap_id.clone());
        tags_by_id
            .entry(s.snap_id.clone())
            .or_default()
            .insert("2w".to_string());
    }

    // 6. 1-month horizon (14d < age <= 45d): keep the snapshot closest to 30 days
    if let Some(s) = manifest
        .snapshots
        .iter()
        .filter(|s| {
            let age = (now_epoch - s.created_at_epoch).max(0);
            age > policy.biweekly_14d_days * DAY && age <= (policy.monthly_30d_days + 15) * DAY
        })
        .min_by_key(|s| ((now_epoch - s.created_at_epoch) - policy.monthly_30d_days * DAY).abs())
    {
        keep_ids.insert(s.snap_id.clone());
        tags_by_id
            .entry(s.snap_id.clone())
            .or_default()
            .insert("1mo".to_string());
    }

    let mut pruned = 0usize;
    let mut kept = Vec::with_capacity(manifest.snapshots.len());
    for mut s in manifest.snapshots.drain(..) {
        if keep_ids.contains(&s.snap_id) {
            s.buckets = tags_by_id
                .remove(&s.snap_id)
                .map(|set| set.into_iter().collect())
                .unwrap_or_default();
            kept.push(s);
        } else {
            let p = snap_dir.join(&s.file_name);
            let _ = std::fs::remove_file(&p);
            pruned += 1;
        }
    }
    manifest.snapshots = kept;
    pruned
}

/// Pick the best matching snapshot for a horizon shortcut (`12h`, `7d`, `2w`, `1mo`)
/// based on target age from `now_epoch`.
fn best_snapshot_for_horizon(
    snapshots: &[SnapshotMeta],
    now_epoch: i64,
    target_age_secs: i64,
    max_age_secs: i64,
) -> Option<String> {
    snapshots
        .iter()
        .filter(|s| {
            let age = (now_epoch - s.created_at_epoch).max(0);
            age <= max_age_secs
        })
        .min_by_key(|s| ((now_epoch - s.created_at_epoch) - target_age_secs).abs())
        .map(|s| s.snap_id.clone())
}

pub fn list_vault_snapshots(data_dir: &Path, vault_name: &str) -> Result<SnapshotListResponse> {
    let clean = sanitize_vault_name(vault_name)?;
    let snap_dir = vault_snapshots_dir(data_dir, &clean)?;
    let mut manifest = load_manifest(&snap_dir, &clean)?;
    manifest
        .snapshots
        .sort_by(|a, b| b.created_at_epoch.cmp(&a.created_at_epoch));

    let now = Utc::now().timestamp();
    let horizons = HorizonRecommendations {
        last_12h: best_snapshot_for_horizon(&manifest.snapshots, now, 12 * 3600, 24 * 3600),
        d7: best_snapshot_for_horizon(&manifest.snapshots, now, 7 * 86400, 10 * 86400),
        w2: best_snapshot_for_horizon(&manifest.snapshots, now, 14 * 86400, 21 * 86400),
        mo1: best_snapshot_for_horizon(&manifest.snapshots, now, 30 * 86400, 60 * 86400),
    };

    Ok(SnapshotListResponse {
        vault_name: clean,
        snapshots: manifest.snapshots,
        horizons,
    })
}

/// Resolve either an explicit `snap:...` ID or a horizon shortcut (`12h`, `7d`, `1w`, `2w`, `1mo`, `30d`).
pub fn resolve_snapshot_target(
    data_dir: &Path,
    vault_name: &str,
    target: &str,
) -> Result<SnapshotMeta> {
    let clean = sanitize_vault_name(vault_name)?;
    let list = list_vault_snapshots(data_dir, &clean)?;
    if list.snapshots.is_empty() {
        bail!("No snapshots exist yet for vault '{clean}'");
    }

    let t = target.trim();
    if let Some(exact) = list.snapshots.iter().find(|s| s.snap_id == t) {
        return Ok(exact.clone());
    }

    let resolved_id = match t.to_ascii_lowercase().as_str() {
        "12h" | "12hr" | "last12h" | "last_12h" => list.horizons.last_12h,
        "7d" | "1w" | "1wk" | "week" => list.horizons.d7,
        "2w" | "2wk" | "14d" => list.horizons.w2,
        "1mo" | "30d" | "month" => list.horizons.mo1,
        "latest" | "last" => list.snapshots.first().map(|s| s.snap_id.clone()),
        _ => None,
    };

    if let Some(id) = resolved_id {
        if let Some(found) = list.snapshots.into_iter().find(|s| s.snap_id == id) {
            return Ok(found);
        }
    }

    bail!("Snapshot target '{target}' not found for vault '{clean}'")
}

/// Roll back `<data_dir>/vaults/<vault_name>.brvault` to `target` (`snap:...` or `12h`/`7d`/`2w`/`1mo`).
///
/// IMPORTANT: Caller must ensure no live SQLite `Vault` handle is open on `<vault_name>.brvault`
/// before calling this function (especially on Windows). Automatically creates a `"pre_rollback"`
/// safety snapshot first so the rollback itself can be reversed!
pub fn rollback_vault_file(
    data_dir: &Path,
    vault_name: &str,
    target: &str,
    master_key: &[u8; 32],
    current_stats: Option<&VaultStats>,
) -> Result<RollbackOutcome> {
    let clean = sanitize_vault_name(vault_name)?;
    let target_meta = resolve_snapshot_target(data_dir, &clean, target)?;
    let snap_dir = vault_snapshots_dir(data_dir, &clean)?;
    let snap_file = snap_dir.join(&target_meta.file_name);

    if !snap_file.exists() {
        bail!(
            "Snapshot file missing on disk: {}",
            snap_file.display()
        );
    }

    // 1. Verify SHA-256 integrity and decryptability with the active master key BEFORE touching live vault
    let (actual_sha, _) = sha256_file(&snap_file)?;
    if actual_sha != target_meta.sha256 {
        bail!(
            "Snapshot '{}' failed SHA-256 integrity verification (expected {}, got {})",
            target_meta.snap_id,
            target_meta.sha256,
            actual_sha
        );
    }
    {
        let _verified = Vault::open_existing(&snap_file, master_key).with_context(|| {
            format!(
                "Snapshot '{}' could not be decrypted with the current master key",
                target_meta.snap_id
            )
        })?;
    }

    // 2. Take an automatic `pre_rollback` safety snapshot of the current vault state
    let policy = SnapshotRetentionPolicy::default();
    let safety = create_vault_snapshot(
        data_dir,
        &clean,
        "pre_rollback",
        false,
        current_stats,
        None,
        &policy,
    )?;

    // 3. Atomically replace live `.brvault` with the verified encrypted snapshot
    let live_path = BrainRustConfig::vault_path(data_dir, &clean)?;
    let tmp_restore = live_path.with_extension("brvault.restore_tmp");
    std::fs::copy(&snap_file, &tmp_restore).with_context(|| {
        format!(
            "Failed to stage snapshot {} for restore",
            snap_file.display()
        )
    })?;

    // Remove any leftover SQLite journal sidecar before swapping
    let journal_path = PathBuf::from(format!("{}-journal", live_path.display()));
    if journal_path.exists() {
        let _ = std::fs::remove_file(&journal_path);
    }

    #[cfg(windows)]
    {
        if live_path.exists() {
            std::fs::remove_file(&live_path).with_context(|| {
                format!(
                    "Failed to replace live vault {} (ensure no open handle remains)",
                    live_path.display()
                )
            })?;
        }
    }
    std::fs::rename(&tmp_restore, &live_path).with_context(|| {
        format!(
            "Failed to move restored snapshot into {}",
            live_path.display()
        )
    })?;

    Ok(RollbackOutcome {
        vault_name: clean,
        restored_snap_id: target_meta.snap_id,
        restored_created_at: target_meta.created_at,
        safety_snap_id: safety.snapshot.map(|s| s.snap_id),
    })
}

pub fn delete_vault_snapshot(data_dir: &Path, vault_name: &str, snap_id: &str) -> Result<bool> {
    let clean = sanitize_vault_name(vault_name)?;
    let snap_dir = vault_snapshots_dir(data_dir, &clean)?;
    let mut manifest = load_manifest(&snap_dir, &clean)?;
    let before = manifest.snapshots.len();
    let mut removed_file: Option<String> = None;
    manifest.snapshots.retain(|s| {
        if s.snap_id == snap_id {
            removed_file = Some(s.file_name.clone());
            false
        } else {
            true
        }
    });
    if let Some(f) = removed_file {
        let _ = std::fs::remove_file(snap_dir.join(f));
        save_manifest(&snap_dir, &manifest)?;
    }
    Ok(manifest.snapshots.len() < before)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto_vfs::BRVAULT_MAGIC;
    use crate::embeddings::MemoryModels;
    use crate::sanitation::{ChunkContext, Temperature, TrustTier};
    use crate::vault::{CallerContext, VaultInitMeta, VaultKind};
    use tempfile::tempdir;

    #[tokio::test]
    async fn encrypted_snapshot_rollback_and_pre_rollback_recovery_round_trip() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path();
        std::fs::create_dir_all(BrainRustConfig::vaults_dir(data_dir))?;
        let vault_path = BrainRustConfig::vault_path(data_dir, "personal")?;
        let key = [0x33u8; 32];
        let models = MemoryModels::deterministic(64);
        let caller = CallerContext::default();
        let policy = SnapshotRetentionPolicy::default();

        let meta = VaultInitMeta {
            vault_name: "personal".to_string(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: "det-64".to_string(),
            vector_dims: 64,
        };

        // Stage v1 fact and take manual snapshot
        let stats_v1 = {
            let mut vault = Vault::open_or_create(&vault_path, &key, &meta)?;
            let ctx = ChunkContext {
                project_id: "alpha".to_string(),
                trust_tier: TrustTier::TierA,
                temperature: Temperature::Hot,
                ..Default::default()
            };
            vault
                .stage_note(
                    "V1_FACT: Primary DNS server is 10.0.0.53.",
                    &ctx,
                    &caller,
                    &models,
                )
                .await?;
            vault.stats()?
        };

        let snap1 = create_vault_snapshot(
            data_dir,
            "personal",
            "manual",
            false,
            Some(&stats_v1),
            None,
            &policy,
        )?;
        assert!(snap1.created);
        let snap1_meta = snap1.snapshot.unwrap();

        // Confirm snapshot file on disk is AES-256-GCM encrypted (BRVAULT1 header, zero plaintext)
        let snap_bytes =
            std::fs::read(vault_snapshots_dir(data_dir, "personal")?.join(&snap1_meta.file_name))?;
        assert!(snap_bytes.starts_with(BRVAULT_MAGIC));
        assert!(!snap_bytes
            .windows(b"V1_FACT".len())
            .any(|w| w == b"V1_FACT"));

        // Stage v2 fact (simulating unwanted/corrupted memory additions)
        let stats_v2 = {
            let mut vault = Vault::open_existing(&vault_path, &key)?;
            let ctx = ChunkContext {
                project_id: "alpha".to_string(),
                ..Default::default()
            };
            vault
                .stage_note(
                    "V2_MISTAKE: Bad hallucinated config entry 99.99.99.99.",
                    &ctx,
                    &caller,
                    &models,
                )
                .await?;
            vault.stats()?
        };
        assert_eq!(stats_v2.active_hot_chunks, 2);

        // Roll back to snap1 -> V2_MISTAKE vanishes and a pre_rollback safety snapshot is minted
        let rb = rollback_vault_file(
            data_dir,
            "personal",
            &snap1_meta.snap_id,
            &key,
            Some(&stats_v2),
        )?;
        assert_eq!(rb.restored_snap_id, snap1_meta.snap_id);
        let safety_id = rb.safety_snap_id.expect("pre_rollback safety snapshot");

        {
            let vault = Vault::open_existing(&vault_path, &key)?;
            assert_eq!(vault.stats()?.active_hot_chunks, 1);
        }

        // Roll forward to the pre_rollback safety snapshot -> V2 is back!
        rollback_vault_file(data_dir, "personal", &safety_id, &key, None)?;
        {
            let vault = Vault::open_existing(&vault_path, &key)?;
            assert_eq!(vault.stats()?.active_hot_chunks, 2);
        }

        Ok(())
    }

    #[test]
    fn tiered_retention_preserves_12h_7d_2w_and_1mo_anchors() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path();
        std::fs::create_dir_all(BrainRustConfig::vaults_dir(data_dir))?;
        let vault_path = BrainRustConfig::vault_path(data_dir, "shared")?;
        let policy = SnapshotRetentionPolicy::default();

        let now = 1_800_000_000i64;
        // Create synthetic snapshots spanning 35 days back, changing file bytes each time
        let ages_hours = [
            35 * 24,
            30 * 24, // 1mo anchor
            25 * 24,
            18 * 24,
            14 * 24, // 2w anchor
            10 * 24,
            7 * 24,  // 7d anchor
            5 * 24,
            3 * 24,
            2 * 24,
            24,
            10,      // within 12h
            6,       // within 12h
            2,       // within 12h
            0,       // latest
        ];

        for (idx, h) in ages_hours.iter().enumerate() {
            std::fs::write(&vault_path, format!("BRVAULT1-MOCK-PAYLOAD-{idx}"))?;
            let epoch = now - (*h * 3600);
            let res = create_vault_snapshot(
                data_dir,
                "shared",
                "auto",
                false,
                None,
                Some(epoch),
                &policy,
            )?;
            assert!(res.created);
        }

        // Run final prune at `now`
        let snap_dir = vault_snapshots_dir(data_dir, "shared")?;
        let mut manifest = load_manifest(&snap_dir, "shared")?;
        let _ = prune_snapshots_in_place(&snap_dir, &mut manifest, now, &policy);

        let all_buckets: BTreeSet<String> = manifest
            .snapshots
            .iter()
            .flat_map(|s| s.buckets.iter().cloned())
            .collect();
        assert!(all_buckets.contains("12h"), "must retain 12h bucket");
        assert!(all_buckets.contains("7d"), "must retain 7d bucket");
        assert!(all_buckets.contains("2w"), "must retain 2w bucket");
        assert!(all_buckets.contains("1mo"), "must retain 1mo bucket");
        // Intermediate redundant snapshots between 14d..30d (25d, 18d) should be pruned
        assert!(
            manifest.snapshots.len() < ages_hours.len(),
            "redundant intermediate snapshots should be pruned"
        );
        Ok(())
    }
}
