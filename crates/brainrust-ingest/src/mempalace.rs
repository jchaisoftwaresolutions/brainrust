use anyhow::{Context, Result};
use brainrust_core::{
    chunk_sanitized_text, sanitize_text, CallerContext, ChunkContext, ManifestEntry, MemoryModels,
    MutationDelta, SanitationOutcome, Temperature, TrustTier, Vault,
};
use chrono::{DateTime, NaiveDate, NaiveDateTime, TimeZone, Utc};
use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const MPESC_PREFIX: &str = "\x01mpesc:";
static RE_MPESC_SEQ: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\(\\|0|u([0-9A-Fa-f]{4}))").unwrap());

#[derive(Debug, Clone)]
pub struct MemPalaceImportOptions {
    pub user_id: String,
    pub agent_id: String,
    pub dry_run: bool,
    pub default_cold: bool,
}

impl Default for MemPalaceImportOptions {
    fn default() -> Self {
        Self {
            user_id: "local".to_string(),
            agent_id: "mempalace-import".to_string(),
            dry_run: false,
            default_cold: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemPalaceImportStats {
    pub source_path: String,
    pub dry_run: bool,
    pub chroma_drawers: usize,
    pub sqlite_exact_drawers: usize,
    pub kg_active_triples: usize,
    pub kg_historical_triples: usize,
    pub diary_entries: usize,
    pub identity_records: usize,
    pub markdown_drawers: usize,
    pub wings: Vec<String>,
    pub rooms_count: usize,
    pub records_imported: usize,
    pub records_skipped_existing: usize,
    pub chunks_created: usize,
    pub secrets_redacted: usize,
    pub secrets_rejected: usize,
    pub tx_id: Option<String>,
}

#[derive(Debug, Clone)]
struct ExtractedRecord {
    kind: &'static str,
    record_id: String,
    text: String,
    project_id: String,
    wing: Option<String>,
    room: Option<String>,
    temperature: Temperature,
    trust_tier: TrustTier,
    source_file: Option<String>,
    source_span: Option<String>,
    timestamp_utc: DateTime<Utc>,
    agent_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceBucket {
    Chroma,
    SqliteExact,
    KgActive,
    KgHistorical,
    Diary,
    Identity,
    Markdown,
}

/// Discover an existing MemPalace installation path automatically.
/// Checks explicit path, `<hermes_home>/mempalace.json`, `MEMPALACE_PALACE_PATH`,
/// `~/.mempalace/config.json`, `~/.config/mempalace/config.json`, and default `~/.mempalace/palace`.
pub fn discover_mempalace_path(
    explicit: Option<&Path>,
    hermes_home: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        anyhow::bail!("Specified MemPalace path does not exist: {}", p.display());
    }

    let home = dirs::home_dir();

    // 1. <hermes_home>/mempalace.json
    let hermes_dir = hermes_home
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HERMES_HOME").filter(|s| !s.is_empty()).map(PathBuf::from))
        .or_else(|| home.as_ref().map(|h| h.join(".hermes")));
    if let Some(hd) = &hermes_dir {
        if let Some(p) = read_palace_path_from_json(&hd.join("mempalace.json")) {
            if p.exists() {
                return Ok(p);
            }
        }
    }

    // 2. MEMPALACE_PALACE_PATH env var
    if let Ok(env_p) = std::env::var("MEMPALACE_PALACE_PATH") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = expand_tilde(trimmed, home.as_deref());
            if p.exists() {
                return Ok(p);
            }
        }
    }

    // 3. ~/.mempalace/config.json or ~/.config/mempalace/config.json
    if let Some(h) = &home {
        for cfg in [
            h.join(".mempalace").join("config.json"),
            h.join(".config").join("mempalace").join("config.json"),
        ] {
            if let Some(p) = read_palace_path_from_json(&cfg) {
                if p.exists() {
                    return Ok(p);
                }
            }
        }
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            let xp = PathBuf::from(xdg).join("mempalace").join("config.json");
            if let Some(p) = read_palace_path_from_json(&xp) {
                if p.exists() {
                    return Ok(p);
                }
            }
        }

        // 4. Default ~/.mempalace/palace or ~/.mempalace
        let default_palace = h.join(".mempalace").join("palace");
        if default_palace.exists() {
            return Ok(default_palace);
        }
        let state_home = h.join(".mempalace");
        if state_home.join("chroma.sqlite3").exists()
            || state_home.join("sqlite_exact.sqlite3").exists()
            || state_home.join("knowledge_graph.sqlite3").exists()
            || state_home.join("diary.jsonl").exists()
        {
            return Ok(state_home);
        }
    }

    anyhow::bail!(
        "Could not locate a MemPalace store automatically. Pass the palace directory or `mempalace export` folder explicitly."
    )
}

fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(h) = home {
            return h.join(rest);
        }
    }
    PathBuf::from(raw)
}

fn read_palace_path_from_json(path: &Path) -> Option<PathBuf> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let palace = val.get("palace_path")?.as_str()?.trim();
    if palace.is_empty() {
        return None;
    }
    Some(expand_tilde(palace, dirs::home_dir().as_deref()))
}

/// Import MemPalace drawers (Chroma SQLite or sqlite_exact), Knowledge Graph triples,
/// diary/identity files, or a `mempalace export` Markdown directory into a BrainRust Vault.
/// Never modifies the source MemPalace files; logs one reversible batch ledger transaction.
pub async fn import_mempalace(
    vault: &mut Vault,
    source_path: &Path,
    options: &MemPalaceImportOptions,
    models: &MemoryModels,
) -> Result<MemPalaceImportStats> {
    let canonical_source =
        std::fs::canonicalize(source_path).unwrap_or_else(|_| source_path.to_path_buf());
    let mut stats = MemPalaceImportStats {
        source_path: canonical_source.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };

    let caller = CallerContext {
        user_id: options.user_id.clone(),
        agent_id: options.agent_id.clone(),
        inference_locality: brainrust_core::InferenceLocality::Local,
    };

    let mut collected: Vec<(SourceBucket, ExtractedRecord)> = Vec::new();
    let default_temp = if options.default_cold {
        Temperature::Cold
    } else {
        Temperature::Hot
    };

    if canonical_source.is_file() {
        extract_from_single_file(&canonical_source, default_temp, &options.agent_id, &mut collected)?;
    } else if canonical_source.is_dir() {
        let chroma_db = canonical_source.join("chroma.sqlite3");
        if chroma_db.is_file() {
            extract_chroma_sqlite(&chroma_db, default_temp, &options.agent_id, &mut collected)?;
        }

        let exact_db = canonical_source.join("sqlite_exact.sqlite3");
        if exact_db.is_file() {
            extract_sqlite_exact(&exact_db, default_temp, &options.agent_id, &mut collected)?;
        }

        // Knowledge Graph may live inside the palace folder or its ~/.mempalace parent
        let mut kg_candidates = vec![canonical_source.join("knowledge_graph.sqlite3")];
        if let Some(parent) = canonical_source.parent() {
            let parent_kg = parent.join("knowledge_graph.sqlite3");
            if !kg_candidates.contains(&parent_kg) {
                kg_candidates.push(parent_kg);
            }
        }
        if let Some(h) = dirs::home_dir() {
            let legacy_kg = h.join(".mempalace").join("knowledge_graph.sqlite3");
            if !kg_candidates.iter().any(|p| paths_equal(p, &legacy_kg)) {
                kg_candidates.push(legacy_kg);
            }
        }
        let mut seen_kg = HashSet::new();
        for kg_path in kg_candidates {
            if kg_path.is_file() {
                let c = std::fs::canonicalize(&kg_path).unwrap_or(kg_path);
                if seen_kg.insert(c.clone()) {
                    extract_knowledge_graph(&c, &options.agent_id, &mut collected)?;
                }
            }
        }

        // Diary and identity in palace folder or parent state home
        let mut aux_dirs = vec![canonical_source.clone()];
        if let Some(parent) = canonical_source.parent() {
            aux_dirs.push(parent.to_path_buf());
        }
        let mut seen_aux = HashSet::new();
        for dir in aux_dirs {
            let diary = dir.join("diary.jsonl");
            if diary.is_file() {
                let c = std::fs::canonicalize(&diary).unwrap_or(diary);
                if seen_aux.insert(c.clone()) {
                    extract_diary_jsonl(&c, default_temp, &options.agent_id, &mut collected)?;
                }
            }
            let ident = dir.join("identity.txt");
            if ident.is_file() {
                let c = std::fs::canonicalize(&ident).unwrap_or(ident);
                if seen_aux.insert(c.clone()) {
                    extract_identity_txt(&c, &options.agent_id, &mut collected)?;
                }
            }
        }

        // If no native DB existed directly in directory, also parse `mempalace export` wing/room Markdown trees
        if !chroma_db.is_file() && !exact_db.is_file() {
            extract_markdown_export(&canonical_source, default_temp, &options.agent_id, &mut collected)?;
        }
    } else {
        anyhow::bail!(
            "MemPalace source does not exist: {}",
            canonical_source.display()
        );
    }

    let mut wings_set: BTreeSet<String> = BTreeSet::new();
    let mut rooms_set: HashSet<(String, String)> = HashSet::new();
    let mut batch_delta = MutationDelta::default();
    let mut pending_chunks = Vec::new();
    let mut pending_manifests: Vec<(ManifestEntry, Vec<usize>)> = Vec::new();

    for (bucket, rec) in collected {
        match bucket {
            SourceBucket::Chroma => stats.chroma_drawers += 1,
            SourceBucket::SqliteExact => stats.sqlite_exact_drawers += 1,
            SourceBucket::KgActive => stats.kg_active_triples += 1,
            SourceBucket::KgHistorical => stats.kg_historical_triples += 1,
            SourceBucket::Diary => stats.diary_entries += 1,
            SourceBucket::Identity => stats.identity_records += 1,
            SourceBucket::Markdown => stats.markdown_drawers += 1,
        }

        if let Some(w) = rec.wing.as_deref().filter(|s| !s.is_empty()) {
            wings_set.insert(w.to_string());
        }
        if let Some(r) = rec.room.as_deref().filter(|s| !s.is_empty()) {
            let w = rec.wing.clone().unwrap_or_else(|| "default".to_string());
            rooms_set.insert((w, r.to_string()));
        }

        let clean_text = match sanitize_text(&rec.text) {
            SanitationOutcome::Accepted {
                sanitized_text,
                redactions,
                ..
            } => {
                stats.secrets_redacted += redactions;
                sanitized_text
            }
            SanitationOutcome::RejectedCredentialVaultBoundary { .. } => {
                stats.secrets_rejected += 1;
                continue;
            }
            SanitationOutcome::DroppedEmpty => continue,
        };

        let manifest_key = format!("mempalace://{}/{}", rec.kind, rec.record_id);
        let sha256 = hex::encode(Sha256::digest(clean_text.as_bytes()));
        let existing = vault.get_file_manifest(&manifest_key)?;
        if let Some(ref entry) = existing {
            if entry.sha256 == sha256 {
                stats.records_skipped_existing += 1;
                continue;
            }
        }

        stats.records_imported += 1;

        if options.dry_run {
            let ctx = ChunkContext {
                project_id: rec.project_id,
                user_id: options.user_id.clone(),
                agent_id: rec.agent_id,
                trust_tier: rec.trust_tier,
                temperature: rec.temperature,
                source_file: rec.source_file,
                source_sha256: Some(sha256),
                source_span: rec.source_span,
                timestamp_utc: rec.timestamp_utc,
            };
            stats.chunks_created += chunk_sanitized_text(&clean_text, &ctx).len();
            continue;
        }

        if let Some(ref old_entry) = existing {
            for old_cid in &old_entry.chunk_ids {
                if vault.tombstone_chunk_no_ledger(old_cid, "mempalace_record_updated")? {
                    batch_delta.tombstoned_chunk_ids.push(old_cid.clone());
                }
            }
        }

        let ctx = ChunkContext {
            project_id: rec.project_id,
            user_id: options.user_id.clone(),
            agent_id: rec.agent_id,
            trust_tier: rec.trust_tier,
            temperature: rec.temperature,
            source_file: rec.source_file,
            source_sha256: Some(sha256.clone()),
            source_span: rec.source_span,
            timestamp_utc: rec.timestamp_utc,
        };
        let chunks = chunk_sanitized_text(&clean_text, &ctx);
        let start_idx = pending_chunks.len();
        let count = chunks.len();
        pending_chunks.extend(chunks);
        let indices: Vec<usize> = (start_idx..start_idx + count).collect();

        pending_manifests.push((
            ManifestEntry {
                file_path: manifest_key,
                mtime_secs: rec.timestamp_utc.timestamp(),
                file_size: clean_text.len() as i64,
                sha256,
                chunk_ids: Vec::new(),
            },
            indices,
        ));
    }

    stats.wings = wings_set.into_iter().collect();
    stats.rooms_count = rooms_set.len();

    if options.dry_run || pending_chunks.is_empty() {
        return Ok(stats);
    }

    let mut all_created_ids = Vec::with_capacity(pending_chunks.len());
    for batch in pending_chunks.chunks(32) {
        let texts: Vec<String> = batch.iter().map(|c| c.verbatim_text.clone()).collect();
        let embs = models.embedder.embed(&texts).await?;
        let ids = vault.insert_chunks_admin(batch, &embs, &caller)?;
        all_created_ids.extend(ids);
    }

    for (mut manifest, indices) in pending_manifests {
        manifest.chunk_ids = indices
            .into_iter()
            .filter_map(|i| all_created_ids.get(i).cloned())
            .collect();
        vault.upsert_file_manifest(&manifest)?;
    }

    stats.chunks_created = all_created_ids.len();
    batch_delta.created_chunk_ids = all_created_ids;

    let summary = format!(
        "Imported MemPalace from {} ({} records, {} chunks, {} skipped, {} redacted)",
        canonical_source.display(),
        stats.records_imported,
        stats.chunks_created,
        stats.records_skipped_existing,
        stats.secrets_redacted
    );
    let tx_id = vault.record_batch_mutation("import_mempalace", &summary, &batch_delta, &caller)?;
    stats.tx_id = Some(tx_id);

    Ok(stats)
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

fn extract_from_single_file(
    file: &Path,
    default_temp: Temperature,
    agent_id: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let fname = file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname == "diary.jsonl" {
        return extract_diary_jsonl(file, default_temp, agent_id, out);
    }
    if fname == "identity.txt" {
        return extract_identity_txt(file, agent_id, out);
    }
    if fname.ends_with(".md") {
        let room = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("general")
            .to_string();
        let wing = file
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("mempalace")
            .to_string();
        return extract_markdown_file(file, &wing, &room, default_temp, agent_id, out);
    }

    // Probe SQLite tables inside arbitrary .sqlite3/.db file
    let conn = open_sqlite_readonly(file)?;
    if sqlite_has_table(&conn, "embeddings") && sqlite_has_table(&conn, "embedding_metadata") {
        drop(conn);
        extract_chroma_sqlite(file, default_temp, agent_id, out)?;
    } else if sqlite_has_table(&conn, "documents") {
        drop(conn);
        extract_sqlite_exact(file, default_temp, agent_id, out)?;
    } else if sqlite_has_table(&conn, "triples") {
        drop(conn);
        extract_knowledge_graph(file, agent_id, out)?;
    } else {
        anyhow::bail!(
            "Unrecognized MemPalace file format at {}",
            file.display()
        );
    }
    Ok(())
}

fn open_sqlite_readonly(path: &Path) -> Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)
        .with_context(|| format!("Failed to open MemPalace SQLite DB read-only: {}", path.display()))?;
    let _ = conn.execute_batch("PRAGMA busy_timeout = 3000;");
    Ok(conn)
}

fn sqlite_has_table(conn: &Connection, table: &str) -> bool {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
        [table],
        |r| r.get::<_, bool>(0),
    )
    .unwrap_or(false)
}

fn table_columns(conn: &Connection, table: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let sql = format!("PRAGMA table_info({table})");
    if let Ok(mut stmt) = conn.prepare(&sql) {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(1)) {
            for col in rows.flatten() {
                set.insert(col);
            }
        }
    }
    set
}

fn decode_mpesc(s: &str) -> String {
    if !s.starts_with(MPESC_PREFIX) {
        return s.to_string();
    }
    let body = &s[MPESC_PREFIX.len()..];
    RE_MPESC_SEQ
        .replace_all(body, |caps: &regex::Captures| {
            let full = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            if full == "\\" {
                "\\".to_string()
            } else if full == "0" {
                " ".to_string()
            } else if let Some(hex_digits) = caps.get(2) {
                if let Ok(cp) = u32::from_str_radix(hex_digits.as_str(), 16) {
                    if let Some(ch) = char::from_u32(cp) {
                        return ch.to_string();
                    }
                }
                "\u{FFFD}".to_string()
            } else {
                full.to_string()
            }
        })
        .into_owned()
}

fn is_bookkeeping_meta(id: &str, bookkeeping_flag: bool, kind_val: Option<&str>) -> bool {
    if id.starts_with('_') {
        return true;
    }
    if bookkeeping_flag {
        return true;
    }
    matches!(kind_val, Some("_bookkeeping"))
}

fn map_wing_room(wing_raw: Option<&str>, room_raw: Option<&str>) -> (Option<String>, Option<String>, String) {
    let clean_wing = wing_raw
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && *s != "?" && !s.eq_ignore_ascii_case("unknown"))
        .map(str::to_string);
    let clean_room = room_raw
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && *s != "?" && !s.eq_ignore_ascii_case("unknown"))
        .map(str::to_string);

    let project_id = match (&clean_wing, &clean_room) {
        (Some(w), Some(r)) => format!("{w}/{r}"),
        (Some(w), None) => w.clone(),
        (None, Some(r)) => r.clone(),
        (None, None) => "mempalace".to_string(),
    };
    (clean_wing, clean_room, project_id)
}

fn parse_timestamp_lossy(raw: Option<&str>) -> DateTime<Utc> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Utc::now();
    };
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return dt.with_timezone(&Utc);
    }
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(s, fmt) {
            return Utc.from_utc_datetime(&ndt);
        }
    }
    if let Ok(nd) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        if let Some(ndt) = nd.and_hms_opt(0, 0, 0) {
            return Utc.from_utc_datetime(&ndt);
        }
    }
    Utc::now()
}

fn extract_chroma_sqlite(
    db_path: &Path,
    default_temp: Temperature,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let conn = open_sqlite_readonly(db_path)?;
    if !sqlite_has_table(&conn, "embeddings") || !sqlite_has_table(&conn, "embedding_metadata") {
        return Ok(());
    }

    let emb_rows: Vec<(i64, String)> = if sqlite_has_table(&conn, "segments") {
        let mut stmt = conn.prepare(
            "SELECT e.id, e.embedding_id
             FROM embeddings e
             JOIN segments s ON e.segment_id = s.id AND s.scope = 'METADATA'
             ORDER BY e.id ASC",
        )?;
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows
    } else {
        let mut stmt = conn.prepare("SELECT id, embedding_id FROM embeddings ORDER BY id ASC")?;
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows
    };

    let cols = table_columns(&conn, "embedding_metadata");
    let has_s = cols.contains("string_value");
    let has_i = cols.contains("int_value");
    let has_f = cols.contains("float_value");
    let has_b = cols.contains("bool_value");

    let sel_sql = format!(
        "SELECT id, key, {}, {}, {}, {} FROM embedding_metadata",
        if has_s { "string_value" } else { "NULL" },
        if has_i { "int_value" } else { "NULL" },
        if has_f { "float_value" } else { "NULL" },
        if has_b { "bool_value" } else { "NULL" }
    );

    #[derive(Default)]
    struct RowAcc {
        doc: Option<String>,
        meta: HashMap<String, String>,
        bookkeeping: bool,
    }

    let mut by_id: HashMap<i64, RowAcc> = HashMap::new();
    let mut meta_stmt = conn.prepare(&sel_sql)?;
    let mut rows = meta_stmt.query([])?;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let key: String = row.get(1)?;
        let sval: Option<String> = row.get(2)?;
        let ival: Option<i64> = row.get(3)?;
        let fval: Option<f64> = row.get(4)?;
        let bval: Option<i64> = row.get(5)?;

        let acc = by_id.entry(id).or_default();
        if key == "chroma:document" {
            acc.doc = sval;
        } else if !key.starts_with("chroma:") {
            if key == "bookkeeping" && (bval == Some(1) || ival == Some(1) || sval.as_deref() == Some("true")) {
                acc.bookkeeping = true;
            }
            if let Some(v) = sval
                .or_else(|| ival.map(|n| n.to_string()))
                .or_else(|| fval.map(|f| f.to_string()))
                .or_else(|| bval.map(|b| (b != 0).to_string()))
            {
                acc.meta.insert(key, v);
            }
        }
    }

    for (row_id, emb_id) in emb_rows {
        let Some(acc) = by_id.remove(&row_id) else {
            continue;
        };
        if is_bookkeeping_meta(
            &emb_id,
            acc.bookkeeping,
            acc.meta.get("type").map(|s| s.as_str()),
        ) {
            continue;
        }
        let Some(raw_doc) = acc.doc else {
            continue;
        };
        let doc = decode_mpesc(&raw_doc);
        if doc.trim().is_empty() {
            continue;
        }

        let wing_raw = acc.meta.get("wing").map(|s| decode_mpesc(s));
        let room_raw = acc.meta.get("room").map(|s| decode_mpesc(s));
        let (wing, room, project_id) = map_wing_room(wing_raw.as_deref(), room_raw.as_deref());
        let source_file = acc.meta.get("source_file").map(|s| decode_mpesc(s));
        let filed_at = acc.meta.get("filed_at").map(|s| s.as_str());
        let added_by = acc
            .meta
            .get("added_by")
            .map(|s| decode_mpesc(s))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_agent.to_string());

        out.push((
            SourceBucket::Chroma,
            ExtractedRecord {
                kind: "chroma",
                record_id: emb_id,
                text: doc,
                project_id,
                wing,
                room,
                temperature: default_temp,
                trust_tier: TrustTier::TierA,
                source_file,
                source_span: Some("mempalace:chroma".to_string()),
                timestamp_utc: parse_timestamp_lossy(filed_at),
                agent_id: added_by,
            },
        ));
    }

    Ok(())
}

fn extract_sqlite_exact(
    db_path: &Path,
    default_temp: Temperature,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let conn = open_sqlite_readonly(db_path)?;
    if !sqlite_has_table(&conn, "documents") {
        return Ok(());
    }
    let mut stmt = conn.prepare(
        "SELECT id, document, metadata_json, created_at FROM documents ORDER BY rowid ASC",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let raw_doc: String = row.get(1)?;
        let meta_json: String = row.get(2)?;
        let created_at: String = row.get(3)?;

        let meta: Value = serde_json::from_str(&meta_json).unwrap_or(Value::Null);
        let bookkeeping = meta
            .get("bookkeeping")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let kind_val = meta.get("type").and_then(|v| v.as_str());
        if is_bookkeeping_meta(&id, bookkeeping, kind_val) {
            continue;
        }

        let doc = decode_mpesc(&raw_doc);
        if doc.trim().is_empty() {
            continue;
        }

        let wing_raw = meta.get("wing").and_then(|v| v.as_str()).map(decode_mpesc);
        let room_raw = meta.get("room").and_then(|v| v.as_str()).map(decode_mpesc);
        let (wing, room, project_id) = map_wing_room(wing_raw.as_deref(), room_raw.as_deref());
        let source_file = meta
            .get("source_file")
            .and_then(|v| v.as_str())
            .map(decode_mpesc);
        let filed_at = meta
            .get("filed_at")
            .and_then(|v| v.as_str())
            .unwrap_or(&created_at);
        let added_by = meta
            .get("added_by")
            .and_then(|v| v.as_str())
            .map(decode_mpesc)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_agent.to_string());

        out.push((
            SourceBucket::SqliteExact,
            ExtractedRecord {
                kind: "sqlite_exact",
                record_id: id,
                text: doc,
                project_id,
                wing,
                room,
                temperature: default_temp,
                trust_tier: TrustTier::TierA,
                source_file,
                source_span: Some("mempalace:sqlite_exact".to_string()),
                timestamp_utc: parse_timestamp_lossy(Some(filed_at)),
                agent_id: added_by,
            },
        ));
    }

    Ok(())
}

fn extract_knowledge_graph(
    db_path: &Path,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let conn = open_sqlite_readonly(db_path)?;
    if !sqlite_has_table(&conn, "triples") {
        return Ok(());
    }

    let mut entities: HashMap<String, (String, String)> = HashMap::new();
    if sqlite_has_table(&conn, "entities") {
        let mut estmt = conn.prepare("SELECT id, name, COALESCE(type, 'entity') FROM entities")?;
        let mut erows = estmt.query([])?;
        while let Some(r) = erows.next()? {
            let id: String = r.get(0)?;
            let name: String = r.get(1)?;
            let etype: String = r.get(2)?;
            entities.insert(id, (name, etype));
        }
    }

    let tcols = table_columns(&conn, "triples");
    let has_source_file = tcols.contains("source_file");
    let has_extracted_at = tcols.contains("extracted_at");
    let sql = format!(
        "SELECT id, subject, predicate, object, valid_from, valid_to, {}, {} FROM triples",
        if has_source_file { "source_file" } else { "NULL" },
        if has_extracted_at { "extracted_at" } else { "NULL" }
    );
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query([])?;
    while let Some(r) = rows.next()? {
        let id: String = r.get(0)?;
        let subj_id: String = r.get(1)?;
        let predicate: String = r.get(2)?;
        let obj_id: String = r.get(3)?;
        let valid_from: Option<String> = r.get(4)?;
        let valid_to: Option<String> = r.get(5)?;
        let source_file: Option<String> = r.get(6)?;
        let extracted_at: Option<String> = r.get(7)?;

        let (subj_name, subj_type) = entities
            .get(&subj_id)
            .cloned()
            .unwrap_or_else(|| (subj_id.clone(), "entity".to_string()));
        let (obj_name, _) = entities
            .get(&obj_id)
            .cloned()
            .unwrap_or_else(|| (obj_id.clone(), "entity".to_string()));

        let is_ended = valid_to.as_deref().is_some_and(|s| !s.trim().is_empty());
        let (bucket, temp, text) = if is_ended {
            let vf = valid_from.as_deref().unwrap_or("unknown");
            let vt = valid_to.as_deref().unwrap_or("ended");
            (
                SourceBucket::KgHistorical,
                Temperature::Cold,
                format!(
                    "[MemPalace Historical/Ended Fact, valid {vf} to {vt}] {subj_name} ({subj_type}) {predicate} {obj_name}"
                ),
            )
        } else {
            let since = valid_from
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|vf| format!(" (valid since {vf})"))
                .unwrap_or_default();
            (
                SourceBucket::KgActive,
                Temperature::Hot,
                format!("[MemPalace Entity Fact] {subj_name} ({subj_type}) {predicate} {obj_name}{since}"),
            )
        };

        out.push((
            bucket,
            ExtractedRecord {
                kind: "kg_triple",
                record_id: id,
                text,
                project_id: "mempalace/knowledge_graph".to_string(),
                wing: Some("mempalace".to_string()),
                room: Some("knowledge_graph".to_string()),
                temperature: temp,
                trust_tier: TrustTier::TierA,
                source_file,
                source_span: Some("mempalace:knowledge_graph".to_string()),
                timestamp_utc: parse_timestamp_lossy(
                    valid_from.as_deref().or(extracted_at.as_deref()),
                ),
                agent_id: default_agent.to_string(),
            },
        ));
    }

    Ok(())
}

fn extract_diary_jsonl(
    path: &Path,
    default_temp: Temperature,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let raw = std::fs::read_to_string(path)?;
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(entry) = val.get("entry").and_then(|v| v.as_str()) else {
            continue;
        };
        if entry.trim().is_empty() {
            continue;
        }
        let ts = val
            .get("ts")
            .or_else(|| val.get("timestamp"))
            .or_else(|| val.get("date"))
            .and_then(|v| v.as_str());
        let topic = val
            .get("topic")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("general");
        let rec_id = val
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("diary_{idx}"));

        out.push((
            SourceBucket::Diary,
            ExtractedRecord {
                kind: "diary",
                record_id: rec_id,
                text: format!("[MemPalace Diary ({topic})] {}", entry.trim()),
                project_id: "mempalace/diary".to_string(),
                wing: Some("mempalace".to_string()),
                room: Some("diary".to_string()),
                temperature: default_temp,
                trust_tier: TrustTier::TierA,
                source_file: Some(path.display().to_string()),
                source_span: Some(format!("line:{}", idx + 1)),
                timestamp_utc: parse_timestamp_lossy(ts),
                agent_id: default_agent.to_string(),
            },
        ));
    }
    Ok(())
}

fn extract_identity_txt(
    path: &Path,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let raw = std::fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    out.push((
        SourceBucket::Identity,
        ExtractedRecord {
            kind: "identity",
            record_id: "identity_txt".to_string(),
            text: format!("[MemPalace Identity Profile]\n{trimmed}"),
            project_id: "mempalace/identity".to_string(),
            wing: Some("mempalace".to_string()),
            room: Some("identity".to_string()),
            temperature: Temperature::Hot,
            trust_tier: TrustTier::TierA,
            source_file: Some(path.display().to_string()),
            source_span: Some("identity.txt".to_string()),
            timestamp_utc: Utc::now(),
            agent_id: default_agent.to_string(),
        },
    ));
    Ok(())
}

fn extract_markdown_export(
    root: &Path,
    default_temp: Temperature,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let Ok(wings) = std::fs::read_dir(root) else {
        return Ok(());
    };
    for wing_entry in wings.flatten() {
        let wing_dir = wing_entry.path();
        if !wing_dir.is_dir() {
            continue;
        }
        let wing = wing_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("mempalace")
            .to_string();
        let Ok(rooms) = std::fs::read_dir(&wing_dir) else {
            continue;
        };
        for room_entry in rooms.flatten() {
            let p = room_entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let room = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("general")
                .to_string();
            extract_markdown_file(&p, &wing, &room, default_temp, default_agent, out)?;
        }
    }
    Ok(())
}

fn extract_markdown_file(
    path: &Path,
    wing: &str,
    room: &str,
    default_temp: Temperature,
    default_agent: &str,
    out: &mut Vec<(SourceBucket, ExtractedRecord)>,
) -> Result<()> {
    let raw = std::fs::read_to_string(path)?;
    let normalized = raw.replace("\r\n", "\n");
    let mut parts = normalized.split("\n## ");
    let _header = parts.next();

    let (clean_wing, clean_room, project_id) = map_wing_room(Some(wing), Some(room));

    for (idx, section) in parts.enumerate() {
        let mut lines = section.lines();
        let drawer_id = lines
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{wing}_{room}_{idx}"));

        let mut quote_lines = Vec::new();
        let mut source_file: Option<String> = None;
        let mut filed_at: Option<String> = None;
        let mut added_by: Option<String> = None;

        for line in lines {
            if let Some(q) = line.strip_prefix("> ") {
                quote_lines.push(q);
            } else if line.trim() == ">" {
                quote_lines.push("");
            } else if let Some(rest) = line.strip_prefix("| Source | ") {
                let v = rest.trim_end_matches('|').trim();
                if !v.is_empty() && v != "unknown" {
                    source_file = Some(v.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("| Filed | ") {
                let v = rest.trim_end_matches('|').trim();
                if !v.is_empty() && v != "unknown" {
                    filed_at = Some(v.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("| Added by | ") {
                let v = rest.trim_end_matches('|').trim();
                if !v.is_empty() && v != "unknown" {
                    added_by = Some(v.to_string());
                }
            }
        }

        let body = quote_lines.join("\n").trim().to_string();
        if body.is_empty() {
            continue;
        }

        out.push((
            SourceBucket::Markdown,
            ExtractedRecord {
                kind: "markdown",
                record_id: drawer_id,
                text: body,
                project_id: project_id.clone(),
                wing: clean_wing.clone(),
                room: clean_room.clone(),
                temperature: default_temp,
                trust_tier: TrustTier::TierA,
                source_file,
                source_span: Some(format!("{wing}/{room}.md")),
                timestamp_utc: parse_timestamp_lossy(filed_at.as_deref()),
                agent_id: added_by.unwrap_or_else(|| default_agent.to_string()),
            },
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brainrust_core::{generate_new_master_key, VaultInitMeta, VaultKind};
    use tempfile::TempDir;

    fn test_vault(dir: &TempDir) -> Vault {
        let (key, _) = generate_new_master_key().unwrap();
        let meta = VaultInitMeta {
            vault_name: "personal".into(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: "deterministic-hash-v1".into(),
            vector_dims: 384,
        };
        Vault::open_or_create(&dir.path().join("personal.brvault"), &key, &meta).unwrap()
    }

    #[tokio::test]
    async fn imports_chroma_sqlite_decodes_mpesc_redacts_secrets_and_supports_undo() {
        let dir = TempDir::new().unwrap();
        let palace_dir = dir.path().join("palace");
        std::fs::create_dir_all(&palace_dir).unwrap();

        let chroma_path = palace_dir.join("chroma.sqlite3");
        let conn = Connection::open(&chroma_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE collections(id TEXT PRIMARY KEY, name TEXT);
             CREATE TABLE segments(id TEXT PRIMARY KEY, scope TEXT, collection TEXT);
             CREATE TABLE embeddings(id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT);
             CREATE TABLE embedding_metadata(id INTEGER, key TEXT, string_value TEXT, int_value INTEGER, float_value REAL, bool_value INTEGER);
             INSERT INTO collections VALUES ('col1', 'mempalace_drawers');
             INSERT INTO segments VALUES ('seg1', 'METADATA', 'col1');
             INSERT INTO embeddings VALUES (1, 'seg1', 'drawer_001');
             INSERT INTO embeddings VALUES (2, 'seg1', '_bookkeeping_init');
             INSERT INTO embeddings VALUES (3, 'seg1', 'drawer_002');
             INSERT INTO embedding_metadata(id, key, string_value) VALUES
               (1, 'chroma:document', '\x01mpesc:Router uses \\0flag and token sk-proj-abcdefghijklmnopqrstuvwxyz1234'),
               (1, 'wing', 'homelab'),
               (1, 'room', 'networking'),
               (1, 'filed_at', '2026-10-15T14:30:00Z'),
               (1, 'added_by', 'hermes'),
               (2, 'chroma:document', 'should be skipped'),
               (2, 'type', '_bookkeeping'),
               (3, 'chroma:document', 'my password is SuperSecretPassword99!');",
        )
        .unwrap();
        drop(conn);

        let mut vault = test_vault(&dir);
        let models = MemoryModels::deterministic(384);
        let opts = MemPalaceImportOptions::default();

        // Dry run first
        let dry = import_mempalace(
            &mut vault,
            &palace_dir,
            &MemPalaceImportOptions {
                dry_run: true,
                ..opts.clone()
            },
            &models,
        )
        .await
        .unwrap();
        assert_eq!(dry.chroma_drawers, 2);
        assert_eq!(dry.records_imported, 1);
        assert_eq!(dry.secrets_rejected, 1);
        assert_eq!(dry.secrets_redacted, 1);
        assert_eq!(vault.stats().unwrap().active_hot_chunks, 0);

        // Real import
        let stats = import_mempalace(&mut vault, &palace_dir, &opts, &models)
            .await
            .unwrap();
        assert_eq!(stats.records_imported, 1);
        assert_eq!(stats.chunks_created, 1);
        assert!(stats.tx_id.is_some());

        // Decoded, redacted, wing/room mapped to project
        let caller = CallerContext::default();
        let res = vault
            .search("Router uses flag", Some("homelab/networking"), false, 5, &caller, &models)
            .await
            .unwrap();
        assert_eq!(res.chunks.len(), 1);
        assert!(res.chunks[0].verbatim_text.contains("2026-10-15 14:30 UTC"));
        assert!(res.chunks[0].verbatim_text.contains("[REDACTED_SECRET]"));
        assert!(!res.chunks[0].verbatim_text.contains("sk-proj-"));

        // Second import is idempotent
        let second = import_mempalace(&mut vault, &palace_dir, &opts, &models)
            .await
            .unwrap();
        assert_eq!(second.records_imported, 0);
        assert_eq!(second.records_skipped_existing, 1);

        // Lossless undo reverses the entire MemPalace batch import cleanly
        vault
            .undo_mutation(stats.tx_id.as_deref(), &caller)
            .unwrap();
        assert_eq!(vault.stats().unwrap().active_hot_chunks, 0);
    }

    #[tokio::test]
    async fn imports_sqlite_exact_knowledge_graph_diary_and_markdown_export() {
        let dir = TempDir::new().unwrap();
        let palace_dir = dir.path().join("palace_exact");
        std::fs::create_dir_all(&palace_dir).unwrap();

        // sqlite_exact.sqlite3
        let exact = Connection::open(palace_dir.join("sqlite_exact.sqlite3")).unwrap();
        exact
            .execute_batch(
                "CREATE TABLE documents(collection_id INTEGER, id TEXT, document TEXT, metadata_json TEXT, embedding BLOB, dim INTEGER, created_at TEXT, updated_at TEXT);
                 INSERT INTO documents VALUES (1, 'ex_1', 'Staging Postgres runs on pg-stage.internal:5433.', '{\"wing\":\"infra\",\"room\":\"db\",\"filed_at\":\"2026-11-01 09:00:00\"}', zeroblob(4), 1, '2026-11-01 09:00:00', '2026-11-01 09:00:00');",
            )
            .unwrap();
        drop(exact);

        // knowledge_graph.sqlite3
        let kg = Connection::open(palace_dir.join("knowledge_graph.sqlite3")).unwrap();
        kg.execute_batch(
            "CREATE TABLE entities(id TEXT PRIMARY KEY, name TEXT, type TEXT);
             CREATE TABLE triples(id TEXT PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, valid_from TEXT, valid_to TEXT, source_file TEXT, extracted_at TEXT);
             INSERT INTO entities VALUES ('e_alice', 'Alice', 'person'), ('e_proj', 'BrainRust', 'project'), ('e_old', 'OldGateway', 'host');
             INSERT INTO triples VALUES ('t_active', 'e_alice', 'maintains', 'e_proj', '2026-11-01', NULL, NULL, '2026-11-01T00:00:00Z');
             INSERT INTO triples VALUES ('t_hist', 'e_proj', 'used_host', 'e_old', '2025-01-01', '2026-01-15', NULL, '2026-01-15T00:00:00Z');",
        )
        .unwrap();
        drop(kg);

        // diary.jsonl & identity.txt
        std::fs::write(
            palace_dir.join("diary.jsonl"),
            "{\"ts\":\"2026-11-02T12:00:00Z\",\"topic\":\"infra\",\"entry\":\"Switched vector storage to encrypted SQLite.\"}\n",
        )
        .unwrap();
        std::fs::write(
            palace_dir.join("identity.txt"),
            "Systems architect focusing on local-first Rust tooling.",
        )
        .unwrap();

        let mut vault = test_vault(&dir);
        let models = MemoryModels::deterministic(384);
        let stats = import_mempalace(
            &mut vault,
            &palace_dir,
            &MemPalaceImportOptions::default(),
            &models,
        )
        .await
        .unwrap();
        assert_eq!(stats.sqlite_exact_drawers, 1);
        assert_eq!(stats.kg_active_triples, 1);
        assert_eq!(stats.kg_historical_triples, 1);
        assert_eq!(stats.diary_entries, 1);
        assert_eq!(stats.identity_records, 1);
        assert_eq!(stats.records_imported, 5);

        let vs = vault.stats().unwrap();
        // 4 hot (exact + active KG + diary + identity) + 1 cold (ended KG triple)
        assert_eq!(vs.active_hot_chunks, 4);
        assert_eq!(vs.active_cold_chunks, 1);

        // Separate Markdown export folder test
        let md_dir = dir.path().join("md_export");
        std::fs::create_dir_all(md_dir.join("alpha_wing")).unwrap();
        std::fs::write(md_dir.join("index.md"), "# Index\n").unwrap();
        std::fs::write(
            md_dir.join("alpha_wing").join("decisions.md"),
            "# alpha_wing / decisions\n\n## md_001\n\n> Chosen transport is dual-era Streamable HTTP.\n\n| Field | Value |\n|-------|-------|\n| Source | docs/arch.md |\n| Filed | 2026-11-10T10:00:00Z |\n| Added by | hermes |\n\n---\n",
        )
        .unwrap();
        let md_stats = import_mempalace(
            &mut vault,
            &md_dir,
            &MemPalaceImportOptions::default(),
            &models,
        )
        .await
        .unwrap();
        assert_eq!(md_stats.markdown_drawers, 1);
        assert_eq!(md_stats.records_imported, 1);
    }
}
