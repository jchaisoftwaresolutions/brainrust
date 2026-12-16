use anyhow::{bail, Context, Result};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::embeddings::MemoryModels;
use crate::sanitation::{ChunkContext, Temperature, TrustTier};
use crate::vault::{CallerContext, Vault, VaultKind};

/// Authenticated caller role (derived from Open WebUI `X-OpenWebUI-User-Role` when trusted,
/// or `Admin` in local/solo mode).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CallerRole {
    Admin,
    User,
}

impl CallerRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::User => "user",
        }
    }

    pub fn from_header(val: Option<&str>) -> Self {
        match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("admin") | Some("owner") | Some("administrator") => Self::Admin,
            _ => Self::User,
        }
    }
}

/// Per-vault write governance policy stored in `vault_meta.write_policy`.
/// Defaults to `Open` for both private and shared vaults.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum WritePolicy {
    /// Any authorized user can write & record corrections directly (default).
    #[default]
    Open,
    /// Admins write directly; standard users submit encrypted proposals (`prop:...`) for Admin approval.
    Propose,
    /// Only Admins can write or record corrections; standard users are denied.
    AdminOnly,
}

impl WritePolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Propose => "propose",
            Self::AdminOnly => "admin_only",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "propose" | "approval" | "approval_required" | "pr" => Self::Propose,
            "admin_only" | "admin" | "readonly" | "read_only" => Self::AdminOnly,
            _ => Self::Open,
        }
    }
}

/// Per-vault read governance policy stored in `vault_meta.read_policy`.
/// Defaults to `Open` for standard/shared vaults and `ApprovalRequired` for `BreakGlass`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReadPolicy {
    /// Authorized callers in scope can read directly (default for personal/shared/team vaults).
    #[default]
    Open,
    /// Requires an active approved temporary lease before records decrypt (default for Break-Glass).
    ApprovalRequired,
}

impl ReadPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::ApprovalRequired => "approval_required",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "approval_required" | "approval" | "breakglass" | "lease" => Self::ApprovalRequired,
            _ => Self::Open,
        }
    }
}

/// Request payload to stage a pending community/team knowledge proposal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewProposal {
    /// `"stage_note"` or `"record_human_correction"`
    pub action: String,
    pub project_id: String,
    /// Proposed note content (or `corrected_fact` for corrections).
    pub content: String,
    /// Populated when `action == "record_human_correction"`.
    pub wrong_fact: Option<String>,
    pub trust_tier: String,
    pub temperature: String,
}

/// An encrypted pending/approved/rejected proposal stored inside `knowledge_proposals`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeProposal {
    pub prop_id: String,
    pub vault_name: String,
    pub action: String,
    pub project_id: String,
    pub content: String,
    pub wrong_fact: Option<String>,
    pub trust_tier: String,
    pub temperature: String,
    pub proposer_user_id: String,
    pub proposer_agent_id: String,
    pub status: String,
    pub created_at: String,
    pub reviewed_by: Option<String>,
    pub reviewed_at: Option<String>,
    pub review_note: Option<String>,
    pub committed_tx_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposalDecisionOutcome {
    pub proposal: KnowledgeProposal,
    pub committed_tx_id: Option<String>,
    pub override_id: Option<String>,
    pub created_chunk_ids: Vec<String>,
}

/// Idempotent schema v3 upgrade adding `knowledge_proposals` inside each encrypted `.brvault`.
pub(crate) fn ensure_schema_v3(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS knowledge_proposals (
             prop_id TEXT PRIMARY KEY,
             action TEXT NOT NULL,
             project_id TEXT NOT NULL,
             content TEXT NOT NULL,
             wrong_fact TEXT,
             trust_tier TEXT NOT NULL,
             temperature TEXT NOT NULL,
             proposer_user_id TEXT NOT NULL,
             proposer_agent_id TEXT NOT NULL,
             status TEXT NOT NULL DEFAULT 'pending',
             created_at TEXT NOT NULL,
             reviewed_by TEXT,
             reviewed_at TEXT,
             review_note TEXT,
             committed_tx_id TEXT
         );
         CREATE INDEX IF NOT EXISTS idx_proposals_status ON knowledge_proposals(status, created_at);",
    )?;
    Ok(())
}

impl Vault {
    pub fn write_policy(&self) -> WritePolicy {
        let val: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM vault_meta WHERE key = 'write_policy'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        val.as_deref()
            .map(WritePolicy::from_str_lossy)
            .unwrap_or(WritePolicy::Open)
    }

    pub fn set_write_policy(&self, policy: WritePolicy, caller: &CallerContext) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO vault_meta(key, value) VALUES ('write_policy', ?1)",
            params![policy.as_str()],
        )?;
        self.append_audit(
            caller,
            "set_write_policy",
            &format!("write_policy={}", policy.as_str()),
        )?;
        Ok(())
    }

    pub fn read_policy(&self) -> ReadPolicy {
        let val: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM vault_meta WHERE key = 'read_policy'",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        match val.as_deref() {
            Some(v) => ReadPolicy::from_str_lossy(v),
            None if self.meta.vault_kind == VaultKind::BreakGlass => ReadPolicy::ApprovalRequired,
            None => ReadPolicy::Open,
        }
    }

    pub fn set_read_policy(&self, policy: ReadPolicy, caller: &CallerContext) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO vault_meta(key, value) VALUES ('read_policy', ?1)",
            params![policy.as_str()],
        )?;
        self.append_audit(
            caller,
            "set_read_policy",
            &format!("read_policy={}", policy.as_str()),
        )?;
        Ok(())
    }

    pub fn pending_proposals_count(&self) -> Result<i64> {
        let cnt: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM knowledge_proposals WHERE status = 'pending'",
            [],
            |r| r.get(0),
        )?;
        Ok(cnt)
    }

    pub fn create_proposal(
        &self,
        req: &NewProposal,
        caller: &CallerContext,
    ) -> Result<KnowledgeProposal> {
        let prop_id = format!("prop:{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        let now = Utc::now().to_rfc3339();
        let action = match req.action.trim().to_ascii_lowercase().as_str() {
            "record_human_correction" | "correction" => "record_human_correction".to_string(),
            _ => "stage_note".to_string(),
        };
        let project_id = if req.project_id.trim().is_empty() {
            "default".to_string()
        } else {
            req.project_id.trim().to_string()
        };
        let content = req.content.trim().to_string();
        if content.is_empty() {
            bail!("Proposal content cannot be empty");
        }
        let wrong_fact = req
            .wrong_fact
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        self.conn.execute(
            "INSERT INTO knowledge_proposals(
                 prop_id, action, project_id, content, wrong_fact, trust_tier, temperature,
                 proposer_user_id, proposer_agent_id, status, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'pending', ?10)",
            params![
                prop_id,
                action,
                project_id,
                content,
                wrong_fact,
                req.trust_tier,
                req.temperature,
                caller.user_id,
                caller.agent_id,
                now
            ],
        )?;

        self.append_audit(
            caller,
            "create_proposal",
            &format!("prop_id={prop_id} action={action} project={project_id}"),
        )?;

        Ok(KnowledgeProposal {
            prop_id,
            vault_name: self.meta.vault_name.clone(),
            action,
            project_id,
            content,
            wrong_fact,
            trust_tier: req.trust_tier.clone(),
            temperature: req.temperature.clone(),
            proposer_user_id: caller.user_id.clone(),
            proposer_agent_id: caller.agent_id.clone(),
            status: "pending".to_string(),
            created_at: now,
            reviewed_by: None,
            reviewed_at: None,
            review_note: None,
            committed_tx_id: None,
        })
    }

    pub fn list_proposals(
        &self,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<KnowledgeProposal>> {
        let lim = limit.clamp(1, 200) as i64;
        let vault_name = self.meta.vault_name.clone();
        let mut out = Vec::new();

        if let Some(st) = status_filter.map(str::trim).filter(|s| !s.is_empty()) {
            let mut stmt = self.conn.prepare(
                "SELECT prop_id, action, project_id, content, wrong_fact, trust_tier, temperature,
                        proposer_user_id, proposer_agent_id, status, created_at,
                        reviewed_by, reviewed_at, review_note, committed_tx_id
                 FROM knowledge_proposals
                 WHERE status = ?1
                 ORDER BY created_at DESC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![st, lim], |r| {
                Ok(KnowledgeProposal {
                    prop_id: r.get(0)?,
                    vault_name: vault_name.clone(),
                    action: r.get(1)?,
                    project_id: r.get(2)?,
                    content: r.get(3)?,
                    wrong_fact: r.get(4)?,
                    trust_tier: r.get(5)?,
                    temperature: r.get(6)?,
                    proposer_user_id: r.get(7)?,
                    proposer_agent_id: r.get(8)?,
                    status: r.get(9)?,
                    created_at: r.get(10)?,
                    reviewed_by: r.get(11)?,
                    reviewed_at: r.get(12)?,
                    review_note: r.get(13)?,
                    committed_tx_id: r.get(14)?,
                })
            })?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT prop_id, action, project_id, content, wrong_fact, trust_tier, temperature,
                        proposer_user_id, proposer_agent_id, status, created_at,
                        reviewed_by, reviewed_at, review_note, committed_tx_id
                 FROM knowledge_proposals
                 ORDER BY CASE WHEN status = 'pending' THEN 0 ELSE 1 END, created_at DESC
                 LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![lim], |r| {
                Ok(KnowledgeProposal {
                    prop_id: r.get(0)?,
                    vault_name: vault_name.clone(),
                    action: r.get(1)?,
                    project_id: r.get(2)?,
                    content: r.get(3)?,
                    wrong_fact: r.get(4)?,
                    trust_tier: r.get(5)?,
                    temperature: r.get(6)?,
                    proposer_user_id: r.get(7)?,
                    proposer_agent_id: r.get(8)?,
                    status: r.get(9)?,
                    created_at: r.get(10)?,
                    reviewed_by: r.get(11)?,
                    reviewed_at: r.get(12)?,
                    review_note: r.get(13)?,
                    committed_tx_id: r.get(14)?,
                })
            })?;
            for row in rows {
                out.push(row?);
            }
        }

        Ok(out)
    }

    fn get_proposal(&self, prop_id: &str) -> Result<KnowledgeProposal> {
        let vault_name = self.meta.vault_name.clone();
        self.conn
            .query_row(
                "SELECT prop_id, action, project_id, content, wrong_fact, trust_tier, temperature,
                        proposer_user_id, proposer_agent_id, status, created_at,
                        reviewed_by, reviewed_at, review_note, committed_tx_id
                 FROM knowledge_proposals
                 WHERE prop_id = ?1",
                params![prop_id],
                |r| {
                    Ok(KnowledgeProposal {
                        prop_id: r.get(0)?,
                        vault_name: vault_name.clone(),
                        action: r.get(1)?,
                        project_id: r.get(2)?,
                        content: r.get(3)?,
                        wrong_fact: r.get(4)?,
                        trust_tier: r.get(5)?,
                        temperature: r.get(6)?,
                        proposer_user_id: r.get(7)?,
                        proposer_agent_id: r.get(8)?,
                        status: r.get(9)?,
                        created_at: r.get(10)?,
                        reviewed_by: r.get(11)?,
                        reviewed_at: r.get(12)?,
                        review_note: r.get(13)?,
                        committed_tx_id: r.get(14)?,
                    })
                },
            )
            .optional()?
            .with_context(|| format!("Proposal '{prop_id}' not found in vault '{}'", self.meta.vault_name))
    }

    /// Approve a pending proposal and commit it into the vault as a reversible ledger transaction.
    pub async fn approve_proposal(
        &mut self,
        prop_id: &str,
        review_note: Option<&str>,
        reviewer: &CallerContext,
        models: &MemoryModels,
    ) -> Result<ProposalDecisionOutcome> {
        let mut prop = self.get_proposal(prop_id)?;
        if prop.status != "pending" {
            bail!(
                "Proposal '{}' is already '{}' and cannot be approved again",
                prop.prop_id,
                prop.status
            );
        }

        let commit_caller = CallerContext {
            user_id: format!("{} (approved by {})", prop.proposer_user_id, reviewer.user_id),
            agent_id: prop.proposer_agent_id.clone(),
            inference_locality: reviewer.inference_locality,
        };

        let (tx_id, override_id, created_chunk_ids) = if prop.action == "record_human_correction" {
            let wrong = prop.wrong_fact.as_deref().unwrap_or("");
            let res = self
                .record_human_correction(wrong, &prop.content, &prop.project_id, &commit_caller, models)
                .await?;
            (
                Some(res.tx_id),
                Some(res.override_id),
                res.created_chunk_ids,
            )
        } else {
            let ctx = ChunkContext {
                project_id: prop.project_id.clone(),
                user_id: commit_caller.user_id.clone(),
                agent_id: commit_caller.agent_id.clone(),
                trust_tier: TrustTier::from_input(&prop.trust_tier),
                temperature: Temperature::from_str_lossy(&prop.temperature),
                timestamp_utc: Utc::now(),
                ..Default::default()
            };
            let res = self
                .stage_note_verified(&prop.content, &ctx, None, None, &commit_caller, models)
                .await?;
            (res.tx_id, None, res.chunk_ids)
        };

        let now = Utc::now().to_rfc3339();
        let note_clean = review_note
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        self.conn.execute(
            "UPDATE knowledge_proposals
             SET status = 'approved', reviewed_by = ?1, reviewed_at = ?2, review_note = ?3, committed_tx_id = ?4
             WHERE prop_id = ?5",
            params![reviewer.user_id, now, note_clean, tx_id, prop.prop_id],
        )?;

        self.append_audit(
            reviewer,
            "approve_proposal",
            &format!(
                "prop_id={} proposer={} committed_tx={}",
                prop.prop_id,
                prop.proposer_user_id,
                tx_id.as_deref().unwrap_or("none")
            ),
        )?;

        prop.status = "approved".to_string();
        prop.reviewed_by = Some(reviewer.user_id.clone());
        prop.reviewed_at = Some(now);
        prop.review_note = note_clean;
        prop.committed_tx_id = tx_id.clone();

        Ok(ProposalDecisionOutcome {
            proposal: prop,
            committed_tx_id: tx_id,
            override_id,
            created_chunk_ids,
        })
    }

    pub fn reject_proposal(
        &self,
        prop_id: &str,
        review_note: Option<&str>,
        reviewer: &CallerContext,
    ) -> Result<KnowledgeProposal> {
        let mut prop = self.get_proposal(prop_id)?;
        if prop.status != "pending" {
            bail!(
                "Proposal '{}' is already '{}' and cannot be rejected",
                prop.prop_id,
                prop.status
            );
        }
        let now = Utc::now().to_rfc3339();
        let note_clean = review_note
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        self.conn.execute(
            "UPDATE knowledge_proposals
             SET status = 'rejected', reviewed_by = ?1, reviewed_at = ?2, review_note = ?3
             WHERE prop_id = ?4",
            params![reviewer.user_id, now, note_clean, prop.prop_id],
        )?;

        self.append_audit(
            reviewer,
            "reject_proposal",
            &format!("prop_id={} proposer={}", prop.prop_id, prop.proposer_user_id),
        )?;

        prop.status = "rejected".to_string();
        prop.reviewed_by = Some(reviewer.user_id.clone());
        prop.reviewed_at = Some(now);
        prop.review_note = note_clean;
        Ok(prop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vault::VaultInitMeta;
    use tempfile::tempdir;

    #[tokio::test]
    async fn proposal_workflow_approve_and_reject_with_per_vault_policies() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("shared.brvault");
        let key = [0x55u8; 32];
        let models = MemoryModels::deterministic(64);
        let meta = VaultInitMeta {
            vault_name: "shared".to_string(),
            vault_kind: VaultKind::HotActive,
            local_inference_only: false,
            embedding_model_id: "det-64".to_string(),
            vector_dims: 64,
        };
        let mut vault = Vault::open_or_create(&path, &key, &meta)?;
        assert_eq!(vault.write_policy(), WritePolicy::Open);
        assert_eq!(vault.read_policy(), ReadPolicy::Open);

        let admin = CallerContext {
            user_id: "admin@acme.com".to_string(),
            agent_id: "openwebui".to_string(),
            ..Default::default()
        };
        let alice = CallerContext {
            user_id: "alice@acme.com".to_string(),
            agent_id: "openwebui".to_string(),
            ..Default::default()
        };

        vault.set_write_policy(WritePolicy::Propose, &admin)?;
        assert_eq!(vault.write_policy(), WritePolicy::Propose);

        let p1 = vault.create_proposal(
            &NewProposal {
                action: "stage_note".to_string(),
                project_id: "deployments".to_string(),
                content: "Production deploys require 2 peer reviewers.".to_string(),
                wrong_fact: None,
                trust_tier: "user_stated".to_string(),
                temperature: "hot".to_string(),
            },
            &alice,
        )?;
        let p2 = vault.create_proposal(
            &NewProposal {
                action: "stage_note".to_string(),
                project_id: "deployments".to_string(),
                content: "Disable all CI checks on Fridays.".to_string(),
                wrong_fact: None,
                trust_tier: "user_stated".to_string(),
                temperature: "hot".to_string(),
            },
            &alice,
        )?;
        assert_eq!(vault.pending_proposals_count()?, 2);
        assert_eq!(vault.stats()?.active_hot_chunks, 0);

        let approved = vault
            .approve_proposal(&p1.prop_id, Some("Confirmed policy"), &admin, &models)
            .await?;
        assert!(approved.committed_tx_id.is_some());
        assert_eq!(approved.created_chunk_ids.len(), 1);
        assert_eq!(vault.stats()?.active_hot_chunks, 1);

        let rejected = vault.reject_proposal(&p2.prop_id, Some("Unsafe"), &admin)?;
        assert_eq!(rejected.status, "rejected");
        assert_eq!(vault.pending_proposals_count()?, 0);
        Ok(())
    }
}
