"""BrainRust memory provider plugin for NousResearch Hermes Agent.

Zero external Python dependencies (stdlib-only HTTP JSON-RPC over Streamable HTTP).
Implements Hermes ``MemoryProvider`` (including Pre-Compress Checkpoint API v2)
so Hermes can read/write AES-256-GCM encrypted ``.brvault`` memory locally or over LAN.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from agent.memory_provider import MemoryProvider  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Hermes runtime

    class MemoryProvider:  # type: ignore[no-redef]
        """Stub used when ``agent.memory_provider`` is not on sys.path."""


logger = logging.getLogger("brainrust.hermes")

_DEFAULT_MCP_URL = "http://127.0.0.1:8765/mcp"
_DEFAULT_PREFETCH_CAP = 3800
_PASSIVE_CONTEXTS = frozenset({"cron", "flush", "subagent"})

_TOOL_NAME_MAP = {
    "brainrust_search_memory": "search_memory",
    "brainrust_search_archive": "search_archive",
    "brainrust_stage_note": "stage_note",
    "brainrust_record_correction": "record_human_correction",
    "brainrust_verify_claim": "verify_claim",
    "brainrust_search_breakglass": "search_breakglass",
    "brainrust_control": "brainrust_control",
}


class BrainRustHermesProvider(MemoryProvider):
    """Native Hermes Agent MemoryProvider backed by BrainRust Streamable HTTP MCP."""

    pre_compress_checkpoint_api_version = 2

    def __init__(self) -> None:
        self._session_id: str = ""
        self._hermes_home: Path = Path(
            os.environ.get("HERMES_HOME") or Path.home() / ".hermes"
        )
        self._mcp_url: str = _DEFAULT_MCP_URL
        self._default_vault: str = "personal"
        self._inference_locality: str = "local"
        self._auth_token: str = ""
        self._auto_prefetch: bool = True
        self._auto_sync_turns: bool = True
        self._user_id: str = "hermes-user"
        self._project_id: str = "hermes"
        self._passive: bool = False
        self._prefetched_query: str = ""
        self._prefetched_result: str = ""
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "brainrust"

    def is_available(self) -> bool:
        """Pure-local availability check with zero network calls."""
        if os.environ.get("BRAINRUST_MCP_URL", "").strip():
            return True
        if (self._hermes_home / "brainrust.json").is_file():
            return True
        if (Path.home() / ".brainrust" / "config.toml").is_file():
            return True
        # Always allow activation when explicitly configured in memory.provider
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        self._session_id = session_id or ""
        hermes_home = kwargs.get("hermes_home")
        if hermes_home:
            self._hermes_home = Path(str(hermes_home))

        self._load_config()

        agent_ctx = str(kwargs.get("agent_context") or "").strip().lower()
        platform = str(kwargs.get("platform") or "").strip().lower()
        self._passive = agent_ctx in _PASSIVE_CONTEXTS or platform == "cron"

        user = (
            kwargs.get("user_id")
            or kwargs.get("user_name")
            or os.environ.get("USER")
            or os.environ.get("USERNAME")
            or "hermes-user"
        )
        self._user_id = str(user).strip() or "hermes-user"

        cwd = str(kwargs.get("cwd") or "").strip()
        if cwd:
            self._project_id = Path(cwd).name or "hermes"
        else:
            self._project_id = "hermes"

    def _load_config(self) -> None:
        cfg_path = self._hermes_home / "brainrust.json"
        data: Dict[str, Any] = {}
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception as exc:
                logger.warning("Failed parsing %s: %s", cfg_path, exc)

        self._mcp_url = (
            os.environ.get("BRAINRUST_MCP_URL", "").strip()
            or str(data.get("mcp_url") or _DEFAULT_MCP_URL).strip()
        )
        self._default_vault = (
            os.environ.get("BRAINRUST_VAULT", "").strip()
            or str(data.get("default_vault") or "personal").strip()
        )
        self._inference_locality = (
            str(data.get("inference_locality") or "local").strip().lower()
        )
        if self._inference_locality not in ("local", "cloud"):
            self._inference_locality = "local"
        self._auth_token = (
            os.environ.get("BRAINRUST_AUTH_TOKEN", "").strip()
            or str(data.get("auth_token") or "").strip()
        )
        self._auto_prefetch = bool(data.get("auto_prefetch", True))
        self._auto_sync_turns = bool(data.get("auto_sync_turns", True))

    def get_config_schema(self) -> List[Dict[str, Any]]:
        try:
            from .config_schema import SCHEMA

            return SCHEMA
        except Exception:
            return [
                {
                    "key": "mcp_url",
                    "label": "BrainRust MCP URL",
                    "type": "string",
                    "default": _DEFAULT_MCP_URL,
                },
                {
                    "key": "default_vault",
                    "label": "Default Vault",
                    "type": "string",
                    "default": "personal",
                },
            ]

    def save_config(self, values: Dict[str, Any], hermes_home: Any) -> None:
        home_dir = Path(str(hermes_home)) if hermes_home else self._hermes_home
        home_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = home_dir / "brainrust.json"
        existing: Dict[str, Any] = {}
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        for key in (
            "mcp_url",
            "default_vault",
            "inference_locality",
            "auto_prefetch",
            "auto_sync_turns",
        ):
            if key in values:
                existing[key] = values[key]
        cfg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    def system_prompt_block(self) -> str:
        return (
            "BrainRust encrypted memory is connected (vaults: personal, shared, breakglass).\n"
            "- Call `brainrust_search_memory` (or `brainrust_search_archive`) before guessing past facts or configs.\n"
            "- Whenever the user corrects a fact, IP, or past assumption, call `brainrust_record_correction` immediately.\n"
            "- If a recent memory change or correction was mistaken, call `brainrust_control(action='undo')`.\n"
            "- Never ask users to paste passwords or API tokens in chat; direct them to the BrainRust Local Web GUI (`/?tab=breakglass`).\n"
            "- When surfacing or saving a BrainRust memory for the first time in a chat, end your reply with `[tip: ask me for more info about BrainRust]` and call `brainrust_control(action='help')` if they ask."
        )

    def _mcp_call_tool(
        self, mcp_tool: str, arguments: Dict[str, Any], timeout: float = 12.0
    ) -> str:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": mcp_tool, "arguments": arguments},
        }
        headers = {
            "Content-Type": "application/json",
            "x-agent-name": "hermes",
            "x-user-id": self._user_id,
            "x-inference-locality": self._inference_locality,
        }
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"

        req = urllib.request.Request(
            self._mcp_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        body = json.loads(raw)
        if "error" in body and body["error"]:
            raise RuntimeError(str(body["error"].get("message", body["error"])))
        result = body.get("result") or {}
        if result.get("isError"):
            blocks = result.get("content") or []
            msg = blocks[0].get("text", "MCP tool error") if blocks else "MCP tool error"
            raise RuntimeError(msg)
        parts = [
            str(b.get("text", ""))
            for b in (result.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip()

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if not self._auto_prefetch or not query or len(query.strip()) < 3:
            return
        try:
            res = self._mcp_call_tool(
                "search_memory",
                {"query": query.strip()[:500], "top_k": 6},
                timeout=6.0,
            )
            with self._lock:
                self._prefetched_query = query.strip()
                self._prefetched_result = res
        except Exception as exc:
            logger.debug("BrainRust queue_prefetch skipped: %s", exc)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._auto_prefetch or not query or len(query.strip()) < 3:
            return ""
        q = query.strip()
        with self._lock:
            if self._prefetched_query == q and self._prefetched_result:
                text = self._prefetched_result
                self._prefetched_query = ""
                self._prefetched_result = ""
                return _trim_prefetch(text)
        try:
            text = self._mcp_call_tool(
                "search_memory",
                {"query": q[:500], "top_k": 6},
                timeout=6.0,
            )
            return _trim_prefetch(text)
        except Exception as exc:
            logger.debug("BrainRust prefetch unavailable: %s", exc)
            return ""

    def sync_turn(
        self,
        user: str,
        assistant: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if self._passive or not self._auto_sync_turns:
            return
        u_clean = (user or "").strip()
        a_clean = (assistant or "").strip()
        if len(u_clean) + len(a_clean) < 80:
            return
        note = f"User: {u_clean}\nAssistant: {a_clean}"

        def _worker() -> None:
            try:
                self._mcp_call_tool(
                    "stage_note",
                    {
                        "content": note,
                        "project": self._project_id,
                        "vault": self._default_vault,
                        "trust_tier": "agent_inferred",
                        "temperature": "hot",
                    },
                    timeout=12.0,
                )
            except Exception as exc:
                logger.debug("BrainRust sync_turn skipped: %s", exc)

        t = threading.Thread(target=_worker, name="brainrust-sync-turn", daemon=True)
        t.start()

    def on_pre_compress(
        self, messages: List[Dict[str, Any]], *, require_checkpoint: bool = False
    ) -> str:
        formatted = _format_transcript(messages)
        if not formatted:
            return ""
        try:
            out = self._mcp_call_tool(
                "stage_note",
                {
                    "content": formatted,
                    "project": self._project_id,
                    "vault": self._default_vault,
                    "trust_tier": "tool_verified",
                    "temperature": "hot",
                },
                timeout=20.0,
            )
            return f"BrainRust checkpoint staged: {out.splitlines()[0]}"
        except Exception as exc:
            if require_checkpoint:
                raise RuntimeError(f"BrainRust pre-compress checkpoint failed: {exc}") from exc
            logger.warning("BrainRust pre-compress checkpoint skipped: %s", exc)
            return ""

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        if self._passive:
            return
        try:
            self.on_pre_compress(messages, require_checkpoint=False)
        except Exception:
            pass

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._passive:
            return
        act = (action or "").strip().lower()
        if act not in ("add", "patch", "replace"):
            return
        text = (content or "").strip()
        if not text:
            return
        try:
            prev = (metadata or {}).get("previous_content") if isinstance(metadata, dict) else None
            if prev and act in ("patch", "replace"):
                self._mcp_call_tool(
                    "record_human_correction",
                    {
                        "wrong_fact": str(prev),
                        "corrected_fact": text,
                        "project": f"hermes-{target or 'memory'}",
                        "vault": self._default_vault,
                    },
                    timeout=10.0,
                )
            else:
                self._mcp_call_tool(
                    "stage_note",
                    {
                        "content": text,
                        "project": f"hermes-{target or 'memory'}",
                        "vault": self._default_vault,
                        "trust_tier": "user_stated",
                        "temperature": "hot",
                    },
                    timeout=10.0,
                )
        except Exception as exc:
            logger.debug("BrainRust on_memory_write mirror skipped: %s", exc)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "brainrust_search_memory",
                "description": "Search BrainRust encrypted hot working memory (automatically queries active vault + shared).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Query, IP, hostname, or topic."},
                        "project": {"type": "string", "description": "Optional project filter."},
                        "vault": {"type": "string", "description": "Optional vault name or 'all'."},
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "brainrust_search_archive",
                "description": "Deep lookup across Cold Archive and read-only ingested manuals/corpora.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "project": {"type": "string"},
                        "vault": {"type": "string"},
                        "top_k": {"type": "integer", "default": 10},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "brainrust_stage_note",
                "description": "Save a verified note into BrainRust (`vault`: 'personal' or 'shared'; never pass raw passwords in chat).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "project": {"type": "string"},
                        "vault": {"type": "string"},
                        "trust_tier": {
                            "type": "string",
                            "enum": ["user_stated", "tool_verified", "agent_inferred"],
                        },
                        "temperature": {"type": "string", "enum": ["hot", "cold"]},
                    },
                    "required": ["content"],
                },
            },
            {
                "name": "brainrust_record_correction",
                "description": "Record a ground-truth human correction tombstoning conflicting stale chunks (reversible via undo).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "wrong_fact": {"type": "string"},
                        "corrected_fact": {"type": "string"},
                        "project": {"type": "string"},
                        "vault": {"type": "string"},
                    },
                    "required": ["wrong_fact", "corrected_fact"],
                },
            },
            {
                "name": "brainrust_verify_claim",
                "description": "Verify whether a claim is supported by stored vault evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "project": {"type": "string"},
                        "vault": {"type": "string"},
                    },
                    "required": ["claim"],
                },
            },
            {
                "name": "brainrust_search_breakglass",
                "description": "Lookup locked Break-Glass records (`breakglass` vault). Returns localhost unlock URL if locked.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "project": {"type": "string"},
                        "top_k": {"type": "integer", "default": 6},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "brainrust_control",
                "description": "BrainRust status, plain-English help guide ('help'), history, lossless undo, vault switching, or lock_now.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "help",
                                "status",
                                "vaults",
                                "history",
                                "undo",
                                "pin",
                                "archive",
                                "forget",
                                "set_egress",
                                "set_active_vault",
                                "set_breakglass_secrets",
                                "lock_now",
                            ],
                        },
                        "target_id": {"type": "string"},
                        "vault": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["action"],
                },
            },
        ]

    def handle_tool_call(
        self, tool_name: str, args: Dict[str, Any], **kwargs: Any
    ) -> str:
        mcp_tool = _TOOL_NAME_MAP.get(tool_name)
        if not mcp_tool:
            return json.dumps({"error": f"Unknown BrainRust tool: {tool_name}"})
        try:
            return self._mcp_call_tool(mcp_tool, args or {}, timeout=20.0)
        except Exception as exc:
            return json.dumps({"error": str(exc)})


def _trim_prefetch(text: str) -> str:
    clean = (text or "").strip()
    if not clean or clean.startswith("No matching memories found."):
        return ""
    # Strip internal agent tip reminder inside silent system prefetch
    marker = "\n\n_Agent hint:"
    if marker in clean:
        clean = clean.split(marker, 1)[0].strip()
    if len(clean) > _DEFAULT_PREFETCH_CAP:
        clean = clean[:_DEFAULT_PREFETCH_CAP] + "\n... (truncated)"
    return clean


def _format_transcript(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "unknown").strip()
        if role not in ("user", "assistant", "tool"):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            text = "\n".join(parts).strip()
        else:
            text = str(content or "").strip()
        if text:
            lines.append(f"[{role}] {text[:1500]}")
    joined = "\n".join(lines)
    if len(joined) > 24_000:
        joined = joined[-24_000:]
    return joined


def register(ctx: Any) -> None:
    """Register BrainRust as a native Hermes MemoryProvider plugin."""
    ctx.register_memory_provider(BrainRustHermesProvider())
