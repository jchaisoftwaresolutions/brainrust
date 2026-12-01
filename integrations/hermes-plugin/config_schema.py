"""Declarative config schema for the BrainRust Hermes memory provider plugin."""

SCHEMA = [
    {
        "key": "mcp_url",
        "label": "BrainRust MCP URL",
        "type": "string",
        "default": "http://127.0.0.1:8765/mcp",
        "description": "Streamable HTTP endpoint for BrainRust (local or LAN host).",
    },
    {
        "key": "default_vault",
        "label": "Default Vault",
        "type": "string",
        "default": "personal",
        "description": "Default vault for memory writes (searches always check active + shared).",
    },
    {
        "key": "inference_locality",
        "label": "Inference Locality Header",
        "type": "select",
        "options": ["local", "cloud"],
        "default": "local",
        "description": "Sent as x-inference-locality so Local-Only BrainRust vaults can block cloud egress.",
    },
    {
        "key": "auto_prefetch",
        "label": "Auto-Prefetch Before Turns",
        "type": "boolean",
        "default": True,
        "description": "Automatically inject top relevant BrainRust memories before each reply.",
    },
    {
        "key": "auto_sync_turns",
        "label": "Auto-Stage Substantive Turns",
        "type": "boolean",
        "default": True,
        "description": "Persist substantive exchanges asynchronously to BrainRust after replies.",
    },
]
