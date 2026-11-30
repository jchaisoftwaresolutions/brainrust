# Connecting BrainRust to Open WebUI (Visual Step-by-Step Guide)

Open WebUI connects to BrainRust over **MCP (Streamable HTTP)** at:

```text
http://<YOUR_BRAINRUST_HOST>:8765/mcp
```

> **Running Open WebUI in Docker on the same machine?**
> Use `http://host.docker.internal:8765/mcp` (after running `brainrust setup --lan --service` or `brainrust serve --http --host 0.0.0.0 --port 8765`).

Because Open WebUI separates **connection setup**, **user/group permissions**, and **per-model tool activation**, follow all three visual steps below in order.

---

## Step 1 — Add BrainRust as an External Tool Server

1. Open Open WebUI as an **Admin**.
2. Go to **Admin Panel → Settings → Integrations → External Tool Servers** and click **`+` (Add)**.
3. **Important:** Switch **Type** from `OpenAPI` to **`MCP (Streamable HTTP)`**.
4. Enter the URL (e.g. `http://host.docker.internal:8765/mcp` or `http://192.168.1.50:8765/mcp`).
5. Set **ID** to `brainrust` (required so Open WebUI can register and address the server cleanly).
6. Click **Save** (or the verify checkmark first to confirm connectivity).

![Open WebUI Step 1: Add MCP Streamable HTTP External Tool Server](images/openwebui-1-add-connection.png)

---

## Step 2 — Grant Access Permissions (Private → Public or Group)

New external tools default to **Private (Admins only)** or restricted access. Regular chats or non-admin users will not see the tool until you grant access.

1. Click the **Access / Visibility** (lock/shield) button next to your `brainrust` tool server entry.
2. Change **Visibility** from **Private** to **Public** (for all logged-in users) — or keep **Restricted** and explicitly add the user groups that should have memory access.
3. Click **Save**.

![Open WebUI Step 2: Grant Public or Group Access to BrainRust Tool](images/openwebui-2-grant-access.png)

---

## Step 3 — Enable BrainRust on Your Model & Set Native Function Calling

Even after registering the tool globally, each Open WebUI model must explicitly enable it:

1. Go to **Workspace → Models** and click **Edit** on the model you chat with.
2. Scroll to **Tools** and check **`brainrust`**.
3. Open **Advanced Params** (or Capabilities) and set **Function Calling** to **`Native`** (recommended for GPT, Qwen, Llama 3+, Claude, and Gemma models that support OpenAI tool calls).
4. Click **Save & Update**.

![Open WebUI Step 3: Enable BrainRust Tool on Model with Native Function Calling](images/openwebui-3-enable-on-model.png)

---

## Verify Inside Chat

Start a new chat with that model and try either:
- Prompting directly: *"Use `/brainrust status` and list my BrainRust vaults."*
- Natural language: *"Remember in my shared vault that our staging PostgreSQL port is 5433."*

## Open WebUI Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `Connection refused` or timeout saving server | BrainRust bound to `127.0.0.1` instead of `0.0.0.0`, or Docker URL wrong | Run `brainrust setup --lan --service` (or toggle **Bind Host → `0.0.0.0`** in the Web GUI Settings tab) and use `http://host.docker.internal:8765/mcp` from Docker |
| Tool returns 404 or schema parse error on connect | Tool **Type** left on `OpenAPI` instead of `MCP (Streamable HTTP)` | Edit the External Tool Server and switch Type to **MCP (Streamable HTTP)** |
| Save button warns about missing identifier | Tool **ID** left blank | Enter `brainrust` in the **ID** field |
| Model never sees or calls `search_memory` | Visibility still **Private**, OR tool not checked on the model, OR Function Calling = `Default` | Complete Step 2 (Public/Group access) and Step 3 (`brainrust` checked + Function Calling = `Native`) |
| Break-Glass lookup returns a `LOCKED` link | Working as designed — `breakglass` requires explicit human unlock | Click the printed `http://127.0.0.1:8765/unlock/bgreq:...` link (or open the Web GUI) to approve a 1-use or 5-min lease, then retry |
