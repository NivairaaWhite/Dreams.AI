# Security Policy & Threat Model

## `dreams chat serve` Threat Model

`dreams chat serve` embeds a local HTTP server and Studio UI that can trigger model inference, training, data ingestion (`devour`), and tool-using agent runs. Without authentication and origin checks, any website open in a user's browser could issue cross-site requests to `http://127.0.0.1:8787` (or `--lan` addresses) and drive agent tools.

### Secure-by-Default Controls

1. **Access Token Authentication (Required by Default)**
   - On first start, `dreams chat serve` generates a random 128-bit hex token, persists it to `<workspace>/config.json` (`server.token`), and prints the authenticated Studio URL (`?token=...`) to the terminal.
   - All `/api/*` and `/v1/*` endpoints (except `/api/health` and `/api/studio/config`) require `Authorization: Bearer <token>`.
   - `--no-auth` disables token auth **only** when bound to loopback (`127.0.0.1`, `localhost`, `::1`). Using `--no-auth` with `--lan` or any non-loopback host is refused.

2. **CORS & Cross-Site Request Protection**
   - When `server.cors_origins` is empty, only the server's own origin is allowed; arbitrary `Origin` headers are never reflected.
   - Wildcard `"*"` in `server.cors_origins` is never permitted for `/api/agent*` or token-authenticated endpoints.
   - State-changing `POST`/`PUT`/`DELETE`/`PATCH` requests require `Content-Type: application/json`, reject `Sec-Fetch-Site: cross-site`, and reject cross-origin requests not explicitly allow-listed.

3. **DNS Rebinding Protection (`Host` Header Validation)**
   - Requests with a `Host` header not matching a loopback address, the configured server host, or `server.allowed_hosts` are rejected with `403 Forbidden`.

4. **Agent Permission Policy & Path Scoping**
   - HTTP `/api/agent` runs default to `read` + `memory` + `compute` permissions only. `write`, `exec`, and `net` require either explicit configuration (`server.agent_grants = ["write", "net"]`) or interactive per-call approval in the Studio UI (`allow_prompt: true` + `/api/agent/approve`).
   - HTTP-initiated agent file tools are scoped to `<workspace>` plus any explicit `server.agent_roots` entries, canonicalized to reject `..` and symlink escapes.
   - CLI `dreams agent run` also defaults to `read` + `memory` + `compute`, with `--grant all` (or `--grant write,net`) available for explicit power-user elevation.
