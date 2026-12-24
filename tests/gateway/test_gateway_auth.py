"""Tests for Gateway authentication, session-bound WS revocation, Origin/Host/IPv6 validation, and UI reconnect safety."""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import aiohttp
import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from omniagent.config.loader import load_config
from omniagent.config.models import GatewayConfig, OmniAgentConfig
from omniagent.gateway.router import OutgoingMessage
from omniagent.gateway.server import GatewayServer, format_gateway_access_host

WEB_UI_PATH = Path(__file__).resolve().parents[2] / "omniagent" / "gateway" / "web_ui.html"


def _make_server(tmp_path, monkeypatch, config_path=None, **gateway_kwargs) -> GatewayServer:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = OmniAgentConfig(gateway=GatewayConfig(**gateway_kwargs))
    server = GatewayServer(cfg, config_path=config_path)

    async def echo_handler(incoming):
        return OutgoingMessage(
            session_id=incoming.session_id or "s1",
            content=f"echo:{incoming.content}",
            metadata={},
        )

    server.router.set_agent_handler(echo_handler)
    return server


def test_format_gateway_access_host_maps_wildcards_and_ipv6():
    assert format_gateway_access_host("0.0.0.0") == "127.0.0.1"
    assert format_gateway_access_host("::") == "[::1]"
    assert format_gateway_access_host("::1") == "[::1]"
    assert format_gateway_access_host("0:0:0:0:0:0:0:1") == "[::1]"
    assert format_gateway_access_host("127.0.0.1") == "127.0.0.1"
    assert format_gateway_access_host("gateway.local") == "gateway.local"


def test_unauthenticated_endpoints_and_query_tokens_are_rejected(tmp_path, monkeypatch):
    async def run():
        server = _make_server(tmp_path, monkeypatch, auth_token=None, require_auth=True)
        assert server.auth_token and len(server.auth_token) >= 32
        assert server._token_auto_generated is True

        async with TestClient(TestServer(server.app)) as client:
            resp = await client.get("/health")
            assert resp.status == 200
            assert await resp.json() == {"status": "healthy"}

            for method, path, kwargs in [
                ("GET", "/api/config", {}),
                ("GET", "/api/sessions", {}),
                ("GET", "/api/approvals", {}),
                ("POST", "/api/approvals/req-1/approve", {}),
                ("POST", "/message", {"json": {"content": "hello"}}),
            ]:
                r = await client.request(method, path, **kwargs)
                assert r.status == 401, f"Expected 401 for {method} {path}, got {r.status}"

            # Reusable API token in URL query string is NOT accepted on /ws
            with pytest.raises(aiohttp.WSServerHandshakeError) as exc_info:
                async with client.ws_connect(f"/ws?token={server.auth_token}"):
                    pass
            assert exc_info.value.status == 401

            # Plain unauthenticated /ws rejected with 401
            with pytest.raises(aiohttp.WSServerHandshakeError) as exc_info:
                async with client.ws_connect("/ws"):
                    pass
            assert exc_info.value.status == 401

            # Non-ASCII Bearer token returns 401 cleanly (no TypeError/500)
            r = await client.get(
                "/api/sessions",
                headers={"Authorization": "Bearer non-ascii-令牌"},
            )
            assert r.status == 401

    asyncio.run(run())


def test_logout_revokes_live_cookie_websocket_without_affecting_bearer_websocket(tmp_path, monkeypatch):
    async def run():
        token = "test-secret-gateway-token-123456"
        server = _make_server(tmp_path, monkeypatch, auth_token=token, require_auth=True)

        async with TestClient(TestServer(server.app)) as client:
            bearer_headers = {"Authorization": f"Bearer {token}"}

            # Single-use bootstrap code mints a separate revocable session cookie
            code = server.create_bootstrap_code()
            resp = await client.get(f"/?code={code}", allow_redirects=False)
            assert resp.status == 302
            assert resp.headers["Location"] == "/"
            assert resp.headers.get("Cache-Control") == "no-store"
            set_cookie = resp.headers.get("Set-Cookie", "")
            assert "HttpOnly" in set_cookie
            assert "SameSite=Strict" in set_cookie
            assert token not in set_cookie

            # Replaying the same single-use bootstrap code fails with 401
            assert (await client.get(f"/?code={code}", allow_redirects=False)).status == 401

            # Expired bootstrap code fails with 401
            expired_code = server.create_bootstrap_code(ttl_seconds=-1)
            assert (await client.get(f"/?code={expired_code}", allow_redirects=False)).status == 401

            # Keep BOTH a cookie-authenticated WS and a Bearer-authenticated WS open simultaneously
            async with client.ws_connect("/ws") as cookie_ws, client.ws_connect(
                "/ws", headers=bearer_headers
            ) as bearer_ws:
                await cookie_ws.send_json({"content": "before-logout"})
                assert (await cookie_ws.receive_json())["content"] == "echo:before-logout"

                await bearer_ws.send_json({"content": "bearer-before"})
                assert (await bearer_ws.receive_json())["content"] == "echo:bearer-before"

                # Revoke the browser session via /api/auth/logout while sockets are still open
                logout = await client.post("/api/auth/logout")
                assert logout.status == 200

                # Cookie-bound WS MUST be closed by the server with code 4401
                close_msg = await cookie_ws.receive(timeout=2.0)
                assert close_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                if close_msg.type == aiohttp.WSMsgType.CLOSE:
                    assert close_msg.data == 4401

                # Subsequent HTTP requests using the cleared cookie fail with 401
                assert (await client.get("/api/sessions")).status == 401

                # Independent Bearer-authenticated WS remains open and functional
                await bearer_ws.send_json({"content": "bearer-after"})
                assert (await bearer_ws.receive_json())["content"] == "echo:bearer-after"

    asyncio.run(run())


def test_expired_browser_session_closes_live_websocket_before_dispatch(tmp_path, monkeypatch):
    async def run():
        token = "expiry-secret-token-123456"
        server = _make_server(tmp_path, monkeypatch, auth_token=token, require_auth=True)
        dispatched = []

        async def track_handler(incoming):
            dispatched.append(incoming.content)
            return OutgoingMessage(session_id=incoming.session_id or "s1", content="ok", metadata={})

        server.router.set_agent_handler(track_handler)

        async with TestClient(TestServer(server.app)) as client:
            login = await client.post("/api/auth/login", json={"token": token})
            assert login.status == 200

            async with client.ws_connect("/ws") as ws:
                # Expire the active browser session on the server side
                for sess_key in list(server._browser_sessions.keys()):
                    server._browser_sessions[sess_key] = 0.0

                await ws.send_json({"content": "after-expiry"})
                msg = await ws.receive(timeout=2.0)
                assert msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                if msg.type == aiohttp.WSMsgType.CLOSE:
                    assert msg.data == 4401

        assert dispatched == []

    asyncio.run(run())


def test_login_endpoint_and_consistent_content_type_enforcement(tmp_path, monkeypatch):
    async def run():
        token = "login-secret-token-abcdef"
        server = _make_server(tmp_path, monkeypatch, auth_token=token, require_auth=True)

        async with TestClient(TestServer(server.app)) as client:
            auth_headers = {"Authorization": f"Bearer {token}"}

            for method, path, data in [
                ("POST", "/message", '{"content":"hi"}'),
                ("POST", "/api/auth/login", json.dumps({"token": token})),
                ("PATCH", "/api/config", '{"agent":{"max_tokens":1000}}'),
                ("PATCH", "/api/sessions/s1", '{"action":"close"}'),
                ("POST", "/api/sessions", '{"user_id":"u1"}'),
            ]:
                r = await client.request(
                    method,
                    path,
                    headers={**auth_headers, "Content-Type": "text/plain"},
                    data=data,
                )
                assert r.status == 415, f"Expected 415 for {method} {path}, got {r.status}"

            # Bodyless POST /api/sessions continues to work
            r_empty = await client.post("/api/sessions", headers=auth_headers)
            assert r_empty.status == 201

            # Wrong login token returns 401 (including non-ASCII)
            assert (await client.post("/api/auth/login", json={"token": "wrong"})).status == 401
            assert (await client.post("/api/auth/login", json={"token": "错误令牌"})).status == 401

            # Valid login sets revocable session cookie distinct from API token
            resp = await client.post("/api/auth/login", json={"token": token})
            assert resp.status == 200
            set_cookie = resp.headers.get("Set-Cookie", "")
            assert "HttpOnly" in set_cookie
            assert "SameSite=Strict" in set_cookie
            assert token not in set_cookie
            assert (await client.get("/api/sessions")).status == 200

    asyncio.run(run())


def test_origin_host_ipv6_wildcard_and_malformed_authority_checks(tmp_path, monkeypatch):
    async def run():
        token = "origin-test-token-123456"
        server = _make_server(
            tmp_path,
            monkeypatch,
            host="127.0.0.1",
            auth_token=token,
            require_auth=True,
            allowed_origins=["https://agent.example.test"],
        )

        async with TestClient(TestServer(server.app)) as client:
            auth_headers = {"Authorization": f"Bearer {token}"}
            server_port = client.server.port

            for bad_origin in (
                "https://evil.example",
                "http://evil.example",
                "null",
                "http://[::1",
                "http://[invalid-ipv6]:8080",
                f"http://127.0.0.1:{server_port + 1}",
                f"https://127.0.0.1:{server_port}",
            ):
                with pytest.raises(aiohttp.WSServerHandshakeError) as exc_info:
                    async with client.ws_connect(
                        "/ws",
                        headers={**auth_headers, "Origin": bad_origin},
                    ):
                        pass
                assert exc_info.value.status == 403, f"Expected 403 for Origin={bad_origin}"

                r = await client.get(
                    "/api/config",
                    headers={**auth_headers, "Origin": bad_origin},
                )
                assert r.status == 403, f"Expected 403 for Origin={bad_origin}"

            for good_headers in (
                {**auth_headers, "Origin": f"http://127.0.0.1:{server_port}"},
                {**auth_headers, "Origin": f"http://localhost:{server_port}"},
                {
                    **auth_headers,
                    "Host": f"[0:0:0:0:0:0:0:1]:{server_port}",
                    "Origin": f"http://[0:0:0:0:0:0:0:1]:{server_port}",
                },
                {
                    **auth_headers,
                    "Host": "agent.example.test",
                    "Origin": "https://agent.example.test",
                },
            ):
                r = await client.get("/api/sessions", headers=good_headers)
                assert r.status == 200, f"Expected 200 for headers={good_headers}"

            for bad_host in ("attacker.example", f"attacker.example:{server_port}", "127.0.0.1.evil.test"):
                r = await client.get("/health", headers={"Host": bad_host})
                assert r.status == 403, f"Expected 403 for Host={bad_host}"

    asyncio.run(run())


def test_wildcard_bind_enforces_trusted_hosts_with_and_without_auth(tmp_path, monkeypatch):
    async def run():
        for require_auth in (True, False):
            token = "wildcard-token-123"
            server = _make_server(
                tmp_path,
                monkeypatch,
                host="0.0.0.0",
                require_auth=require_auth,
                auth_token=token if require_auth else None,
                trusted_hosts=["trusted.internal"],
            )
            headers = {"Authorization": f"Bearer {token}"} if require_auth else {}

            async with TestClient(TestServer(server.app)) as client:
                assert (await client.get("/api/sessions", headers={**headers, "Host": "evil.example"})).status == 403
                assert (await client.get("/api/sessions", headers={**headers, "Host": "0.0.0.0"})).status == 403
                assert (
                    await client.get("/api/sessions", headers={**headers, "Host": "trusted.internal"})
                ).status == 200
                assert (await client.get("/api/sessions", headers=headers)).status == 200

    asyncio.run(run())


def test_patch_config_preserves_env_token_across_custom_config_path(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNIAGENT_GATEWAY_TOKEN", "env-gateway-secret-999")
    cfg_path = tmp_path / "custom_gateway.yaml"

    async def run():
        server = _make_server(tmp_path, monkeypatch, config_path=cfg_path, require_auth=True)
        assert server.auth_token == "env-gateway-secret-999"

        async with TestClient(TestServer(server.app)) as client:
            headers = {"Authorization": "Bearer env-gateway-secret-999"}

            # Config API masks gateway.auth_token with constant mask
            get_resp = await client.get("/api/config", headers=headers)
            assert get_resp.status == 200
            assert (await get_resp.json())["gateway"]["auth_token"] == "****"

            # PATCH updates non-sensitive setting without materializing env token or null
            resp = await client.patch("/api/config", headers=headers, json={"agent": {"max_tokens": 2048}})
            assert resp.status == 200

        raw_disk = cfg_path.read_text(encoding="utf-8")
        assert "env-gateway-secret-999" not in raw_disk
        parsed_disk = yaml.safe_load(raw_disk)
        assert "auth_token" not in parsed_disk.get("gateway", {})

        reloaded = load_config(cfg_path)
        assert reloaded.gateway.auth_token == "env-gateway-secret-999"
        assert reloaded.agent.max_tokens == 2048

    asyncio.run(run())


def test_web_ui_ws_reconnect_auth_loss_and_send_reset_with_node():
    node = shutil.which("node")
    if not node:
        return

    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[1], "utf8");
const m = html.match(/<script nonce="__CSP_NONCE__">([\s\S]*?)<\/script>/);
assert.ok(m, "nonce script block missing");

class FakeEl {
  constructor(id = "") {
    this.id = id;
    this.style = {};
    this.value = "";
    this.disabled = false;
    this.textContent = "";
    this.innerHTML = "";
    this.children = [];
    this.listeners = {};
    this.classList = {
      _s: new Set(),
      add: (c) => this.classList._s.add(c),
      remove: (c) => this.classList._s.delete(c),
      contains: (c) => this.classList._s.has(c),
      toggle: () => {},
    };
  }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  focus() {}
}

const ids = {};
for (const id of [
  "chat", "msg-input", "send-btn", "typing", "welcome", "status-dot",
  "status-text", "auth-overlay", "auth-error", "auth-token-input", "auth-form",
]) {
  ids[id] = new FakeEl(id);
}

let sockets = [];
let timers = new Map();
let nextTimer = 1;
let sessionApiStatus = 201;

class FakeWS {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 3;
  constructor(url) {
    this.url = url;
    this.readyState = FakeWS.CONNECTING;
    sockets.push(this);
  }
  close() {
    this.readyState = FakeWS.CLOSED;
  }
  send() {}
}

const sandbox = {
  console,
  Map,
  Set,
  Date,
  Math,
  Number,
  String,
  Object,
  Array,
  JSON,
  encodeURIComponent,
  location: { protocol: "http:", host: "127.0.0.1:18790" },
  WebSocket: FakeWS,
  setTimeout: (fn) => { const id = nextTimer++; timers.set(id, fn); return id; },
  clearTimeout: (id) => { timers.delete(id); },
  setInterval: () => 1,
  clearInterval: () => {},
  fetch: async (url) => {
    if (url === "/api/sessions") {
      return {
        ok: sessionApiStatus >= 200 && sessionApiStatus < 300,
        status: sessionApiStatus,
        json: async () => (sessionApiStatus === 401 ? { error: "Unauthorized" } : { id: "s1" }),
      };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  },
  document: {
    body: new FakeEl("body"),
    createElement: () => new FakeEl(),
    getElementById: (id) => ids[id] || null,
    querySelectorAll: () => [],
    querySelector: () => null,
  },
};

vm.createContext(sandbox);
vm.runInContext(
  m[1] + "\nglobalThis.__state = { connect, send, showAuthOverlay, getIsSending: () => isSending, setIsSending: (v) => { isSending = v; } };",
  sandbox
);

(async () => {
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(sockets.length, 1);

  sockets[0].readyState = FakeWS.OPEN;
  sockets[0].onopen();
  sandbox.__state.setIsSending(true);
  ids["send-btn"].disabled = true;
  await sockets[0].onclose();

  assert.strictEqual(sandbox.__state.getIsSending(), false);
  assert.strictEqual(ids["send-btn"].disabled, false);
  assert.strictEqual(timers.size, 1, "One reconnect timer scheduled while authenticated");

  sessionApiStatus = 401;
  const [tid, reconnectFn] = [...timers.entries()][0];
  timers.delete(tid);
  reconnectFn();
  assert.strictEqual(sockets.length, 2);

  await sockets[1].onclose();
  assert.strictEqual(ids["auth-overlay"].classList.contains("visible"), true);
  assert.strictEqual(timers.size, 0, "No reconnect loop after 401 auth loss");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node, "-e", script, str(WEB_UI_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
