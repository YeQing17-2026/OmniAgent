"""Tests for Gateway authentication, session-bound WS revocation, Origin/Host/IPv6 validation, and UI reconnect safety."""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

from types import SimpleNamespace

import aiohttp
import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from click.testing import CliRunner

from omniagent.agents.events import AgentEvent, EventBus, EventType
from omniagent.cli.main import main as cli_main
from omniagent.config.loader import load_config
from omniagent.config.models import GatewayConfig, OmniAgentConfig
from omniagent.gateway.router import OutgoingMessage
from omniagent.gateway.server import GatewayServer, format_gateway_access_host
from omniagent.security.approval import ApprovalManager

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

        # Config API omits/masks token and PATCH does not materialize env token or null
        async with TestClient(TestServer(server.app)) as client:
            headers = {"Authorization": "Bearer env-gateway-secret-999"}

            get_resp = await client.get("/api/config", headers=headers)
            assert get_resp.status == 200
            assert (await get_resp.json())["gateway"]["auth_token"] is None

            resp = await client.patch("/api/config", headers=headers, json={"agent": {"max_tokens": 2048}})
            assert resp.status == 200

        raw_disk = cfg_path.read_text(encoding="utf-8")
        assert "env-gateway-secret-999" not in raw_disk
        parsed_disk = yaml.safe_load(raw_disk)
        assert "auth_token" not in parsed_disk.get("gateway", {})

        reloaded = load_config(cfg_path)
        assert reloaded.gateway.auth_token is None
        assert reloaded.agent.max_tokens == 2048
        # Fresh server constructed from reloaded config still picks up OMNIAGENT_GATEWAY_TOKEN
        server2 = GatewayServer(reloaded, config_path=cfg_path)
        assert server2.auth_token == "env-gateway-secret-999"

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


def test_expired_websocket_does_not_receive_outbound_approval_broadcasts(tmp_path, monkeypatch):
    """AUTH-07: expired cookie WS must not receive approval_required/resolved without inbound traffic."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        token = "broadcast-auth-token-123"
        event_bus = EventBus()
        approval_manager = ApprovalManager(storage_dir=tmp_path / "approvals")
        fake_agent = SimpleNamespace(event_bus=event_bus, approval_manager=approval_manager)
        server = GatewayServer(
            OmniAgentConfig(gateway=GatewayConfig(auth_token=token, require_auth=True)),
            agent=fake_agent,
        )

        async with TestClient(TestServer(server.app)) as client:
            bearer_headers = {"Authorization": f"Bearer {token}"}
            assert (await client.post("/api/auth/login", json={"token": token})).status == 200

            async with client.ws_connect("/ws") as cookie_ws, client.ws_connect(
                "/ws", headers=bearer_headers
            ) as bearer_ws:
                # Expire the browser session with NO inbound WS message
                for sess_key in list(server._browser_sessions.keys()):
                    server._browser_sessions[sess_key] = 0.0

                req = approval_manager.request_approval("exec_bash", "Sensitive op", "high")
                await event_bus.emit(
                    AgentEvent(
                        type=EventType.APPROVAL_REQUESTED,
                        data={
                            "request_id": req.id,
                            "tool": "bash",
                            "params": {"command": "secret_arg"},
                            "description": req.description,
                            "risk_level": "high",
                        },
                    )
                )

                # Expired cookie WS must be closed with 4401 and receive NO approval payload
                cookie_msg = await cookie_ws.receive(timeout=2.0)
                assert cookie_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                if cookie_msg.type == aiohttp.WSMsgType.CLOSE:
                    assert cookie_msg.data == 4401

                # Authorized Bearer WS still receives both approval_required and approval_resolved
                bearer_req = await bearer_ws.receive_json(timeout=2.0)
                assert bearer_req["type"] == "approval_required"
                assert bearer_req["request_id"] == req.id

                assert (
                    await client.post(f"/api/approvals/{req.id}/approve", headers=bearer_headers)
                ).status == 200
                bearer_res = await bearer_ws.receive_json(timeout=2.0)
                assert bearer_res == {"type": "approval_resolved", "request_id": req.id, "decision": "approve"}

    asyncio.run(run())


def test_unresolved_env_placeholder_auth_token_is_rejected(tmp_path, monkeypatch):
    """AUTH-08: unresolved ${VAR} template string must never be accepted as a live auth token."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("MISSING_GATEWAY_TOKEN", raising=False)

    cfg_path = tmp_path / "unresolved.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"gateway": {"auth_token": "${MISSING_GATEWAY_TOKEN}", "require_auth": True}}),
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    with pytest.raises(ValueError, match="unresolved environment variable placeholder"):
        GatewayServer(loaded, config_path=cfg_path)


def test_config_reload_updates_live_auth_policy_and_revokes_all_stale_websockets(tmp_path, monkeypatch):
    """AUTH-09: POST /api/config/reload revokes cookie AND Bearer WSs on token rotation or origin tightening."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg_path = tmp_path / "live_auth.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "gateway": {
                    "auth_token": "old-token-111",
                    "require_auth": True,
                    "allowed_origins": ["https://partner.example"],
                }
            }
        ),
        encoding="utf-8",
    )

    async def run():
        event_bus = EventBus()
        approval_manager = ApprovalManager(storage_dir=tmp_path / "approvals")
        fake_agent = SimpleNamespace(event_bus=event_bus, approval_manager=approval_manager)
        loaded = load_config(cfg_path)
        server = GatewayServer(loaded, agent=fake_agent, config_path=cfg_path)

        async with TestClient(TestServer(server.app)) as client:
            old_headers = {"Authorization": "Bearer old-token-111"}
            new_headers = {"Authorization": "Bearer new-token-222"}

            # 1. Token rotation closes BOTH cookie WS AND Bearer WS
            assert (await client.post("/api/auth/login", json={"token": "old-token-111"})).status == 200
            async with client.ws_connect("/ws") as old_cookie_ws, client.ws_connect(
                "/ws", headers=old_headers
            ) as old_bearer_ws:
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "gateway": {
                                "auth_token": "new-token-222",
                                "require_auth": True,
                                "allowed_origins": ["https://partner.example"],
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                reload_resp = await client.post("/api/config/reload", headers=old_headers)
                assert reload_resp.status == 200

                for stale_ws in (old_cookie_ws, old_bearer_ws):
                    close_msg = await stale_ws.receive(timeout=2.0)
                    assert close_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                    if close_msg.type == aiohttp.WSMsgType.CLOSE:
                        assert close_msg.data == 4401

            # Old token is rejected, new token is accepted
            assert (await client.get("/api/sessions", headers=old_headers)).status == 401
            assert (await client.get("/api/sessions", headers=new_headers)).status == 200

            # 2. Removing an allowed_origin closes existing WSs and blocks new requests from that origin
            async with client.ws_connect(
                "/ws",
                headers={**new_headers, "Origin": "https://partner.example"},
            ) as partner_ws:
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "gateway": {
                                "auth_token": "new-token-222",
                                "require_auth": True,
                                "allowed_origins": [],
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                reload_resp2 = await client.post("/api/config/reload", headers=new_headers)
                assert reload_resp2.status == 200

                close_msg = await partner_ws.receive(timeout=2.0)
                assert close_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                if close_msg.type == aiohttp.WSMsgType.CLOSE:
                    assert close_msg.data == 4401

            assert (
                await client.get(
                    "/api/sessions",
                    headers={**new_headers, "Origin": "https://partner.example"},
                )
            ).status == 403

            # 3. Reloading an unresolved placeholder fails cleanly without breaking live auth
            cfg_path.write_text(
                yaml.safe_dump({"gateway": {"auth_token": "${UNSET_VAR}", "require_auth": True}}),
                encoding="utf-8",
            )
            bad_reload = await client.post("/api/config/reload", headers=new_headers)
            assert bad_reload.status == 400
            assert (await client.get("/api/sessions", headers=new_headers)).status == 200

    asyncio.run(run())


def test_websocket_handshake_race_during_policy_reload_is_rejected(tmp_path, monkeypatch):
    """AUTH-09: WS authenticated before token rotation whose prepare() completes after reload must close 4401."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg_path = tmp_path / "race_auth.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"gateway": {"auth_token": "epoch-0-token", "require_auth": True}}),
        encoding="utf-8",
    )

    async def run():
        event_bus = EventBus()
        approval_manager = ApprovalManager(storage_dir=tmp_path / "approvals")
        fake_agent = SimpleNamespace(event_bus=event_bus, approval_manager=approval_manager)
        server = GatewayServer(load_config(cfg_path), agent=fake_agent, config_path=cfg_path)

        entered_prepare = asyncio.Event()
        allow_prepare_finish = asyncio.Event()
        orig_prepare = aiohttp.web.WebSocketResponse.prepare

        async def _paused_prepare(self_ws, req):
            entered_prepare.set()
            await allow_prepare_finish.wait()
            return await orig_prepare(self_ws, req)

        monkeypatch.setattr(aiohttp.web.WebSocketResponse, "prepare", _paused_prepare)

        async with TestClient(TestServer(server.app)) as client:
            old_headers = {"Authorization": "Bearer epoch-0-token"}

            ws_task = asyncio.create_task(client.ws_connect("/ws", headers=old_headers))
            await asyncio.wait_for(entered_prepare.wait(), timeout=2.0)

            # Rotate token while the WS handshake is mid-prepare
            cfg_path.write_text(
                yaml.safe_dump({"gateway": {"auth_token": "epoch-1-token", "require_auth": True}}),
                encoding="utf-8",
            )
            reload_resp = await client.post("/api/config/reload", headers=old_headers)
            assert reload_resp.status == 200

            allow_prepare_finish.set()
            ws = await ws_task
            try:
                close_msg = await ws.receive(timeout=2.0)
                assert close_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
                if close_msg.type == aiohttp.WSMsgType.CLOSE:
                    assert close_msg.data == 4401
                assert server.connections == {}

                # Emit an approval broadcast; the rejected WS must not be registered or receive it
                req = approval_manager.request_approval("exec_bash", "Sensitive", "high")
                await event_bus.emit(
                    AgentEvent(
                        type=EventType.APPROVAL_REQUESTED,
                        data={
                            "request_id": req.id,
                            "tool": "bash",
                            "params": {"command": "secret"},
                            "description": req.description,
                            "risk_level": "high",
                        },
                    )
                )
                assert ws.closed
            finally:
                await ws.close()

    asyncio.run(run())


def test_cli_config_export_preserves_env_refs_and_serve_aborts_on_missing_or_bad_config(tmp_path, monkeypatch):
    """CONFIG-06 & CONFIG-07: CLI export preserves ${ENV_VAR} (including includes); serve aborts on missing/bad --config."""
    monkeypatch.setenv("OMNIAGENT_GATEWAY_TOKEN", "super-secret-env-token-xyz")
    monkeypatch.setenv("OMNIAGENT_API_KEY", "sk-env-api-key-999")
    monkeypatch.setenv("TEST_DISCORD_EXPORT_TOKEN", "discord-export-secret-888")

    runner = CliRunner()

    # 1. Default export (no source file) never dumps env tokens
    out_default = tmp_path / "exported_default.yaml"
    res = runner.invoke(cli_main, ["config", "--output", str(out_default)])
    assert res.exit_code == 0, res.output
    exported_default = out_default.read_text(encoding="utf-8")
    assert "super-secret-env-token-xyz" not in exported_default
    assert "sk-env-api-key-999" not in exported_default

    # 2. Explicit --config with ${ENV_VAR} and includes preserves placeholders verbatim
    inc_cfg = tmp_path / "inc.yaml"
    inc_cfg.write_text(
        yaml.safe_dump({"channels": {"discord": {"enabled": True, "bot_token": "${TEST_DISCORD_EXPORT_TOKEN}"}}}),
        encoding="utf-8",
    )
    src_cfg = tmp_path / "src.yaml"
    src_cfg.write_text(
        yaml.safe_dump(
            {
                "includes": ["inc.yaml"],
                "gateway": {"auth_token": "${OMNIAGENT_GATEWAY_TOKEN}"},
            }
        ),
        encoding="utf-8",
    )
    out_from_src = tmp_path / "exported_from_src.yaml"
    res2 = runner.invoke(cli_main, ["--config", str(src_cfg), "config", "--output", str(out_from_src)])
    assert res2.exit_code == 0, res2.output
    exported_src = out_from_src.read_text(encoding="utf-8")
    assert "${OMNIAGENT_GATEWAY_TOKEN}" in exported_src
    assert "${TEST_DISCORD_EXPORT_TOKEN}" in exported_src
    assert "super-secret-env-token-xyz" not in exported_src
    assert "discord-export-secret-888" not in exported_src

    # 3. Explicitly passed malformed --config aborts `serve`
    broken_cfg = tmp_path / "broken.yaml"
    broken_cfg.write_text("not: [valid: yaml", encoding="utf-8")
    res_serve_bad = runner.invoke(cli_main, ["--config", str(broken_cfg), "serve"])
    assert res_serve_bad.exit_code != 0
    assert "Aborting gateway startup" in res_serve_bad.output

    # 4. Explicitly passed nonexistent --config aborts `serve` before starting GatewayServer
    missing_cfg = tmp_path / "does_not_exist.yaml"
    res_serve_missing = runner.invoke(cli_main, ["--config", str(missing_cfg), "serve"])
    assert res_serve_missing.exit_code != 0
    assert "Aborting gateway startup" in res_serve_missing.output
