"""Tests for SessionManager session_id validation, atomic persistence, and path traversal protection."""

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from omniagent.agents.reflexion import ReflexionAgent
from omniagent.config.models import AgentConfig, GatewayConfig, OmniAgentConfig
from omniagent.gateway.server import GatewayServer
from omniagent.gateway.session import (
    InvalidSessionIdError,
    SessionManager,
    SessionState,
    validate_session_id,
)


@pytest.mark.parametrize(
    "valid_id",
    [
        "a",
        "current",
        "cli_1234",
        "550e8400-e29b-41d4-a716-446655440000",
        "a" * 128,
    ],
)
def test_validate_session_id_accepts_safe_ids(valid_id: str):
    assert validate_session_id(valid_id) == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        ".",
        "..",
        "../outside",
        "..\\outside",
        "/tmp/escape",
        "nested/session",
        "nested\\session",
        "valid\n",
        "valid\x00id",
        "session with spaces",
        "id'quote",
        "id<script>",
        "a\u2215b",
        "a\uff0fb",
        "a" * 129,
    ],
)
def test_validate_session_id_rejects_unsafe_ids(invalid_id: str):
    with pytest.raises(InvalidSessionIdError, match="Invalid session_id"):
        validate_session_id(invalid_id)


def test_session_manager_blocks_traversal_on_create_and_delete(tmp_path):
    sessions_dir = tmp_path / "sessions"
    outside_file = tmp_path / "outside.json"
    outside_file.write_text('{"keep": true}', encoding="utf-8")

    sm = SessionManager(storage_dir=sessions_dir)

    for bad_id in ("../outside", str(tmp_path / "outside"), "..\\outside", "sub/file"):
        with pytest.raises(InvalidSessionIdError, match="Invalid session_id"):
            sm.create_session("user", "web", session_id=bad_id)
        with pytest.raises(InvalidSessionIdError, match="Invalid session_id"):
            sm.get_or_create_session("user", "web", session_id=bad_id)
        with pytest.raises(InvalidSessionIdError, match="Invalid session_id"):
            sm._delete_session(bad_id)

    assert outside_file.exists()
    assert json.loads(outside_file.read_text(encoding="utf-8")) == {"keep": True}


def test_session_manager_rejects_symlinks_non_regular_files_and_id_mismatch(tmp_path):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True)
    outside_file = tmp_path / "victim.json"
    outside_file.write_text('{"important": true}', encoding="utf-8")

    # 1. File with embedded ID outside grammar
    (sessions_dir / "tampered.json").write_text(
        json.dumps(
            {
                "id": "../victim",
                "user_id": "u",
                "channel_id": "web",
                "state": "closed",
                "history": [],
                "context": {},
                "created_at": "2020-01-01T00:00:00",
                "last_active_at": "2020-01-01T00:00:00",
            }
        ),
        encoding="utf-8",
    )

    # 2. File whose stem disagrees with embedded valid session ID
    (sessions_dir / "wrong_name.json").write_text(
        json.dumps(
            {
                "id": "real_id",
                "user_id": "u",
                "channel_id": "web",
                "state": "active",
                "history": [],
                "context": {},
                "created_at": "2026-01-01T00:00:00",
                "last_active_at": "2026-01-01T00:00:00",
            }
        ),
        encoding="utf-8",
    )

    # 3. Same-directory symlink alias, outside symlink, and non-regular directory entry
    real_session = sessions_dir / "legit.json"
    real_session.write_text(
        json.dumps(
            {
                "id": "legit",
                "user_id": "u",
                "channel_id": "web",
                "state": "active",
                "history": [],
                "context": {},
                "created_at": "2026-01-01T00:00:00",
                "last_active_at": "2026-01-01T00:00:00",
            }
        ),
        encoding="utf-8",
    )
    (sessions_dir / "alias_same_dir.json").symlink_to(real_session)
    (sessions_dir / "alias_outside.json").symlink_to(outside_file)
    (sessions_dir / "not_a_file.json").mkdir()

    sm = SessionManager(storage_dir=sessions_dir)
    assert list(sm.sessions.keys()) == ["legit"]

    # Refuses writing/deleting through symlinks or directories
    for bad_target in ("alias_same_dir", "alias_outside", "not_a_file"):
        with pytest.raises(OSError):
            sm.create_session("u", "web", session_id=bad_target)
        assert bad_target not in sm.sessions
        with pytest.raises(OSError):
            sm._delete_session(bad_target)

    assert outside_file.exists()


def test_atomic_save_preserves_disk_file_and_rolls_back_state_on_mid_write_failure(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sm = SessionManager(storage_dir=sessions_dir)
    s = sm.create_session("u", "web", session_id="atomic_1")
    s.add_message("user", "hello")
    sm._save_session(s)

    session_file = sessions_dir / "atomic_1.json"
    original_disk_content = session_file.read_text(encoding="utf-8")
    original_last_active = s.last_active_at

    # Simulate a failure mid-serialization after temp file is opened
    def _failing_dump(obj, fp, **kwargs):
        fp.write('{"partial": ')
        fp.flush()
        raise OSError("simulated mid-write I/O failure")

    monkeypatch.setattr("omniagent.gateway.session.json.dump", _failing_dump)

    with pytest.raises(OSError, match="simulated mid-write"):
        sm.pause_session("atomic_1")

    # In-memory state and timestamp rolled back
    assert s.state == SessionState.ACTIVE
    assert s.last_active_at == original_last_active

    # Existing on-disk session file must NOT be truncated or corrupted, and no .tmp files left behind
    assert session_file.read_text(encoding="utf-8") == original_disk_content
    assert list(sessions_dir.glob("*.tmp")) == []

    # Reloading from disk recovers the intact original session
    reloaded = SessionManager(storage_dir=sessions_dir)
    assert "atomic_1" in reloaded.sessions
    assert reloaded.sessions["atomic_1"].state == SessionState.ACTIVE
    assert reloaded.sessions["atomic_1"].history[0].content == "hello"


def test_gateway_endpoints_reject_traversal_and_malformed_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        server = GatewayServer(OmniAgentConfig(gateway=GatewayConfig(require_auth=False)))

        outside = tmp_path / "target.json"
        outside.write_text('{"intact": true}', encoding="utf-8")

        async with TestClient(TestServer(server.app)) as client:
            # HTTP /message rejects traversal session_id and non-dict JSON body with 400
            resp = await client.post("/message", json={"session_id": "../target", "content": "hi"})
            assert resp.status == 400
            assert "Invalid session_id" in (await resp.json())["error"]

            resp = await client.post("/message", json=["not", "a", "dict"])
            assert resp.status == 400

            # POST /api/sessions rejects non-dict JSON body with 400
            resp = await client.post("/api/sessions", json=["bad"])
            assert resp.status == 400

            # API session endpoints reject invalid, percent-encoded, and Unicode separator IDs
            for bad_path in (
                "/api/sessions/bad..id",
                "/api/sessions/%2e%2e%2ftarget",
                "/api/sessions/bad%E2%88%95id",
            ):
                resp = await client.get(bad_path)
                assert resp.status in (400, 404)

            resp = await client.patch("/api/sessions/bad..id", json={"action": "close"})
            assert resp.status == 400
            resp = await client.delete("/api/sessions/bad..id")
            assert resp.status == 400

            # WebSocket rejects traversal session_id and non-object JSON cleanly
            async with client.ws_connect("/ws") as ws:
                await ws.send_json({"session_id": "../target", "content": "hi"})
                msg = await ws.receive_json()
                assert "Invalid session_id" in msg["error"]

                await ws.send_json(["not", "an", "object"])
                msg2 = await ws.receive_json()
                assert "JSON object" in msg2["error"]

        assert json.loads(outside.read_text(encoding="utf-8")) == {"intact": True}

    asyncio.run(run())


def test_router_sanitizes_internal_errors_and_rejects_non_string_message_content(tmp_path, monkeypatch):
    """SESSION-05 & SESSION-06: internal agent exceptions are sanitized and non-string content is rejected."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        server = GatewayServer(OmniAgentConfig(gateway=GatewayConfig(require_auth=False)))

        async def exploding_handler(_incoming):
            raise RuntimeError("secret-internal-dsn-password")

        server.router.set_agent_handler(exploding_handler)

        async with TestClient(TestServer(server.app)) as client:
            # Non-string content rejected with 400 and never breaks GET /api/sessions
            r_null = await client.post("/message", json={"content": None})
            assert r_null.status == 400
            r_int = await client.post("/message", json={"content": 12345})
            assert r_int.status == 400
            assert (await client.get("/api/sessions")).status == 200

            # Internal agent exception is sanitized in HTTP and WS responses
            r_err = await client.post("/message", json={"content": "trigger"})
            assert r_err.status == 200
            body = await r_err.json()
            assert "secret-internal-dsn-password" not in body["content"]
            assert "internal error" in body["content"].lower()

            async with client.ws_connect("/ws") as ws:
                await ws.send_json({"content": None})
                ws_bad = await ws.receive_json()
                assert "content must be a string" in ws_bad["error"]

                await ws.send_json({"content": "trigger"})
                ws_err = await ws.receive_json()
                assert "secret-internal-dsn-password" not in ws_err["content"]
                assert "internal error" in ws_err["content"].lower()

            assert (await client.get("/api/sessions")).status == 200

    asyncio.run(run())


def test_real_reflexion_agent_failure_response_is_sanitized_by_router(tmp_path, monkeypatch):
    """SESSION-05: failed AgentResult from real ReflexionAgent does not leak raw LLM exception text."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        cfg = OmniAgentConfig(
            work_dir=tmp_path,
            api_key="sk-test-dummy",
            agent=AgentConfig(reflexion_enabled=False, max_iterations=1),
            gateway=GatewayConfig(require_auth=False),
            enable_self_improving=False,
        )
        cfg.memory.enabled = False
        cfg.sentinel.enabled = False
        cfg.guardian.enabled = False

        agent = ReflexionAgent(cfg, enable_security=False)

        async def _exploding_llm(*_args, **_kwargs):
            raise RuntimeError("secret-upstream-backend-token-leak")

        agent.llm.chat = _exploding_llm

        server = GatewayServer(cfg, agent=agent)
        server.router.set_agent_handler(agent.handle_message)

        async with TestClient(TestServer(server.app)) as client:
            http_resp = await client.post("/message", json={"content": "hello"})
            assert http_resp.status == 200
            http_body = await http_resp.json()
            assert "secret-upstream-backend-token-leak" not in http_body["content"]
            assert "internal error" in http_body["content"].lower()

            async with client.ws_connect("/ws") as ws:
                await ws.send_json({"content": "hello ws"})
                ws_body = await ws.receive_json()
                assert "secret-upstream-backend-token-leak" not in ws_body["content"]
                assert "internal error" in ws_body["content"].lower()

            # /api/health must also sanitize agent.error instead of exposing raw exception text
            health_resp = await client.get("/api/health")
            assert health_resp.status == 200
            health_body = await health_resp.json()
            assert health_body["agent"]["error"] == "Agent execution error"
            assert "secret-upstream-backend-token-leak" not in json.dumps(health_body)

    asyncio.run(run())
