"""Tests for Config API recursive secret masking, structural routing protection, and atomic persistence."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from omniagent.config.loader import load_config
from omniagent.config.models import ChannelsConfig, GatewayConfig, OmniAgentConfig, ProviderConfig
from omniagent.gateway.api import (
    APIContext,
    _contains_sensitive,
    _is_sensitive_key,
    get_config,
    reload_config_handler,
    update_config,
)
from omniagent.gateway.server import GatewayServer


class _FakeRequest:
    def __init__(self, ctx: APIContext, payload=None):
        self.app = {"api_ctx": ctx}
        self._payload = payload

    async def json(self):
        return self._payload


def _build_config_with_secrets() -> OmniAgentConfig:
    return OmniAgentConfig(
        api_key="sk-top-level-secret-value",
        providers={
            "openai": ProviderConfig(
                api_key="sk-provider-secret-value",
                api_url="https://api.openai.com/v1",
                model_id="gpt-4o",
            ),
            "my.openai": ProviderConfig(
                api_key="sk-dotted-provider-secret",
                api_url="https://dotted.example/v1",
                model_id="gpt-4o-mini",
            ),
        },
        channels=ChannelsConfig(
            discord={"enabled": True, "bot_token": "discord-bot-token-123456"},
            telegram={"enabled": True, "bot_token": "telegram-bot-token-987654"},
            feishu={
                "enabled": True,
                "app_id": "cli_a123456789",
                "app_secret": "feishu-app-secret-abcdef",
                "encrypt_key": "feishu-encrypt-key-abcdef",
                "verification_token": "feishu-verify-token-abcdef",
            },
            webhook={
                "enabled": True,
                "inbound_path": "/webhook/in",
                "inbound_secret": "whsec-inbound-secret-xyz",
                "outbound_url": "https://user:pass123@hooks.example.test/notify",
            },
            custom={
                "nested": {
                    "signing_secret": "nested-signing-secret-001",
                    "api-key": "hyphen-api-key-002",
                    "password": "db-password-003",
                    "authorization": "Bearer raw-auth-header",
                }
            },
        ),
    )


def test_get_config_masks_all_secrets_with_constant_mask_and_redacts_url_userinfo():
    cfg = _build_config_with_secrets()
    ctx = APIContext(config=cfg)

    resp = asyncio.run(get_config(_FakeRequest(ctx)))
    assert resp.status == 200
    data = json.loads(resp.text)

    assert data["api_key"] == "****"
    assert data["providers"]["openai"]["api_key"] == "****"
    assert data["providers"]["my.openai"]["api_key"] == "****"
    assert data["channels"]["discord"]["bot_token"] == "****"
    assert data["channels"]["telegram"]["bot_token"] == "****"
    assert data["channels"]["feishu"]["app_secret"] == "****"
    assert data["channels"]["feishu"]["encrypt_key"] == "****"
    assert data["channels"]["feishu"]["verification_token"] == "****"
    assert data["channels"]["webhook"]["inbound_secret"] == "****"
    assert data["channels"]["webhook"]["outbound_url"] == "https://****@hooks.example.test/notify"
    assert data["channels"]["custom"]["nested"]["signing_secret"] == "****"
    assert data["channels"]["custom"]["nested"]["api-key"] == "****"
    assert data["channels"]["custom"]["nested"]["password"] == "****"
    assert data["channels"]["custom"]["nested"]["authorization"] == "****"

    assert data["channels"]["feishu"]["app_id"] == "cli_a123456789"
    assert data["channels"]["webhook"]["inbound_path"] == "/webhook/in"
    assert data["agent"]["max_tokens"] == cfg.agent.max_tokens


@pytest.mark.parametrize(
    "payload,expected_fragment",
    [
        ({"channels": {"discord": {"bot_token": "evil"}}}, "channels.discord.bot_token"),
        ({"channels": {"telegram": {"bot_token": "evil"}}}, "channels.telegram.bot_token"),
        ({"channels": {"feishu": {"app_secret": "evil"}}}, "channels.feishu.app_secret"),
        ({"channels": {"feishu": {"encrypt_key": "evil"}}}, "channels.feishu.encrypt_key"),
        (
            {"channels": {"feishu": {"verification_token": "evil"}}},
            "channels.feishu.verification_token",
        ),
        ({"channels": {"webhook": {"inbound_secret": "evil"}}}, "channels.webhook.inbound_secret"),
        ({"channels": {"discord": {"bot_token": ""}}}, "channels.discord.bot_token"),
        ({"gateway": {"auth_token": "override"}}, "gateway.auth_token"),
        ({"providers": {"openai": {"api_key": "override"}}}, "providers.openai.api_key"),
        ({"custom": [{"client_secret": "override"}]}, "custom.[0].client_secret"),
        # Protected structural routing, loader, and gateway policy paths (including dotted dynamic names)
        ({"includes": ["/etc/other.yaml"]}, "includes"),
        ({"work_dir": "/tmp"}, "work_dir"),
        ({"agent": {"api_url": "https://attacker.example/v1"}}, "agent.api_url"),
        ({"providers": {"openai": {"api_url": "https://attacker.example/v1"}}}, "api_url"),
        ({"providers": {"my.openai": {"api_url": "https://attacker.example/v1"}}}, "api_url"),
        ({"agents": {"sub.agent": {"api_url": "https://attacker.example/v1"}}}, "api_url"),
        ({"channels": {"webhook": {"outbound_url": "https://attacker.example/hook"}}}, "outbound_url"),
        ({"channels": {"corp.webhook": {"outbound_url": "https://attacker.example/hook"}}}, "outbound_url"),
        ({"gateway": {"require_auth": False}}, "gateway.require_auth"),
        ({"gateway": {"allowed_origins": ["https://evil.example"]}}, "gateway.allowed_origins"),
        ({"gateway": {"trusted_hosts": ["evil.example"]}}, "gateway.trusted_hosts"),
        ({"gateway": {"host": "0.0.0.0"}}, "gateway.host"),
        ({"gateway": {"port": 9999}}, "gateway.port"),
        # Env-var substitution injection
        ({"agent": {"model_id": "${OPENAI_API_KEY}"}}, "agent.model_id"),
        ({"agent": {"model_id": "${OPENAI_API_KEY:-fallback}"}}, "agent.model_id"),
    ],
)
def test_patch_config_rejects_sensitive_protected_and_env_ref_updates(tmp_path, payload, expected_fragment):
    cfg = _build_config_with_secrets()
    cfg_path = tmp_path / "config.yaml"
    ctx = APIContext(config=cfg, config_path=cfg_path)

    resp = asyncio.run(update_config(_FakeRequest(ctx, payload)))
    assert resp.status == 400
    body = json.loads(resp.text)
    assert expected_fragment in body["error"]
    assert not cfg_path.exists()


def test_patch_config_blocks_provider_switch_that_reroutes_fallback_credentials(tmp_path):
    cfg = _build_config_with_secrets()
    cfg_path = tmp_path / "config.yaml"
    ctx = APIContext(config=cfg, config_path=cfg_path)

    # Switching to a provider without its own explicit api_key would reroute top-level api_key
    resp_block = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"model_provider": "openrouter"}})))
    assert resp_block.status == 400

    # Switching to "custom" is also blocked
    resp_custom = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"model_provider": "custom"}})))
    assert resp_custom.status == 400

    # Switching to a provider that already has its own explicit api_key succeeds
    resp_ok = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"model_provider": "openai"}})))
    assert resp_ok.status == 200
    assert ctx.config.agent.model_provider == "openai"

    # Non-string model_provider returns 400 (not 500 TypeError)
    resp_non_str = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"model_provider": ["openai"]}})))
    assert resp_non_str.status == 400


def test_patch_config_rejects_fields_overridden_by_include_files(tmp_path):
    """CONFIG-08: PATCH must return 409 when an included config file overrides the patched key."""
    override_path = tmp_path / "override.yaml"
    override_path.write_text(yaml.safe_dump({"agent": {"max_tokens": 1000}}), encoding="utf-8")

    main_path = tmp_path / "main.yaml"
    original_main = yaml.safe_dump(
        {"includes": ["override.yaml"], "agent": {"max_tokens": 4096}}
    )
    main_path.write_text(original_main, encoding="utf-8")

    loaded = load_config(main_path)
    assert loaded.agent.max_tokens == 1000
    ctx = APIContext(config=loaded, config_path=main_path)

    resp = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"max_tokens": 2000}})))
    assert resp.status == 409
    assert "agent.max_tokens" in json.loads(resp.text)["error"]
    assert main_path.read_text(encoding="utf-8") == original_main


@pytest.mark.parametrize(
    "parent_replacement",
    [
        {"channels": {"discord": None}},
        {"channels": {"discord": []}},
        {"channels": {"feishu": "wiped"}},
        {"channels": {"webhook": 123}},
    ],
)
def test_patch_config_rejects_parent_replacement_that_drops_secrets(tmp_path, parent_replacement):
    cfg = _build_config_with_secrets()
    cfg_path = tmp_path / "config.yaml"
    ctx = APIContext(config=cfg, config_path=cfg_path)

    resp = asyncio.run(update_config(_FakeRequest(ctx, parent_replacement)))
    assert resp.status == 400
    assert not cfg_path.exists()
    assert ctx.config.model_dump()["channels"]["discord"]["bot_token"] == "discord-bot-token-123456"


def test_atomic_config_write_preserves_existing_file_on_mid_write_failure(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    original_content = yaml.safe_dump({"agent": {"max_tokens": 4096}, "api_key": "${TEST_KEY}"})
    cfg_path.write_text(original_content, encoding="utf-8")

    cfg = OmniAgentConfig(api_key="sk-real-secret")
    ctx = APIContext(config=cfg, config_path=cfg_path)

    def _failing_dump(data, fp, **_kwargs):
        fp.write("partial: [")
        fp.flush()
        raise OSError("disk full")

    monkeypatch.setattr("omniagent.gateway.api.yaml.safe_dump", _failing_dump)

    resp = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"max_tokens": 1024}})))
    assert resp.status == 500
    assert json.loads(resp.text) == {"error": "Failed to save configuration"}
    assert cfg_path.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.glob("*.tmp")) == []


def test_gateway_server_custom_config_path_two_file_isolation_save_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("TEST_OMNI_API_KEY", "sk-env-secret-value")
    monkeypatch.setenv("TEST_DISCORD_BOT_TOKEN", "discord-env-bot-token")

    default_path = tmp_path / "default_config.yaml"
    custom_path = tmp_path / "custom_config.yaml"
    monkeypatch.setattr("omniagent.gateway.api.DEFAULT_CONFIG_PATH", default_path)

    default_path.write_text(yaml.safe_dump({"agent": {"max_tokens": 1111}}), encoding="utf-8")
    custom_path.write_text(
        yaml.safe_dump(
            {
                "api_key": "${TEST_OMNI_API_KEY}",
                "agent": {"max_tokens": 4096},
                "gateway": {"require_auth": False},
                "channels": {
                    "discord": {
                        "enabled": True,
                        "bot_token": "${TEST_DISCORD_BOT_TOKEN}",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = load_config(custom_path)

    async def run():
        server = GatewayServer(loaded, config_path=custom_path)
        async with TestClient(TestServer(server.app)) as client:
            resp = await client.patch(
                "/api/config",
                json={"agent": {"max_tokens": 2048}, "channels": {"discord": {"enabled": False}}},
            )
            assert resp.status == 200
            body = await resp.json()
            assert body["config"]["agent"]["max_tokens"] == 2048
            assert body["config"]["channels"]["discord"]["bot_token"] == "****"

            # Default config file MUST NOT be touched
            assert yaml.safe_load(default_path.read_text(encoding="utf-8")) == {"agent": {"max_tokens": 1111}}

            # Custom config file preserves ${ENV_VAR} references and never materializes plaintext secrets
            custom_text = custom_path.read_text(encoding="utf-8")
            assert "${TEST_OMNI_API_KEY}" in custom_text
            assert "${TEST_DISCORD_BOT_TOKEN}" in custom_text
            assert "sk-env-secret-value" not in custom_text
            assert "discord-env-bot-token" not in custom_text

            # Reloading loads from custom_path (not default_path)
            reload_resp = await client.post("/api/config/reload")
            assert reload_resp.status == 200
            assert server.ctx.config.agent.max_tokens == 2048
            assert server.ctx.config.api_key == "sk-env-secret-value"

    asyncio.run(run())


def test_error_responses_are_sanitized(tmp_path):
    cfg = _build_config_with_secrets()
    ctx = APIContext(config=cfg, config_path=tmp_path / "unsupported.txt")

    resp_invalid = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"temperature": 999}})))
    assert resp_invalid.status == 400
    assert json.loads(resp_invalid.text) == {"error": "Invalid configuration"}

    resp_save = asyncio.run(update_config(_FakeRequest(ctx, {"agent": {"max_tokens": 1024}})))
    assert resp_save.status == 500
    assert json.loads(resp_save.text) == {"error": "Failed to save configuration"}

    (tmp_path / "unsupported.txt").write_text("bad", encoding="utf-8")
    resp_reload = asyncio.run(reload_config_handler(_FakeRequest(ctx)))
    assert resp_reload.status == 500
    assert json.loads(resp_reload.text) == {"error": "Failed to reload configuration"}


def test_default_non_secret_config_fields_are_not_flagged():
    default_dump = OmniAgentConfig(api_key=None, openai_api_key=None, anthropic_api_key=None).model_dump(
        mode="json"
    )
    known_secret_schema_paths = {
        "api_key",
        "openai_api_key",
        "anthropic_api_key",
        "gateway.auth_token",
    }
    flagged = [p for p in _contains_sensitive(default_dump) if p not in known_secret_schema_paths]
    assert flagged == []

    for key in (
        "max_tokens",
        "chunking_tokens",
        "compile_max_tokens",
        "prm_max_tokens",
        "system_prompt_token_ratio",
    ):
        assert _is_sensitive_key(key) is False
