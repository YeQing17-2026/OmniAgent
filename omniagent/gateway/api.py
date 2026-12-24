"""REST API handlers for OmniAgent gateway."""

import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Tuple

import yaml
from aiohttp import web

from omniagent.config.loader import DEFAULT_CONFIG_PATH, _load_raw_config, deep_merge, load_config
from omniagent.gateway.session import InvalidSessionIdError, validate_session_id
from omniagent.infra import get_logger
from omniagent.config.models import OmniAgentConfig

if TYPE_CHECKING:
    from omniagent.agents.reflexion import ReflexionAgent
    from omniagent.gateway.session import SessionManager
    from omniagent.channels.manager import ChannelManager

logger = get_logger(__name__)

# ── Sensitive field masking & write protection ─────────────────

_SENSITIVE_FIELDS = {
    "api_key",
    "openai_api_key",
    "anthropic_api_key",
    "token",
    "secret",
    "password",
    "passwd",
    "private_key",
    "encrypt_key",
    "access_key",
    "secret_key",
    "credential",
    "credentials",
    "authorization",
    "x_api_key",
    "cookie",
    "set_cookie",
    "auth_header",
    "bearer",
}

_SENSITIVE_SUFFIXES = (
    "_api_key",
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_private_key",
    "_encrypt_key",
    "_access_key",
    "_secret_key",
    "_credential",
    "_credentials",
)

_PROTECTED_EXACT_PART_TUPLES = frozenset(
    {
        ("includes",),
        ("work_dir",),
        ("agent", "api_url"),
        ("gateway", "auth_token"),
        ("gateway", "require_auth"),
        ("gateway", "allowed_origins"),
        ("gateway", "trusted_hosts"),
        ("rl", "sglang_router_ip"),
        ("rl", "sglang_router_port"),
    }
)

_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")
_ENV_SUBSTITUTION_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}")


def _is_sensitive_key(name: str) -> bool:
    """Return True if a config key represents a credential or secret."""
    if not isinstance(name, str):
        return False
    normalized = name.strip().lower().replace("-", "_")
    if not normalized:
        return False
    return normalized in _SENSITIVE_FIELDS or normalized.endswith(_SENSITIVE_SUFFIXES)


def _is_protected_config_parts(parts: Tuple[str, ...]) -> bool:
    """Return True if structured path *parts* controls loading, auth policy, or credential routing."""
    if parts in _PROTECTED_EXACT_PART_TUPLES:
        return True
    if len(parts) == 3 and parts[0] in ("providers", "agents") and parts[2] == "api_url":
        return True
    if len(parts) == 3 and parts[0] == "channels" and parts[2] == "outbound_url":
        return True
    return False


def _format_parts(parts: Tuple[str, ...]) -> str:
    return ".".join(parts)


def _mask_secret_value(_val: object) -> str:
    """Return a constant mask so no secret prefix or length is disclosed."""
    return "****"


def _mask_url_userinfo(value: str) -> str:
    """Redact userinfo (user:pass@) embedded in URL strings."""
    return _URL_USERINFO_RE.sub(r"\1****@", value)


def _mask_sensitive_fields(data: object) -> None:
    """Recursively mask sensitive fields and URL credentials in-place."""
    if isinstance(data, dict):
        for key, val in list(data.items()):
            if _is_sensitive_key(key):
                if val is not None and val != "":
                    data[key] = _mask_secret_value(val)
            elif isinstance(val, str):
                data[key] = _mask_url_userinfo(val)
            else:
                _mask_sensitive_fields(val)
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, str):
                data[idx] = _mask_url_userinfo(item)
            else:
                _mask_sensitive_fields(item)


def _contains_sensitive(updates: object, parts: Tuple[str, ...] = ()) -> List[str]:
    """Recursively return paths of sensitive fields or credential-bearing URLs in updates."""
    found: List[str] = []
    if isinstance(updates, dict):
        for key, val in updates.items():
            cur = parts + (str(key),)
            if _is_sensitive_key(key):
                found.append(_format_parts(cur))
            elif isinstance(val, str) and _URL_USERINFO_RE.search(val):
                found.append(_format_parts(cur))
            else:
                found.extend(_contains_sensitive(val, parts=cur))
    elif isinstance(updates, list):
        for idx, item in enumerate(updates):
            cur = parts + (f"[{idx}]",)
            if isinstance(item, str) and _URL_USERINFO_RE.search(item):
                found.append(_format_parts(cur))
            else:
                found.extend(_contains_sensitive(item, parts=cur))
    return found


def _contains_protected_paths(updates: object, parts: Tuple[str, ...] = ()) -> List[str]:
    """Recursively check structured path tuples for API-protected configuration fields."""
    found: List[str] = []
    if isinstance(updates, dict):
        for key, val in updates.items():
            cur = parts + (str(key),)
            if _is_protected_config_parts(cur):
                found.append(_format_parts(cur))
            else:
                found.extend(_contains_protected_paths(val, parts=cur))
    elif isinstance(updates, list):
        for idx, item in enumerate(updates):
            cur = parts + (f"[{idx}]",)
            found.extend(_contains_protected_paths(item, parts=cur))
    return found


def _contains_env_substitution(updates: object, parts: Tuple[str, ...] = ()) -> List[str]:
    """Return paths containing ${VAR} environment substitution expressions."""
    found: List[str] = []
    if isinstance(updates, dict):
        for key, val in updates.items():
            found.extend(_contains_env_substitution(val, parts=parts + (str(key),)))
    elif isinstance(updates, list):
        for idx, item in enumerate(updates):
            found.extend(_contains_env_substitution(item, parts=parts + (f"[{idx}]",)))
    elif isinstance(updates, str) and _ENV_SUBSTITUTION_RE.search(updates):
        found.append(_format_parts(parts) or "<root>")
    return found


def _collect_sensitive_values(data: object, parts: Tuple[str, ...] = ()) -> Dict[Tuple[str, ...], Any]:
    """Collect a map of structural path tuple -> raw value for all secrets and credential URLs."""
    collected: Dict[Tuple[str, ...], Any] = {}
    if isinstance(data, dict):
        for key, val in data.items():
            cur = parts + (str(key),)
            if _is_sensitive_key(key):
                if val is not None and val != "":
                    collected[cur] = val
            elif isinstance(val, str):
                if _URL_USERINFO_RE.search(val):
                    collected[cur] = val
            else:
                collected.update(_collect_sensitive_values(val, parts=cur))
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            cur = parts + (f"[{idx}]",)
            if isinstance(item, str):
                if _URL_USERINFO_RE.search(item):
                    collected[cur] = item
            else:
                collected.update(_collect_sensitive_values(item, parts=cur))
    return collected


class _IncludeOverrideConflictError(ValueError):
    """Raised when PATCH /api/config targets a field overridden by an included config file."""


def _find_overridden_leaf_paths(updates: dict, overrides: dict, parts: Tuple[str, ...] = ()) -> List[str]:
    """Return dotted paths in *updates* whose values would be overwritten by *overrides*."""
    conflicts: List[str] = []
    for key, val in updates.items():
        if key not in overrides:
            continue
        cur = parts + (str(key),)
        override_val = overrides[key]
        if isinstance(val, dict) and isinstance(override_val, dict):
            conflicts.extend(_find_overridden_leaf_paths(val, override_val, parts=cur))
        elif override_val != val:
            conflicts.append(_format_parts(cur))
    return conflicts


def _persist_config_patch(config_path: Path, updates: dict) -> None:
    """Atomically persist validated config updates without materializing env-derived secrets."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = config_path.suffix.lower()
    if suffix not in (".yaml", ".yml", ".json"):
        raise ValueError(f"Unsupported config format: {config_path.suffix}")

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw_disk = yaml.safe_load(f) if suffix in (".yaml", ".yml") else json.load(f)
        if raw_disk is None:
            raw_disk = {}
        if not isinstance(raw_disk, dict):
            raise ValueError("Existing config file does not contain a mapping")

        # Reject patches to fields overridden by higher-priority `includes` files
        includes = raw_disk.get("includes")
        if isinstance(includes, list) and includes:
            merged_includes: Dict[str, Any] = {}
            for include_path_str in includes:
                if not isinstance(include_path_str, str) or not include_path_str:
                    continue
                include_path = Path(include_path_str)
                if not include_path.is_absolute():
                    include_path = (config_path.parent / include_path_str).resolve()
                if include_path.exists():
                    merged_includes = deep_merge(merged_includes, _load_raw_config(include_path))
            overridden = _find_overridden_leaf_paths(updates, merged_includes)
            if overridden:
                raise _IncludeOverrideConflictError(
                    f"Cannot update fields overridden by included config files: {', '.join(overridden)}"
                )

        to_write = deep_merge(raw_disk, updates)
    else:
        to_write = dict(updates)

    tmp_path = config_path.parent / f".{config_path.name}.{secrets.token_hex(8)}.tmp"
    create_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(tmp_path), create_flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if suffix in (".yaml", ".yml"):
                yaml.safe_dump(to_write, f, default_flow_style=False)
            else:
                json.dump(to_write, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(config_path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ── API Context ────────────────────────────────────────────────


@dataclass
class APIContext:
    """Shared context for all API handlers."""

    agent: Optional["ReflexionAgent"] = None
    session_manager: Optional["SessionManager"] = None
    config: Optional["OmniAgentConfig"] = None
    channel_manager: Optional["ChannelManager"] = None
    config_path: Optional[Path] = None
    on_approval_resolved: Optional[Callable[[str, str], Awaitable[None]]] = None
    on_config_reloaded: Optional[Callable[[OmniAgentConfig], Awaitable[None]]] = None
    start_time: float = field(default_factory=time.time)


# ── Config Handlers ───────────────────────────────────────────


async def get_config(request: web.Request) -> web.Response:
    """GET /api/config -- return current config with masked sensitive fields."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.config is None:
        return web.json_response({"error": "Config not loaded"}, status=503)

    data = ctx.config.model_dump(mode="json")
    _mask_sensitive_fields(data)
    return web.json_response(data)


async def update_config(request: web.Request) -> web.Response:
    """PATCH /api/config -- partial update of config fields."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.config is None:
        return web.json_response({"error": "Config not loaded"}, status=503)

    try:
        updates = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    if not isinstance(updates, dict):
        return web.json_response({"error": "Body must be a JSON object"}, status=400)

    # Reject sensitive fields, protected structural paths, and env-var substitution syntax
    sensitive = _contains_sensitive(updates)
    if sensitive:
        return web.json_response(
            {"error": f"Cannot update sensitive fields via API: {', '.join(sensitive)}"},
            status=400,
        )

    protected = _contains_protected_paths(updates)
    if protected:
        return web.json_response(
            {"error": f"Cannot update protected config fields via API: {', '.join(protected)}"},
            status=400,
        )

    env_refs = _contains_env_substitution(updates)
    if env_refs:
        return web.json_response(
            {"error": f"Environment variable references are not allowed via API: {', '.join(env_refs)}"},
            status=400,
        )

    current = ctx.config.model_dump(mode="json")

    # Guard against changing gateway bind host/port via API
    gw_updates = updates.get("gateway")
    if isinstance(gw_updates, dict):
        cur_gw = current.get("gateway", {})
        for bind_field in ("host", "port"):
            if bind_field in gw_updates and gw_updates[bind_field] != cur_gw.get(bind_field):
                return web.json_response(
                    {"error": f"Cannot change gateway.{bind_field} via API"},
                    status=400,
                )

    # Guard against switching agent.model_provider when fallback top-level credentials would reroute
    agent_updates = updates.get("agent")
    if isinstance(agent_updates, dict) and "model_provider" in agent_updates:
        new_provider = agent_updates["model_provider"]
        if not isinstance(new_provider, str):
            return web.json_response({"error": "Invalid configuration"}, status=400)
        cur_provider = current.get("agent", {}).get("model_provider")
        if new_provider != cur_provider:
            has_fallback_key = bool(
                current.get("api_key")
                or current.get("openai_api_key")
                or current.get("anthropic_api_key")
            )
            providers_map = current.get("providers") or {}
            target_provider_cfg = providers_map.get(new_provider) if isinstance(providers_map, dict) else None
            has_own_key = isinstance(target_provider_cfg, dict) and bool(target_provider_cfg.get("api_key"))
            if new_provider == "custom" or (has_fallback_key and not has_own_key):
                return web.json_response(
                    {"error": "Cannot switch agent.model_provider via API when fallback credentials would be rerouted"},
                    status=400,
                )

    # Deep merge and verify no protected secret was dropped or altered via parent update
    before_secrets = _collect_sensitive_values(current)
    merged = deep_merge(current, updates)

    try:
        new_config = OmniAgentConfig(**merged)
    except Exception as e:
        logger.warning("config_validation_error", error=str(e))
        return web.json_response({"error": "Invalid configuration"}, status=400)

    after_dump = new_config.model_dump(mode="json")
    after_secrets = _collect_sensitive_values(after_dump)
    if before_secrets != after_secrets:
        return web.json_response(
            {"error": "Cannot remove or modify sensitive fields via parent config update"},
            status=400,
        )

    # Atomically save to disk preserving source references without materializing env secrets
    target_path = ctx.config_path or DEFAULT_CONFIG_PATH
    try:
        _persist_config_patch(target_path, updates)
    except _IncludeOverrideConflictError as e:
        return web.json_response({"error": str(e)}, status=409)
    except Exception as e:
        logger.error("config_save_error", error=str(e))
        return web.json_response({"error": "Failed to save configuration"}, status=500)

    # Update in-memory
    ctx.config = new_config
    if ctx.agent is not None:
        ctx.agent.config = new_config

    result = after_dump
    _mask_sensitive_fields(result)
    return web.json_response({"status": "updated", "config": result})


async def reload_config_handler(request: web.Request) -> web.Response:
    """POST /api/config/reload -- reload config from disk and refresh live gateway policy."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.config is None:
        return web.json_response({"error": "Config not loaded"}, status=503)

    target_path = ctx.config_path or DEFAULT_CONFIG_PATH
    try:
        reloaded = load_config(target_path)
    except Exception as e:
        logger.error("config_reload_error", error=str(e))
        return web.json_response({"error": "Failed to reload configuration"}, status=500)

    if ctx.on_config_reloaded is not None:
        try:
            await ctx.on_config_reloaded(reloaded)
        except ValueError as e:
            logger.warning("config_reload_policy_error", error=str(e))
            return web.json_response({"error": "Invalid gateway security configuration"}, status=400)
        except Exception as e:
            logger.error("config_reload_hook_error", error=str(e))
            return web.json_response({"error": "Failed to reload configuration"}, status=500)

    ctx.config = reloaded
    if ctx.agent is not None:
        ctx.agent.config = reloaded

    return web.json_response({"status": "reloaded"})


# ── Session Handlers ──────────────────────────────────────────


async def list_sessions(request: web.Request) -> web.Response:
    """GET /api/sessions -- list sessions with optional filters."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.session_manager is None:
        return web.json_response({"sessions": []})

    from omniagent.gateway.session import SessionState

    state_str = request.query.get("state")
    user_id = request.query.get("user_id")
    channel_id = request.query.get("channel_id")

    state_enum = None
    if state_str:
        try:
            state_enum = SessionState(state_str)
        except ValueError:
            return web.json_response({"error": f"Invalid state: {state_str}"}, status=400)

    sessions = ctx.session_manager.list_sessions(
        user_id=user_id,
        channel_id=channel_id,
        state=state_enum,
    )

    result = []
    for s in sessions:
        title = "Untitled"
        if s.history:
            first_user = next((m for m in s.history if m.role == "user"), None)
            if first_user and first_user.content is not None:
                title = str(first_user.content)[:50].replace("\n", " ")

        result.append(
            {
                "id": s.id,
                "user_id": s.user_id,
                "channel_id": s.channel_id,
                "state": s.state.value,
                "message_count": len(s.history),
                "created_at": s.created_at.isoformat(),
                "last_active_at": s.last_active_at.isoformat(),
                "title": title,
            }
        )

    return web.json_response({"sessions": result})


async def get_session(request: web.Request) -> web.Response:
    """GET /api/sessions/{session_id} -- get session with full history."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.session_manager is None:
        return web.json_response({"error": "Session manager not available"}, status=503)

    session_id = request.match_info["session_id"]
    try:
        validate_session_id(session_id)
    except InvalidSessionIdError:
        return web.json_response({"error": "Invalid session_id"}, status=400)
    session = ctx.session_manager.get_session(session_id)
    if session is None:
        return web.json_response({"error": "Session not found"}, status=404)

    return web.json_response(session.to_dict())


async def create_session(request: web.Request) -> web.Response:
    """POST /api/sessions -- create a new session."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.session_manager is None:
        return web.json_response({"error": "Session manager not available"}, status=503)

    if request.can_read_body:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Body must be a JSON object"}, status=400)
    else:
        body = {}

    try:
        session = ctx.session_manager.create_session(
            user_id=body.get("user_id", "anonymous"),
            channel_id=body.get("channel_id", "web"),
        )
    except OSError as e:
        logger.error("session_create_storage_error", error=str(e))
        return web.json_response({"error": "Failed to persist session"}, status=500)

    return web.json_response(
        {
            "id": session.id,
            "state": session.state.value,
            "created_at": session.created_at.isoformat(),
        },
        status=201,
    )


async def update_session(request: web.Request) -> web.Response:
    """PATCH /api/sessions/{session_id} -- pause/resume/close a session."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.session_manager is None:
        return web.json_response({"error": "Session manager not available"}, status=503)

    session_id = request.match_info["session_id"]
    try:
        validate_session_id(session_id)
    except InvalidSessionIdError:
        return web.json_response({"error": "Invalid session_id"}, status=400)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    if not isinstance(body, dict):
        return web.json_response({"error": "Body must be a JSON object"}, status=400)

    action = body.get("action")
    sm = ctx.session_manager

    try:
        if action == "pause":
            ok = sm.pause_session(session_id)
        elif action == "resume":
            ok = sm.resume_session(session_id)
        elif action == "close":
            ok = sm.close_session(session_id)
        else:
            return web.json_response({"error": f"Invalid action: {action}. Use pause/resume/close"}, status=400)
    except InvalidSessionIdError:
        return web.json_response({"error": "Invalid session_id"}, status=400)
    except OSError as e:
        logger.error("session_update_storage_error", session_id=session_id, error=str(e))
        return web.json_response({"error": "Failed to persist session"}, status=500)

    if not ok:
        return web.json_response({"error": "Session not found"}, status=404)

    return web.json_response({"status": action + "d"})


async def delete_session(request: web.Request) -> web.Response:
    """DELETE /api/sessions/{session_id} -- delete a session."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.session_manager is None:
        return web.json_response({"error": "Session manager not available"}, status=503)

    session_id = request.match_info["session_id"]
    try:
        validate_session_id(session_id)
    except InvalidSessionIdError:
        return web.json_response({"error": "Invalid session_id"}, status=400)
    session = ctx.session_manager.get_session(session_id)
    if session is None:
        return web.json_response({"error": "Session not found"}, status=404)

    # Delete on disk before removing from memory so storage failures stay consistent
    try:
        ctx.session_manager._delete_session(session_id)
    except InvalidSessionIdError:
        return web.json_response({"error": "Invalid session_id"}, status=400)
    except OSError as e:
        logger.error("session_delete_storage_error", session_id=session_id, error=str(e))
        return web.json_response({"error": "Failed to delete session"}, status=500)

    ctx.session_manager.sessions.pop(session_id, None)
    return web.json_response({"status": "deleted"})


# ── Health Handler ────────────────────────────────────────────


async def get_health(request: web.Request) -> web.Response:
    """GET /api/health -- enhanced health dashboard data."""
    ctx: APIContext = request.app["api_ctx"]

    status = {
        "status": "healthy",
        "uptime_seconds": round(time.time() - ctx.start_time),
    }

    # Agent state
    if ctx.agent is not None:
        agent_state = ctx.agent.agent_state
        status["agent"] = {
            "model_provider": ctx.agent.config.agent.model_provider if ctx.agent.config else "unknown",
            "model_id": ctx.agent.config.agent.model_id if ctx.agent.config else "unknown",
            "is_streaming": agent_state.is_streaming,
            "current_iteration": agent_state.iteration,
            "pending_tool_calls": list(agent_state.pending_tool_calls),
            "total_tool_calls": agent_state.total_tool_calls,
            "error": "Agent execution error" if agent_state.error else None,
        }
    else:
        status["agent"] = None

    # Session counts
    if ctx.session_manager is not None:
        from omniagent.gateway.session import SessionState

        all_sessions = list(ctx.session_manager.sessions.values())
        status["sessions"] = {
            "total": len(all_sessions),
            "active": sum(1 for s in all_sessions if s.state == SessionState.ACTIVE),
            "paused": sum(1 for s in all_sessions if s.state == SessionState.PAUSED),
            "closed": sum(1 for s in all_sessions if s.state == SessionState.CLOSED),
        }
    else:
        status["sessions"] = {"total": 0, "active": 0, "paused": 0, "closed": 0}

    # Channels
    if ctx.channel_manager is not None:
        status["channels"] = ctx.channel_manager.get_status()

    # Memory
    if ctx.agent is not None and ctx.agent.memory_manager is not None:
        mm = ctx.agent.memory_manager
        status["memory"] = {
            "enabled": True,
            "hybrid_enabled": getattr(mm, "hybrid_enabled", False),
        }
    else:
        status["memory"] = {"enabled": False}

    # Security
    if ctx.agent is not None:
        if ctx.agent.policy is not None:
            status["security"] = {
                "policy_profile": ctx.agent.policy.current_profile if hasattr(ctx.agent.policy, "current_profile") else "unknown",
                "allowed_tools": len(ctx.agent.policy.get_allowed_tools()) if hasattr(ctx.agent.policy, "get_allowed_tools") else 0,
                "pending_approvals": len(ctx.agent.approval_manager.get_pending_requests()) if ctx.agent.approval_manager else 0,
            }
        else:
            status["security"] = {"policy_profile": "none", "allowed_tools": 0, "pending_approvals": 0}

    # Feature flags
    if ctx.config is not None:
        status["features"] = {
            "progressive_loading": ctx.config.enable_progressive_loading,
            "parallel_execution": ctx.config.enable_parallel_execution,
            "security_guard": ctx.config.enable_security_guard,
            "self_improving": ctx.config.enable_self_improving,
        }
    else:
        status["features"] = {}

    return web.json_response(status)


# ── Skills Handlers ───────────────────────────────────────────


async def list_skills(request: web.Request) -> web.Response:
    """GET /api/skills -- list discovered skills."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.skill_manager is None:
        return web.json_response({"skills": [], "count": 0})

    skills = ctx.agent.skill_manager.discover_skills()
    result = [
        {
            "name": s.name,
            "description": s.description,
            "root_dir": str(s.root_dir),
        }
        for s in skills
    ]
    return web.json_response({"skills": result, "count": len(result)})


async def get_skill(request: web.Request) -> web.Response:
    """GET /api/skills/{name} -- get skill content."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.skill_manager is None:
        return web.json_response({"error": "Skill manager not available"}, status=503)

    name = request.match_info["skill_name"]
    # Validate name to prevent path traversal
    if ".." in name or "/" in name:
        return web.json_response({"error": "Invalid skill name"}, status=400)

    skills = ctx.agent.skill_manager.discover_skills()
    skill = next((s for s in skills if s.name == name), None)
    if skill is None:
        return web.json_response({"error": f"Skill '{name}' not found"}, status=404)

    content = ""
    patches = ""
    if skill.path.exists():
        content = skill.path.read_text(encoding="utf-8")

    if ctx.agent._skill_evolution:
        tracker = ctx.agent._skill_evolution.tracker
        if tracker:
            patch_content = tracker.get_patches_for_skill(name)
            if patch_content:
                patches = patch_content

    return web.json_response({"name": name, "content": content, "patches": patches})


async def refresh_skills(request: web.Request) -> web.Response:
    """POST /api/skills/refresh -- re-discover skills."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.skill_manager is None:
        return web.json_response({"error": "Skill manager not available"}, status=503)

    ctx.agent.skill_manager.invalidate_cache()
    skills = ctx.agent.skill_manager.discover_skills()
    return web.json_response({"status": "refreshed", "count": len(skills)})


# ── Tool Handlers ─────────────────────────────────────────────


async def list_tools(request: web.Request) -> web.Response:
    """GET /api/tools -- list tools with policy decisions."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None:
        return web.json_response({"tools": [], "profile": "none"})

    tools = []
    if ctx.agent.registry:
        for tool in ctx.agent.registry.list_tools():
            decision = "allow"
            if ctx.agent.policy:
                policy_result = ctx.agent.policy.check_tool(tool.name)
                decision = policy_result.value if hasattr(policy_result, "value") else str(policy_result)
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description if hasattr(tool, "description") else "",
                    "decision": decision,
                }
            )

    profile = "none"
    if ctx.agent.policy and hasattr(ctx.agent.policy, "current_profile"):
        profile = ctx.agent.policy.current_profile

    return web.json_response({"tools": tools, "profile": profile})


# ── Approval Handlers ─────────────────────────────────────────


async def list_pending_approvals(request: web.Request) -> web.Response:
    """GET /api/approvals -- list pending approval requests."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.approval_manager is None:
        return web.json_response({"pending": [], "count": 0})

    pending = ctx.agent.approval_manager.get_pending_requests()
    result = [
        {
            "id": r.id,
            "action": r.action,
            "description": r.description,
            "risk_level": r.risk_level,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in pending
    ]
    return web.json_response({"pending": result, "count": len(result)})


async def approve_request(request: web.Request) -> web.Response:
    """POST /api/approvals/{id}/approve -- approve a pending request."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.approval_manager is None:
        return web.json_response({"error": "Approval manager not available"}, status=503)

    req_id = request.match_info["request_id"]
    if req_id not in ctx.agent.approval_manager.requests:
        return web.json_response({"error": "Approval request not found"}, status=404)
    try:
        approved = ctx.agent.approval_manager.approve(req_id)
    except OSError as e:
        logger.error("approval_persist_error", request_id=req_id, error=str(e))
        return web.json_response({"error": "Failed to persist approval decision"}, status=500)
    if not approved:
        return web.json_response({"error": "Approval request already resolved"}, status=409)
    if ctx.on_approval_resolved is not None:
        await ctx.on_approval_resolved(req_id, "approve")
    return web.json_response({"status": "approved"})


async def deny_request(request: web.Request) -> web.Response:
    """POST /api/approvals/{id}/deny -- deny a pending request."""
    ctx: APIContext = request.app["api_ctx"]
    if ctx.agent is None or ctx.agent.approval_manager is None:
        return web.json_response({"error": "Approval manager not available"}, status=503)

    req_id = request.match_info["request_id"]
    if req_id not in ctx.agent.approval_manager.requests:
        return web.json_response({"error": "Approval request not found"}, status=404)
    try:
        denied = ctx.agent.approval_manager.deny(req_id)
    except OSError as e:
        logger.error("approval_persist_error", request_id=req_id, error=str(e))
        return web.json_response({"error": "Failed to persist approval decision"}, status=500)
    if not denied:
        return web.json_response({"error": "Approval request already resolved"}, status=409)
    if ctx.on_approval_resolved is not None:
        await ctx.on_approval_resolved(req_id, "deny")
    return web.json_response({"status": "denied"})


# ── Router Factory ────────────────────────────────────────────


def create_api_router(ctx: APIContext) -> List[web.RouteDef]:
    """Create all API route definitions."""
    return [
        # Config
        web.get("/api/config", get_config),
        web.patch("/api/config", update_config),
        web.post("/api/config/reload", reload_config_handler),
        # Sessions
        web.get("/api/sessions", list_sessions),
        web.post("/api/sessions", create_session),
        web.get("/api/sessions/{session_id}", get_session),
        web.patch("/api/sessions/{session_id}", update_session),
        web.delete("/api/sessions/{session_id}", delete_session),
        # Health
        web.get("/api/health", get_health),
        # Skills
        web.get("/api/skills", list_skills),
        web.get("/api/skills/{skill_name}", get_skill),
        web.post("/api/skills/refresh", refresh_skills),
        # Tools
        web.get("/api/tools", list_tools),
        # Approvals
        web.get("/api/approvals", list_pending_approvals),
        web.post("/api/approvals/{request_id}/approve", approve_request),
        web.post("/api/approvals/{request_id}/deny", deny_request),
    ]
