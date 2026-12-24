"""Gateway WebSocket server for OmniAgent."""

import asyncio
import hmac
import ipaddress
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Dict, Optional, Set, Tuple, TYPE_CHECKING
from urllib.parse import urlparse

from aiohttp import web, WSMsgType

from omniagent.config import OmniAgentConfig
from omniagent.infra import get_logger
from .router import MessageRouter, IncomingMessage, OutgoingMessage
from .session import InvalidSessionIdError, SessionManager

if TYPE_CHECKING:
    from omniagent.agents.reflexion import ReflexionAgent

logger = get_logger(__name__)

_SESSION_COOKIE_NAME = "omniagent_gateway_session"
_SESSION_COOKIE_TTL_SECONDS = 86400.0
_BOOTSTRAP_CODE_TTL_SECONDS = 300.0
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", ""})
_VALID_HOST_RE = re.compile(r"\A[A-Za-z0-9._:-]{1,255}\Z")
_UNRESOLVED_ENV_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}")
_JSON_REQUIRED_ENDPOINTS = frozenset(
    {
        ("POST", "/message"),
        ("PATCH", "/api/config"),
        ("POST", "/api/auth/login"),
    }
)


def _normalize_host(host: str) -> str:
    """Normalize a hostname or IP literal (including expanded IPv6 forms)."""
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return cleaned


def _is_loopback_host(host: str) -> bool:
    """Return True if *host* is localhost or any IPv4/IPv6 loopback address."""
    normalized = _normalize_host(host)
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def format_gateway_access_host(bind_host: str) -> str:
    """Format a bind host into a browser-usable URL host (mapping wildcards to loopback)."""
    normalized = _normalize_host(bind_host or "")
    if normalized in ("0.0.0.0", ""):
        return "127.0.0.1"
    if normalized == "::":
        return "[::1]"
    if ":" in normalized:
        return f"[{normalized}]"
    return normalized


def _parse_host_header(raw_host: str, default_port: int) -> Optional[Tuple[str, int]]:
    """Parse an HTTP Host header into (normalized_host, port), or None if invalid."""
    if not raw_host or any(ch.isspace() or ord(ch) < 32 for ch in raw_host):
        return None

    host_str = raw_host.strip()
    if host_str.startswith("["):
        end_bracket = host_str.find("]")
        if end_bracket <= 1:
            return None
        host_part = host_str[1:end_bracket]
        rest = host_str[end_bracket + 1 :]
        if not rest:
            port = default_port
        elif rest.startswith(":") and rest[1:].isdigit():
            port = int(rest[1:])
        else:
            return None
        try:
            host_part = str(ipaddress.ip_address(host_part))
        except ValueError:
            return None
    else:
        if host_str.count(":") > 1:
            return None
        if ":" in host_str:
            host_part, port_str = host_str.rsplit(":", 1)
            if not port_str.isdigit():
                return None
            port = int(port_str)
        else:
            host_part = host_str
            port = default_port
        host_part = _normalize_host(host_part)

    if not host_part or not _VALID_HOST_RE.match(host_part) or not (1 <= port <= 65535):
        return None
    return host_part, port


class GatewayServer:
    """WebSocket gateway server with optional channel support."""

    def __init__(
        self,
        config: OmniAgentConfig,
        agent: Optional["ReflexionAgent"] = None,
        config_path: Optional[Path] = None,
    ):
        """
        Initialize gateway server.

        Args:
            config: OmniAgent configuration
            agent: Optional ReflexionAgent instance for API endpoints
            config_path: Optional path to the active config file
        """
        self.config = config
        self.agent = agent
        self.config_path = config_path
        self.host = config.gateway.host
        self.port = config.gateway.port
        self._start_time = time.time()

        # Separate revocable browser sessions, bootstrap login codes, and policy epoch
        self._browser_sessions: Dict[str, float] = {}
        self._bootstrap_codes: Dict[str, float] = {}
        self._policy_epoch: int = 0

        # Authentication and Origin/Host policy
        self.require_auth: bool = True
        self.auth_token: Optional[str] = None
        self._token_auto_generated: bool = False
        self.allowed_origins: Set[str] = set()
        self.trusted_hosts: Set[str] = set()
        self._apply_auth_policy(config, preserve_auto_token=False)

        # Session management
        sessions_dir = Path.home() / ".omniagent" / "sessions"
        self.session_manager = SessionManager(
            storage_dir=sessions_dir,
            session_timeout=config.gateway.session_timeout,
        )

        # Message routing
        self.router = MessageRouter()

        # Channel system (lazy init)
        self.channel_manager = None
        self.message_bus = None

        # WebSocket connections, bound browser sessions, and policy epoch at handshake
        self.connections: Dict[int, web.WebSocketResponse] = {}
        self.connection_sessions: Dict[int, Optional[str]] = {}
        self.connection_policy_epochs: Dict[int, int] = {}

        # Application
        self.app = web.Application(middlewares=[self._security_middleware])
        self.app.router.add_get("/ws", self.websocket_handler)
        self.app.router.add_get("/health", self.health_handler)
        self.app.router.add_post("/message", self.http_message_handler)
        self.app.router.add_post("/api/auth/login", self.auth_login_handler)
        self.app.router.add_post("/api/auth/logout", self.auth_logout_handler)
        self.app.router.add_get("/", self.web_ui_handler)

        # API context and routes
        from .api import APIContext, create_api_router
        self.ctx = APIContext(
            agent=agent,
            session_manager=self.session_manager,
            config=self.config,
            config_path=self.config_path,
            on_approval_resolved=self._broadcast_approval_resolved,
            on_config_reloaded=self._reload_auth_policy,
        )
        self.app["api_ctx"] = self.ctx
        self.app.router.add_routes(create_api_router(self.ctx))

        logger.info(
            "gateway_server_initialized",
            host=self.host,
            port=self.port,
        )

        # Setup approval event forwarding if agent is available
        if agent is not None:
            self._setup_approval_events(agent)

    def _apply_auth_policy(
        self,
        config: OmniAgentConfig,
        preserve_auto_token: bool,
    ) -> Tuple[bool, Optional[str], Set[str], Set[str]]:
        """Validate and apply gateway auth/Origin/Host policy atomically.

        Returns previous (require_auth, auth_token, allowed_origins, trusted_hosts).
        """
        new_require_auth = bool(getattr(config.gateway, "require_auth", True))
        raw_cfg_token = getattr(config.gateway, "auth_token", None)
        if isinstance(raw_cfg_token, str) and _UNRESOLVED_ENV_RE.search(raw_cfg_token):
            raise ValueError(
                "Invalid gateway.auth_token: contains an unresolved environment variable placeholder"
            )

        env_token = os.getenv("OMNIAGENT_GATEWAY_TOKEN")
        if isinstance(env_token, str) and _UNRESOLVED_ENV_RE.search(env_token):
            raise ValueError(
                "Invalid OMNIAGENT_GATEWAY_TOKEN: contains an unresolved environment variable placeholder"
            )

        configured_token = raw_cfg_token or env_token or None
        if new_require_auth:
            if configured_token:
                new_token: Optional[str] = configured_token
                new_auto = False
            elif preserve_auto_token and self._token_auto_generated and self.auth_token:
                new_token = self.auth_token
                new_auto = True
            else:
                new_token = secrets.token_urlsafe(32)
                new_auto = True
        else:
            new_token = configured_token
            new_auto = False

        raw_allowed_origins = getattr(config.gateway, "allowed_origins", None) or []
        new_allowed_origins: Set[str] = {
            origin.rstrip("/") for origin in raw_allowed_origins if isinstance(origin, str) and origin.strip()
        }

        raw_trusted_hosts = getattr(config.gateway, "trusted_hosts", None) or []
        new_trusted_hosts: Set[str] = {
            _normalize_host(h) for h in raw_trusted_hosts if isinstance(h, str) and h.strip()
        }
        for origin in new_allowed_origins:
            try:
                parsed_origin = urlparse(origin)
                if parsed_origin.hostname:
                    new_trusted_hosts.add(_normalize_host(parsed_origin.hostname))
            except ValueError:
                continue

        prev_require_auth = self.require_auth
        prev_auth_token = self.auth_token
        prev_allowed_origins = set(self.allowed_origins)
        prev_trusted_hosts = set(self.trusted_hosts)

        self.require_auth = new_require_auth
        self.auth_token = new_token
        self._token_auto_generated = new_auto
        self.allowed_origins = new_allowed_origins
        self.trusted_hosts = new_trusted_hosts
        return prev_require_auth, prev_auth_token, prev_allowed_origins, prev_trusted_hosts

    async def _close_all_websockets(self, reason: bytes = b"Auth policy reloaded") -> None:
        """Close every live WebSocket connection (both browser-session and Bearer-authenticated)."""
        for conn_id, ws in list(self.connections.items()):
            self.connections.pop(conn_id, None)
            self.connection_sessions.pop(conn_id, None)
            self.connection_policy_epochs.pop(conn_id, None)
            if not ws.closed:
                try:
                    await ws.close(code=4401, message=reason)
                except Exception:
                    pass

    async def _reload_auth_policy(self, new_config: OmniAgentConfig) -> None:
        """Atomically refresh gateway auth/Origin/Host policy and revoke stale WebSockets."""
        (
            prev_require_auth,
            prev_auth_token,
            prev_allowed_origins,
            prev_trusted_hosts,
        ) = self._apply_auth_policy(
            new_config,
            preserve_auto_token=True,
        )
        self.config = new_config

        token_changed = prev_auth_token != self.auth_token
        auth_tightened = (not prev_require_auth) and self.require_auth
        origins_tightened = bool(prev_allowed_origins - self.allowed_origins)
        hosts_tightened = bool(prev_trusted_hosts - self.trusted_hosts)

        if token_changed or auth_tightened or origins_tightened or hosts_tightened:
            self._policy_epoch += 1
            self._browser_sessions.clear()
            self._bootstrap_codes.clear()
            await self._close_all_websockets(reason=b"Auth policy reloaded")

    @staticmethod
    def _extract_message_fields(payload: dict) -> Tuple[Optional[str], str, str, str, dict]:
        """Validate and extract message payload fields for WS and HTTP handlers."""
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("session_id must be a string or null")

        user_id = payload.get("user_id", "anonymous")
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")

        channel_id = payload.get("channel_id", "web")
        if not isinstance(channel_id, str):
            raise ValueError("channel_id must be a string")

        content = payload.get("content", "")
        if not isinstance(content, str):
            raise ValueError("content must be a string")

        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")

        return session_id, user_id, channel_id, content, metadata

    @staticmethod
    def _constant_time_equals(candidate: Optional[str], expected: Optional[str]) -> bool:
        """UTF-8 safe constant-time string comparison (never raises TypeError on non-ASCII)."""
        if not isinstance(candidate, str) or not isinstance(expected, str) or not candidate or not expected:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))

    def _matches_token(self, candidate: Optional[str]) -> bool:
        """Constant-time comparison against the active gateway API auth token."""
        return self._constant_time_equals(candidate, self.auth_token)

    def create_bootstrap_code(self, ttl_seconds: float = _BOOTSTRAP_CODE_TTL_SECONDS) -> str:
        """Issue a short-lived, single-use login code for one-click Web UI bootstrap."""
        self._prune_auth_stores()
        code = secrets.token_urlsafe(32)
        self._bootstrap_codes[code] = time.time() + ttl_seconds
        return code

    def _consume_bootstrap_code(self, candidate: Optional[str]) -> bool:
        """Validate and atomically consume a single-use bootstrap login code."""
        self._prune_auth_stores()
        if not isinstance(candidate, str) or not candidate:
            return False
        now = time.time()
        matched_key: Optional[str] = None
        for code, expires_at in list(self._bootstrap_codes.items()):
            if expires_at > now and self._constant_time_equals(candidate, code):
                matched_key = code
                break
        if matched_key is None:
            return False
        self._bootstrap_codes.pop(matched_key, None)
        return True

    def _issue_browser_session(self, ttl_seconds: float = _SESSION_COOKIE_TTL_SECONDS) -> str:
        """Mint a separate revocable browser session token (distinct from the API Bearer token)."""
        self._prune_auth_stores()
        session_token = secrets.token_urlsafe(32)
        self._browser_sessions[session_token] = time.time() + ttl_seconds
        return session_token

    def _match_browser_session(self, candidate: Optional[str]) -> Optional[str]:
        """Return the canonical active session key if *candidate* is valid and unexpired."""
        self._prune_auth_stores()
        if not isinstance(candidate, str) or not candidate:
            return None
        now = time.time()
        for session_token, expires_at in list(self._browser_sessions.items()):
            if expires_at > now and self._constant_time_equals(candidate, session_token):
                return session_token
        return None

    def _is_valid_browser_session(self, candidate: Optional[str]) -> bool:
        return self._match_browser_session(candidate) is not None

    async def _close_session_websockets(self, session_token: str, reason: bytes = b"Session revoked") -> None:
        """Close all live WebSocket connections bound to a revoked or expired browser session."""
        for conn_id, bound_session in list(self.connection_sessions.items()):
            if bound_session is not None and self._constant_time_equals(bound_session, session_token):
                ws = self.connections.get(conn_id)
                self.connections.pop(conn_id, None)
                self.connection_sessions.pop(conn_id, None)
                self.connection_policy_epochs.pop(conn_id, None)
                if ws is not None and not ws.closed:
                    try:
                        await ws.close(code=4401, message=reason)
                    except Exception:
                        pass

    async def _revoke_browser_session(self, candidate: Optional[str]) -> None:
        """Revoke a browser session cookie token and close any WebSockets bound to it."""
        if not isinstance(candidate, str) or not candidate:
            return
        revoked: Optional[str] = None
        for session_token in list(self._browser_sessions.keys()):
            if self._constant_time_equals(candidate, session_token):
                self._browser_sessions.pop(session_token, None)
                revoked = session_token
                break
        if revoked is not None:
            await self._close_session_websockets(revoked, reason=b"Session revoked")

    def _prune_auth_stores(self) -> None:
        now = time.time()
        for code, exp in list(self._bootstrap_codes.items()):
            if exp <= now:
                self._bootstrap_codes.pop(code, None)
        for sess, exp in list(self._browser_sessions.items()):
            if exp <= now:
                self._browser_sessions.pop(sess, None)

    def _is_valid_host(self, request: web.Request) -> Optional[Tuple[str, int]]:
        """Validate Host header against bind address and trusted_hosts to prevent DNS rebinding."""
        default_port = 443 if request.scheme == "https" else 80
        parsed = _parse_host_header(request.headers.get("Host", ""), default_port)
        if parsed is None:
            return None

        req_host, _ = parsed
        bind_host = _normalize_host(self.host or "")

        if _is_loopback_host(req_host) or req_host in self.trusted_hosts:
            return parsed

        # For specific non-wildcard bind addresses, allow matching the bound host itself.
        # For wildcard binds (0.0.0.0 / ::), non-loopback hosts MUST be in trusted_hosts.
        if bind_host not in _WILDCARD_HOSTS and req_host == bind_host:
            return parsed

        return None

    def _is_allowed_origin(self, origin: str, request: web.Request, parsed_host: Tuple[str, int]) -> bool:
        """Validate Origin header to block CSWSH and cross-site requests."""
        normalized = origin.strip().rstrip("/")
        if not normalized or normalized.lower() == "null":
            return False
        if normalized in self.allowed_origins:
            return True

        try:
            parsed = urlparse(normalized)
            origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            return False

        if parsed.scheme not in ("http", "https"):
            return False
        if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
            return False
        if parsed.scheme != request.scheme:
            return False

        if not parsed.hostname:
            return False
        origin_host = _normalize_host(parsed.hostname)

        req_host, req_port = parsed_host
        if origin_port != req_port:
            return False
        if origin_host == req_host:
            return True
        if _is_loopback_host(origin_host) and _is_loopback_host(req_host):
            return True
        return False

    def _resolve_request_auth(self, request: web.Request) -> Tuple[bool, Optional[str]]:
        """Return (is_authenticated, bound_browser_session_or_none)."""
        if not self.require_auth:
            return True, None

        auth_header = request.headers.get("Authorization", "")
        if auth_header:
            parts = auth_header.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                if self._matches_token(parts[1].strip()):
                    return True, None

        header_token = request.headers.get("X-OmniAgent-Token")
        if self._matches_token(header_token):
            return True, None

        cookie_token = request.cookies.get(_SESSION_COOKIE_NAME)
        matched_session = self._match_browser_session(cookie_token)
        if matched_session is not None:
            return True, matched_session

        return False, None

    def _is_authenticated(self, request: web.Request) -> bool:
        ok, _ = self._resolve_request_auth(request)
        return ok

    @staticmethod
    def _requires_json_content_type(request: web.Request) -> bool:
        """Return True if this mutation route requires Content-Type: application/json."""
        if (request.method, request.path) in _JSON_REQUIRED_ENDPOINTS:
            return True
        if request.method == "PATCH" and request.path.startswith("/api/sessions/"):
            return True
        if request.method == "POST" and request.path == "/api/sessions":
            content_length = request.headers.get("Content-Length")
            has_body = (
                bool(request.headers.get("Transfer-Encoding"))
                or (content_length is not None and content_length.isdigit() and int(content_length) > 0)
            )
            return has_body
        return False

    @web.middleware
    async def _security_middleware(self, request: web.Request, handler):
        """Enforce Host validation, Origin checks, Content-Type, and authentication."""
        parsed_host = self._is_valid_host(request)
        if parsed_host is None:
            logger.warning("gateway_forbidden_host", host=request.headers.get("Host", ""), path=request.path)
            return web.json_response({"error": "Forbidden host"}, status=403)

        origin = request.headers.get("Origin")
        if origin is not None and not self._is_allowed_origin(origin, request, parsed_host):
            logger.warning("gateway_forbidden_origin", origin=origin, path=request.path)
            return web.json_response({"error": "Forbidden origin"}, status=403)

        if self._requires_json_content_type(request):
            if request.content_type != "application/json":
                return web.json_response(
                    {"error": "Content-Type must be application/json"},
                    status=415,
                )

        # Record policy epoch at authentication/validation time to close handshake races
        request["auth_policy_epoch"] = self._policy_epoch

        if self.require_auth:
            public_paths = {"/", "/health", "/api/auth/login", "/api/auth/logout"}
            if request.path not in public_paths:
                authenticated, bound_session = self._resolve_request_auth(request)
                if not authenticated:
                    return web.json_response(
                        {"error": "Unauthorized"},
                        status=401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                request["bound_browser_session"] = bound_session

        return await handler(request)

    def _set_session_cookie(self, response: web.StreamResponse, request: web.Request, session_token: str) -> None:
        """Attach an HttpOnly SameSite=Strict revocable browser session cookie."""
        response.set_cookie(
            _SESSION_COOKIE_NAME,
            session_token,
            httponly=True,
            samesite="Strict",
            secure=(request.scheme == "https"),
            path="/",
        )

    async def auth_login_handler(self, request: web.Request) -> web.Response:
        """POST /api/auth/login -- exchange API token for a separate revocable session cookie."""
        if not self.require_auth:
            return web.json_response({"status": "authenticated"})

        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        if not isinstance(payload, dict):
            return web.json_response({"error": "Body must be a JSON object"}, status=400)

        token = payload.get("token")
        if not isinstance(token, str) or not self._matches_token(token.strip()):
            return web.json_response({"error": "Invalid authentication token"}, status=401)

        session_token = self._issue_browser_session()
        response = web.json_response(
            {"status": "authenticated"},
            headers={"Cache-Control": "no-store"},
        )
        self._set_session_cookie(response, request, session_token)
        return response

    async def auth_logout_handler(self, request: web.Request) -> web.Response:
        """POST /api/auth/logout -- revoke current browser session cookie and close its WebSockets."""
        cookie_token = request.cookies.get(_SESSION_COOKIE_NAME)
        await self._revoke_browser_session(cookie_token)
        response = web.json_response(
            {"status": "logged_out"},
            headers={"Cache-Control": "no-store"},
        )
        response.del_cookie(_SESSION_COOKIE_NAME, path="/")
        return response

    def setup_channels(self) -> None:
        """Initialize channel system if channels are configured."""
        from omniagent.channels import ChannelManager, MessageBus

        channels_config = getattr(self.config, "channels", None)
        if channels_config is None:
            return

        # Check if any channel is actually configured.
        # Pydantic v2 with extra="allow" stores extra fields in __pydantic_extra__,
        # so we use model_dump() to include them.
        has_enabled = False
        if isinstance(channels_config, dict):
            sections = channels_config.values()
        else:
            sections = channels_config.model_dump().values()

        for section in sections:
            if section is None:
                continue
            enabled = (
                section.get("enabled", False)
                if isinstance(section, dict)
                else getattr(section, "enabled", False)
            )
            if enabled:
                has_enabled = True
                break

        if not has_enabled:
            return

        self.message_bus = MessageBus()
        self.router.set_message_bus(self.message_bus)
        self.channel_manager = ChannelManager(channels_config, self.message_bus)

        if self.channel_manager.enabled_channels:
            logger.info("channels_configured", channels=self.channel_manager.enabled_channels)

        self.ctx.channel_manager = self.channel_manager

    async def websocket_handler(self, request: web.Request) -> web.WebSocketResponse:
        """
        Handle WebSocket connections.

        Args:
            request: HTTP request

        Returns:
            WebSocket response
        """
        bound_session = request.get("bound_browser_session")
        conn_epoch = request.get("auth_policy_epoch", self._policy_epoch)
        if conn_epoch != self._policy_epoch or (
            bound_session is not None and not self._is_valid_browser_session(bound_session)
        ):
            return web.json_response({"error": "Unauthorized"}, status=401)

        ws = web.WebSocketResponse()
        await ws.prepare(request)

        # Re-verify policy epoch and browser session after async handshake before registering
        if conn_epoch != self._policy_epoch or (
            bound_session is not None and not self._is_valid_browser_session(bound_session)
        ):
            await ws.close(code=4401, message=b"Auth policy reloaded")
            return ws

        # Generate connection ID, bind browser session, and record auth policy epoch
        connection_id = id(ws)
        self.connections[connection_id] = ws
        self.connection_sessions[connection_id] = bound_session
        self.connection_policy_epochs[connection_id] = conn_epoch

        logger.info("websocket_connected", connection_id=connection_id)

        try:
            async for msg in ws:
                if conn_epoch != self._policy_epoch:
                    await ws.close(code=4401, message=b"Auth policy reloaded")
                    break
                if bound_session is not None and not self._is_valid_browser_session(bound_session):
                    await ws.close(code=4401, message=b"Session expired")
                    break
                if msg.type == WSMsgType.TEXT:
                    await self._handle_message(ws, msg.data, connection_id)
                elif msg.type == WSMsgType.ERROR:
                    logger.error(
                        "websocket_error",
                        connection_id=connection_id,
                        error=ws.exception(),
                    )
        finally:
            self.connections.pop(connection_id, None)
            self.connection_sessions.pop(connection_id, None)
            self.connection_policy_epochs.pop(connection_id, None)
            logger.info("websocket_disconnected", connection_id=connection_id)

        return ws

    async def _handle_message(
        self,
        ws: web.WebSocketResponse,
        data: str,
        connection_id: int,
    ) -> None:
        """
        Handle incoming WebSocket message.

        Args:
            ws: WebSocket response
            data: Message data (JSON)
            connection_id: Connection identifier
        """
        try:
            # Parse message
            payload = json.loads(data)
            if not isinstance(payload, dict):
                await ws.send_json({"error": "Message payload must be a JSON object"})
                return
            logger.debug("message_received", payload=payload)

            # Handle approval response from client
            if payload.get("type") == "approval_response":
                await self._handle_approval_response(payload, connection_id)
                return

            # Extract and validate fields
            try:
                session_id, user_id, channel_id, content, metadata = self._extract_message_fields(payload)
            except ValueError as e:
                await ws.send_json({"error": str(e)})
                return

            # Create incoming message
            incoming = IncomingMessage(
                session_id=session_id,
                user_id=user_id,
                channel_id=channel_id,
                content=content,
                metadata=metadata,
            )

            # Get or create session
            session = self.session_manager.get_or_create_session(
                user_id=user_id,
                channel_id=channel_id,
                session_id=session_id,
            )

            # Add user message to history
            session.add_message("user", content, metadata)

            # Update incoming message with session ID
            incoming.session_id = session.id

            # Route to agent
            outgoing = await self.router.route_to_agent(incoming)

            # Add assistant message to history
            session.add_message("assistant", outgoing.content, outgoing.metadata)

            # Send response
            response = {
                "session_id": outgoing.session_id,
                "content": outgoing.content,
                "metadata": outgoing.metadata,
            }
            await ws.send_json(response)

            logger.info(
                "message_handled",
                session_id=session.id,
                connection_id=connection_id,
            )

        except json.JSONDecodeError as e:
            logger.error("invalid_json", error=str(e))
            await ws.send_json({"error": "Invalid JSON"})
        except InvalidSessionIdError:
            logger.warning("invalid_ws_session_id")
            await ws.send_json({"error": "Invalid session_id"})
        except OSError as e:
            logger.error("ws_session_storage_error", error=str(e))
            await ws.send_json({"error": "Failed to persist session"})
        except Exception as e:
            logger.error("message_handling_error", error=str(e))
            await ws.send_json({"error": "Message handling failed"})

    async def web_ui_handler(self, request: web.Request) -> web.Response:
        """Serve the web chat UI with single-use ?code= bootstrap and nonce-based CSP."""
        query_code = request.query.get("code")
        if self.require_auth and query_code is not None:
            if not self._consume_bootstrap_code(query_code):
                return web.json_response({"error": "Invalid or expired bootstrap code"}, status=401)
            session_token = self._issue_browser_session()
            redirect_resp = web.Response(
                status=302,
                headers={"Location": "/", "Cache-Control": "no-store"},
            )
            self._set_session_cookie(redirect_resp, request, session_token)
            return redirect_resp

        html_path = Path(__file__).parent / "web_ui.html"
        nonce = secrets.token_urlsafe(16)
        try:
            html = html_path.read_text(encoding="utf-8").replace("__CSP_NONCE__", nonce)
        except FileNotFoundError:
            html = "<h1>OmniAgent Web UI not found</h1>"

        raw_host = request.headers.get("Host", "").strip()
        if raw_host and re.fullmatch(r"[A-Za-z0-9.\[\]:-]{1,255}", raw_host):
            connect_src = f"'self' ws://{raw_host} wss://{raw_host}"
        else:
            connect_src = "'self'"

        headers = {
            "Content-Security-Policy": (
                f"default-src 'self'; "
                f"script-src 'nonce-{nonce}'; "
                f"style-src 'self' 'unsafe-inline'; "
                f"connect-src {connect_src}; "
                f"img-src 'self' data:; "
                f"object-src 'none'; "
                f"base-uri 'none'; "
                f"frame-ancestors 'none'"
            ),
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        }
        return web.Response(
            text=html,
            content_type="text/html",
            charset="utf-8",
            headers=headers,
        )

    async def health_handler(self, request: web.Request) -> web.Response:
        """
        Health check endpoint.

        Returns minimal status when unauthenticated and detailed metrics when authenticated.
        """
        if self.require_auth and not self._is_authenticated(request):
            return web.json_response({"status": "healthy"})

        status = {
            "status": "healthy",
            "sessions": len(self.session_manager.sessions),
            "connections": len(self.connections),
        }
        if self.channel_manager:
            status["channels"] = self.channel_manager.get_status()
        return web.json_response(status)

    async def http_message_handler(self, request: web.Request) -> web.Response:
        """
        HTTP message endpoint (alternative to WebSocket).

        Args:
            request: HTTP request

        Returns:
            Message response
        """
        try:
            # Parse request
            try:
                payload = await request.json()
            except json.JSONDecodeError:
                return web.json_response({"error": "Invalid JSON"}, status=400)

            if not isinstance(payload, dict):
                return web.json_response({"error": "Body must be a JSON object"}, status=400)

            # Extract and validate fields
            try:
                session_id, user_id, channel_id, content, metadata = self._extract_message_fields(payload)
            except ValueError as e:
                return web.json_response({"error": str(e)}, status=400)

            # Create incoming message
            incoming = IncomingMessage(
                session_id=session_id,
                user_id=user_id,
                channel_id=channel_id,
                content=content,
                metadata=metadata,
            )

            # Get or create session
            session = self.session_manager.get_or_create_session(
                user_id=user_id,
                channel_id=channel_id,
                session_id=session_id,
            )

            # Add user message to history
            session.add_message("user", content, metadata)

            # Update incoming message with session ID
            incoming.session_id = session.id

            # Route to agent
            outgoing = await self.router.route_to_agent(incoming)

            # Add assistant message to history
            session.add_message("assistant", outgoing.content, outgoing.metadata)

            # Return response
            return web.json_response({
                "session_id": outgoing.session_id,
                "content": outgoing.content,
                "metadata": outgoing.metadata,
            })

        except InvalidSessionIdError:
            logger.warning("invalid_http_session_id")
            return web.json_response({"error": "Invalid session_id"}, status=400)
        except OSError as e:
            logger.error("http_session_storage_error", error=str(e))
            return web.json_response({"error": "Failed to persist session"}, status=500)
        except Exception as e:
            logger.error("http_message_error", error=str(e))
            return web.json_response({"error": "Internal server error"}, status=500)

    async def _broadcast_to_authorized_websockets(self, payload: dict) -> None:
        """Broadcast *payload* only to live, still-authorized WebSocket clients."""
        for conn_id, ws in list(self.connections.items()):
            conn_epoch = self.connection_policy_epochs.get(conn_id)
            bound_session = self.connection_sessions.get(conn_id)
            policy_stale = conn_epoch is not None and conn_epoch != self._policy_epoch
            session_expired = bound_session is not None and not self._is_valid_browser_session(bound_session)
            if policy_stale or session_expired:
                self.connections.pop(conn_id, None)
                self.connection_sessions.pop(conn_id, None)
                self.connection_policy_epochs.pop(conn_id, None)
                if not ws.closed:
                    try:
                        reason = b"Auth policy reloaded" if policy_stale else b"Session expired"
                        await ws.close(code=4401, message=reason)
                    except Exception:
                        pass
                continue
            if ws.closed:
                continue
            try:
                await ws.send_json(payload)
            except Exception:
                pass

    async def _broadcast_approval_resolved(self, request_id: str, decision: str) -> None:
        """Broadcast an approval resolution event to authorized WebSocket clients."""
        await self._broadcast_to_authorized_websockets(
            {
                "type": "approval_resolved",
                "request_id": request_id,
                "decision": decision,
            }
        )

    def _setup_approval_events(self, agent: "ReflexionAgent") -> None:
        """Subscribe to approval events and push to authorized WebSocket clients."""

        from omniagent.agents.events import AgentEvent, EventType

        async def on_approval_requested(event: AgentEvent) -> None:
            """Push approval request to all authorized WebSocket clients."""
            await self._broadcast_to_authorized_websockets(
                {
                    "type": "approval_required",
                    "request_id": event.data["request_id"],
                    "tool": event.data["tool"],
                    "params": event.data.get("params", {}),
                    "description": event.data.get("description", ""),
                    "risk_level": event.data.get("risk_level", "medium"),
                }
            )

        agent.event_bus.subscribe(
            EventType.APPROVAL_REQUESTED, on_approval_requested
        )
        logger.info("approval_events_subscribed")

    async def _handle_approval_response(
        self, payload: dict, connection_id: int
    ) -> None:
        """Handle approval/deny response from a WebSocket client."""
        if not self.agent:
            return

        request_id = payload.get("request_id", "")
        decision = payload.get("decision", "")

        updated = False
        if decision == "approve":
            updated = self.agent.approval_manager.approve(request_id)
            if updated:
                logger.info("approval_approved_via_ws",
                            request_id=request_id, connection_id=connection_id)
        elif decision == "deny":
            updated = self.agent.approval_manager.deny(request_id)
            if updated:
                logger.info("approval_denied_via_ws",
                            request_id=request_id, connection_id=connection_id)

        if updated:
            await self._broadcast_approval_resolved(request_id, decision)

    async def start(self) -> None:
        """Start the gateway server."""
        logger.info("starting_gateway_server", host=self.host, port=self.port)

        # Setup and start channels
        self.setup_channels()
        if self.message_bus:
            await self.router.start_bridge()
        if self.channel_manager and self.channel_manager.enabled_channels:
            asyncio.create_task(self._run_channel_manager())

        # Start cleanup task
        asyncio.create_task(self._cleanup_task())

        # Run server
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()

        logger.info("gateway_server_started", host=self.host, port=self.port)

    async def _run_channel_manager(self) -> None:
        """Run the channel manager in a background task."""
        try:
            await self.channel_manager.start_all()
        except Exception as e:
            logger.error("channel_manager_error", error=str(e))

    async def stop(self) -> None:
        """Stop the gateway server and channels."""
        if self.channel_manager:
            await self.channel_manager.stop_all()
        await self.router.stop_bridge()

    async def _cleanup_task(self) -> None:
        """Periodic cleanup of expired sessions."""
        while True:
            await asyncio.sleep(60)  # Run every minute
            try:
                cleaned = self.session_manager.cleanup_expired_sessions()
                if cleaned > 0:
                    logger.info("sessions_cleaned", count=cleaned)
                for conn_id, bound_session in list(self.connection_sessions.items()):
                    if bound_session is not None and not self._is_valid_browser_session(bound_session):
                        await self._close_session_websockets(bound_session, reason=b"Session expired")
            except Exception as e:
                logger.error("cleanup_error", error=str(e))

    def run(self) -> None:
        """Run the gateway server (blocking)."""

        async def _run():
            await self.start()
            # Block forever
            try:
                while True:
                    await asyncio.sleep(3600)
            except asyncio.CancelledError:
                pass

        asyncio.run(_run())
