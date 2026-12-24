"""Session management for OmniAgent."""

import json
import os
import re
import secrets
import stat
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from omniagent.infra import get_logger

logger = get_logger(__name__)

SESSION_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_-]{1,128}\Z")


class InvalidSessionIdError(ValueError):
    """Raised when a session_id fails identifier or storage boundary validation."""


def validate_session_id(session_id: str) -> str:
    """Validate that session_id is a safe single-segment identifier.

    Prevents path traversal, absolute path replacement, and separator injection.
    """
    if not isinstance(session_id, str) or not SESSION_ID_PATTERN.match(session_id):
        raise InvalidSessionIdError("Invalid session_id: must match ^[A-Za-z0-9_-]{1,128}$")
    return session_id


class SessionState(str, Enum):
    """Session state."""

    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"


@dataclass
class Message:
    """Message in session history."""

    role: str  # "user", "assistant", or "tool"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Create from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class Session:
    """Agent session."""

    id: str
    user_id: str
    channel_id: str
    state: SessionState = SessionState.ACTIVE
    history: List[Message] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    last_active_at: datetime = field(default_factory=datetime.now)

    def add_message(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        """Add message to history."""
        message = Message(
            role=role,
            content=content,
            timestamp=timestamp or datetime.now(),
            metadata=metadata or {},
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            name=name,
        )
        self.history.append(message)
        self.last_active_at = datetime.now()

    def pause(self) -> None:
        """Pause session."""
        if self.state == SessionState.ACTIVE:
            self.state = SessionState.PAUSED
            logger.info("session_paused", session_id=self.id)

    def resume(self) -> None:
        """Resume session."""
        if self.state == SessionState.PAUSED:
            self.state = SessionState.ACTIVE
            self.last_active_at = datetime.now()
            logger.info("session_resumed", session_id=self.id)

    def close(self) -> None:
        """Close session."""
        self.state = SessionState.CLOSED
        logger.info("session_closed", session_id=self.id)

    def is_expired(self, timeout: int) -> bool:
        """Check if session is expired."""
        if self.state == SessionState.CLOSED:
            return True
        elapsed = datetime.now() - self.last_active_at
        return elapsed.total_seconds() > timeout

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "channel_id": self.channel_id,
            "state": self.state.value,
            "history": [msg.to_dict() for msg in self.history],
            "context": self.context,
            "created_at": self.created_at.isoformat(),
            "last_active_at": self.last_active_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Session":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            user_id=data["user_id"],
            channel_id=data["channel_id"],
            state=SessionState(data["state"]),
            history=[Message.from_dict(msg) for msg in data.get("history", [])],
            context=data.get("context", {}),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_active_at=datetime.fromisoformat(data["last_active_at"]),
        )


class SessionManager:
    """Manages agent sessions."""

    def __init__(self, storage_dir: Path, session_timeout: int = 3600):
        """
        Initialize session manager.

        Args:
            storage_dir: Directory to store session files
            session_timeout: Session timeout in seconds
        """
        self.storage_dir = storage_dir
        self.session_timeout = session_timeout
        self.sessions: Dict[str, Session] = {}

        # Create storage directory
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Load existing sessions
        self._load_sessions()

        logger.info(
            "session_manager_initialized",
            storage_dir=str(storage_dir),
            timeout=session_timeout,
        )

    def create_session(
        self,
        user_id: str,
        channel_id: str,
        session_id: Optional[str] = None,
    ) -> Session:
        """
        Create new session.

        Args:
            user_id: User identifier
            channel_id: Channel identifier
            session_id: Optional session ID (generated if not provided)

        Returns:
            New session
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        else:
            session_id = validate_session_id(session_id)

        session = Session(
            id=session_id,
            user_id=user_id,
            channel_id=channel_id,
        )

        # Persist before committing in-memory state so storage failures don't leave ghost entries
        self._save_session(session)
        self.sessions[session_id] = session

        logger.info(
            "session_created",
            session_id=session_id,
            user_id=user_id,
            channel_id=channel_id,
        )

        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get session by ID.

        Args:
            session_id: Session identifier

        Returns:
            Session or None if not found
        """
        return self.sessions.get(session_id)

    def get_or_create_session(
        self,
        user_id: str,
        channel_id: str,
        session_id: Optional[str] = None,
    ) -> Session:
        """
        Get existing session or create new one.

        Args:
            user_id: User identifier
            channel_id: Channel identifier
            session_id: Optional session ID

        Returns:
            Session
        """
        if session_id is not None:
            session_id = validate_session_id(session_id)
            if session_id in self.sessions:
                session = self.sessions[session_id]
                if not session.is_expired(self.session_timeout):
                    return session

        return self.create_session(user_id, channel_id, session_id)

    def pause_session(self, session_id: str) -> bool:
        """
        Pause session.

        Args:
            session_id: Session identifier

        Returns:
            True if paused, False if not found
        """
        session = self.get_session(session_id)
        if session:
            prev_state = session.state
            prev_active = session.last_active_at
            session.pause()
            try:
                self._save_session(session)
            except Exception:
                session.state = prev_state
                session.last_active_at = prev_active
                raise
            return True
        return False

    def resume_session(self, session_id: str) -> bool:
        """
        Resume session.

        Args:
            session_id: Session identifier

        Returns:
            True if resumed, False if not found
        """
        session = self.get_session(session_id)
        if session:
            prev_state = session.state
            prev_active = session.last_active_at
            session.resume()
            try:
                self._save_session(session)
            except Exception:
                session.state = prev_state
                session.last_active_at = prev_active
                raise
            return True
        return False

    def close_session(self, session_id: str) -> bool:
        """
        Close session.

        Args:
            session_id: Session identifier

        Returns:
            True if closed, False if not found
        """
        session = self.get_session(session_id)
        if session:
            prev_state = session.state
            prev_active = session.last_active_at
            session.close()
            try:
                self._save_session(session)
            except Exception:
                session.state = prev_state
                session.last_active_at = prev_active
                raise
            return True
        return False

    def cleanup_expired_sessions(self) -> int:
        """
        Remove expired sessions.

        Returns:
            Number of sessions cleaned up
        """
        expired = [
            sid
            for sid, session in self.sessions.items()
            if session.is_expired(self.session_timeout)
        ]

        cleaned = 0
        for session_id in expired:
            try:
                self._delete_session(session_id)
            except Exception as e:
                logger.error("session_cleanup_delete_failed", session_id=session_id, error=str(e))
                continue
            self.sessions.pop(session_id, None)
            cleaned += 1
            logger.info("session_expired", session_id=session_id)

        return cleaned

    def list_sessions(
        self,
        user_id: Optional[str] = None,
        channel_id: Optional[str] = None,
        state: Optional[SessionState] = None,
    ) -> List[Session]:
        """
        List sessions with optional filters.

        Args:
            user_id: Filter by user ID
            channel_id: Filter by channel ID
            state: Filter by state

        Returns:
            List of sessions
        """
        sessions = list(self.sessions.values())

        if user_id:
            sessions = [s for s in sessions if s.user_id == user_id]

        if channel_id:
            sessions = [s for s in sessions if s.channel_id == channel_id]

        if state:
            sessions = [s for s in sessions if s.state == state]

        return sessions

    def _session_file_path(self, session_id: str) -> Path:
        """Resolve and verify the regular-file storage path for a session ID."""
        safe_id = validate_session_id(session_id)
        expected_name = f"{safe_id}.json"
        base_dir = self.storage_dir.resolve()
        candidate = base_dir / expected_name

        try:
            st = candidate.lstat()
        except FileNotFoundError:
            st = None
        if st is not None and (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)):
            raise OSError(f"Refusing to access non-regular session entry: {expected_name}")

        resolved = candidate.resolve()
        if (
            not resolved.is_relative_to(base_dir)
            or resolved.parent != base_dir
            or resolved.name != expected_name
        ):
            raise InvalidSessionIdError("Invalid session_id: path escapes storage directory")
        return candidate

    def _save_session(self, session: Session) -> None:
        """Atomically save session to disk without truncating existing file on failure."""
        file_path = self._session_file_path(session.id)
        tmp_path = file_path.parent / f".{file_path.name}.{secrets.token_hex(8)}.tmp"
        create_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(tmp_path), create_flags, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(session.to_dict(), f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            # Re-verify destination is not a symlink or non-regular entry before replacing
            try:
                dst_st = file_path.lstat()
            except FileNotFoundError:
                dst_st = None
            if dst_st is not None and (stat.S_ISLNK(dst_st.st_mode) or not stat.S_ISREG(dst_st.st_mode)):
                raise OSError(f"Refusing to replace non-regular session entry: {file_path.name}")
            os.replace(str(tmp_path), str(file_path))
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _delete_session(self, session_id: str) -> None:
        """Delete regular session file without following symlinks."""
        file_path = self._session_file_path(session_id)
        try:
            st = file_path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise OSError(f"Refusing to delete non-regular session entry: {file_path.name}")
        file_path.unlink()

    def _load_sessions(self) -> None:
        """Load regular, non-symlinked session files matching their embedded session ID."""
        base_dir = self.storage_dir.resolve()
        read_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        for file_path in self.storage_dir.glob("*.json"):
            try:
                st = file_path.lstat()
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    logger.warning("session_load_skipped_non_regular", file=str(file_path))
                    continue
                resolved = file_path.resolve()
                if resolved.parent != base_dir:
                    logger.warning("session_load_skipped_outside_dir", file=str(file_path))
                    continue
                fd = os.open(str(file_path), read_flags)
                with os.fdopen(fd, "r", encoding="utf-8") as f:
                    data = json.load(f)
                session = Session.from_dict(data)
                validate_session_id(session.id)
                if file_path.stem != session.id:
                    logger.warning(
                        "session_load_id_filename_mismatch",
                        file=file_path.name,
                        session_id=session.id,
                    )
                    continue
                self.sessions[session.id] = session
                logger.debug("session_loaded", session_id=session.id)
            except Exception as e:
                logger.error("session_load_failed", file=str(file_path), error=str(e))
