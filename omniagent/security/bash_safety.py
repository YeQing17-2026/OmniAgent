"""Shared fail-closed read-only Bash command safety classifier.

Used by both ReflexionAgent (auto-approval gate) and GuardianAgent
(review-skip check) so both layers enforce the exact same security boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

READ_ONLY_COMMANDS = frozenset(
    {
        "ls",
        "find",
        "grep",
        "cat",
        "head",
        "tail",
        "wc",
        "echo",
        "pwd",
        "which",
        "type",
        "file",
        "stat",
        "date",
        "whoami",
        "uname",
        "id",
        "env",
        "printenv",
        "sort",
        "uniq",
        "cut",
        "tr",
        "diff",
        "basename",
        "dirname",
        "realpath",
        "readlink",
    }
)

_ALLOWED_BIN_DIRS = frozenset({"/bin", "/usr/bin", "/usr/local/bin"})

_FIND_DISALLOWED_ACTIONS = frozenset(
    {
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-delete",
        "-fls",
        "-fprint",
        "-fprint0",
        "-fprintf",
    }
)

_UNIQ_BOOL_FLAGS = frozenset(
    {
        "-c",
        "-d",
        "-D",
        "-i",
        "-u",
        "-z",
        "--count",
        "--repeated",
        "--all-repeated",
        "--ignore-case",
        "--unique",
        "--zero-terminated",
    }
)
_UNIQ_SHORT_BOOL_CHARS = frozenset({"c", "d", "D", "i", "u", "z"})
_UNIQ_VALUE_OPTIONS = frozenset({"-f", "-s", "-w", "--skip-fields", "--skip-chars", "--check-chars"})

_DATE_BOOL_FLAGS = frozenset({"-u", "--utc", "--universal", "-R", "--rfc-email", "--rfc-2822", "-I", "--iso-8601"})
_DATE_VALUE_OPTIONS = frozenset({"-d", "--date", "-r", "--reference"})
_DATE_PREFIX_OPTIONS = ("--iso-8601=", "--rfc-3339=", "--date=", "--reference=")

_SORT_SHORT_BOOL_CHARS = frozenset({"b", "d", "f", "g", "h", "i", "M", "n", "R", "r", "u", "V", "c", "C", "m", "s", "z"})
_SORT_LONG_BOOL_FLAGS = frozenset(
    {
        "--ignore-leading-blanks",
        "--dictionary-order",
        "--ignore-case",
        "--general-numeric-sort",
        "--human-numeric-sort",
        "--ignore-nonprinting",
        "--month-sort",
        "--numeric-sort",
        "--random-sort",
        "--reverse",
        "--unique",
        "--version-sort",
        "--check",
        "--merge",
        "--stable",
        "--zero-terminated",
    }
)
_SORT_VALUE_OPTIONS = frozenset({"-k", "--key", "-t", "--field-separator", "-S", "--buffer-size"})
_SORT_VALUE_PREFIXES = ("--key=", "--field-separator=", "--buffer-size=", "-k", "-t", "-S")

_FILE_SHORT_BOOL_CHARS = frozenset({"b", "i", "L", "h", "z", "k", "s", "E"})
_FILE_LONG_BOOL_FLAGS = frozenset(
    {
        "--brief",
        "--mime",
        "--mime-type",
        "--mime-encoding",
        "--dereference",
        "--no-dereference",
        "--uncompress",
        "--keep-going",
        "--special-files",
    }
)

_FORBIDDEN_UNQUOTED_CHARS = frozenset({";", "&", "(", ")", "{", "}", "`", "<", "!", "\n", "\r", "\x00"})
_GLOB_CHARS = frozenset({"*", "?", "[", "]"})


@dataclass(frozen=True)
class _ShellToken:
    value: str
    quoted_or_escaped: bool = False
    has_unquoted_glob: bool = False


def _has_control_chars(command: str) -> bool:
    return any((ord(ch) < 32 and ch != "\t") or ord(ch) == 127 for ch in command)


def _consume_dev_null_redirect(command: str, gt_index: int) -> Optional[int]:
    """If command[gt_index:] is a plain redirect to /dev/null, return index after it."""
    n = len(command)
    j = gt_index + 1
    if j >= n:
        return None
    # Reject >>, >&, >|, >(
    if command[j] in (">", "&", "|", "("):
        return None
    while j < n and command[j] in (" ", "\t"):
        j += 1
    target = "/dev/null"
    if not command.startswith(target, j):
        return None
    end = j + len(target)
    if end < n and command[end] not in (" ", "\t", "|", ">"):
        return None
    return end


def _parse_safe_pipeline(command: str) -> Optional[List[List[_ShellToken]]]:
    """Parse a command into pipeline segments if it contains only safe shell syntax.

    Returns None (fail-closed) if the command uses chaining (&&, ||, ;),
    newlines or control characters, subshells, command/variable substitution
    ($..., `...`), process substitution, backgrounding, comments,
    non-/dev/null redirects, or malformed quoting/escaping.
    """
    if not isinstance(command, str) or _has_control_chars(command):
        return None

    segments: List[List[_ShellToken]] = []
    current_segment: List[_ShellToken] = []
    buf: List[str] = []
    in_token = False
    quoted_or_escaped = False
    has_unquoted_glob = False
    state = "NONE"  # "NONE" | "SINGLE" | "DOUBLE"

    i = 0
    n = len(command)

    def flush_token() -> None:
        nonlocal in_token, quoted_or_escaped, has_unquoted_glob
        if in_token:
            current_segment.append(_ShellToken("".join(buf), quoted_or_escaped, has_unquoted_glob))
            buf.clear()
            in_token = False
            quoted_or_escaped = False
            has_unquoted_glob = False

    while i < n:
        ch = command[i]

        if state == "NONE":
            if ch in _FORBIDDEN_UNQUOTED_CHARS or ch == "$":
                return None

            if ch in (" ", "\t"):
                flush_token()
                i += 1
                continue

            if ch == "#" and not in_token:
                # Reject shell comments to avoid parser differentials
                return None

            if ch == "|":
                # Reject || and |&
                if i + 1 < n and command[i + 1] in ("|", "&"):
                    return None
                flush_token()
                if not current_segment:
                    return None
                segments.append(current_segment)
                current_segment = []
                i += 1
                continue

            if ch == ">":
                # Allow >, 1>, or 2> redirecting to /dev/null.
                # If preceded directly by a regular word (e.g. `ls>/dev/null`), flush that word.
                if in_token:
                    token_str = "".join(buf)
                    if not quoted_or_escaped and token_str in ("1", "2"):
                        buf.clear()
                        in_token = False
                        quoted_or_escaped = False
                        has_unquoted_glob = False
                    else:
                        flush_token()
                next_idx = _consume_dev_null_redirect(command, i)
                if next_idx is None:
                    return None
                i = next_idx
                continue

            if ch == "\\":
                if i + 1 >= n:
                    return None
                nxt = command[i + 1]
                if nxt in ("\n", "\r", "\x00"):
                    return None
                in_token = True
                quoted_or_escaped = True
                buf.append(nxt)
                i += 2
                continue

            if ch == "'":
                state = "SINGLE"
                in_token = True
                quoted_or_escaped = True
                i += 1
                continue

            if ch == '"':
                state = "DOUBLE"
                in_token = True
                quoted_or_escaped = True
                i += 1
                continue

            in_token = True
            if ch in _GLOB_CHARS:
                has_unquoted_glob = True
            buf.append(ch)
            i += 1

        elif state == "SINGLE":
            if ch == "'":
                state = "NONE"
            else:
                buf.append(ch)
            i += 1

        elif state == "DOUBLE":
            if ch in ("`", "$"):
                return None
            if ch == "\\":
                if i + 1 >= n:
                    return None
                nxt = command[i + 1]
                if nxt in ('"', "\\", "$", "`"):
                    buf.append(nxt)
                else:
                    buf.append("\\")
                    buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                state = "NONE"
                i += 1
                continue
            buf.append(ch)
            i += 1

    if state != "NONE":
        return None

    flush_token()
    if not current_segment:
        return None
    segments.append(current_segment)
    return segments


def _extract_safe_base_command(cmd_token: _ShellToken) -> Optional[str]:
    """Validate token 0 and return its canonical base command name, or None."""
    if cmd_token.quoted_or_escaped or cmd_token.has_unquoted_glob:
        return None

    word = cmd_token.value
    if not word or "=" in word or any(ch in word for ch in _GLOB_CHARS):
        return None

    if "/" in word:
        if not word.startswith("/") or ".." in word or "//" in word:
            return None
        parent, base_cmd = word.rsplit("/", 1)
        if parent not in _ALLOWED_BIN_DIRS or not base_cmd:
            return None
        return base_cmd

    return word


def _validate_uniq_args(tokens: List[_ShellToken]) -> bool:
    """Allow only safe read-only uniq options before at most one non-glob input operand.

    Stops option parsing at the first positional operand (POSIX/BSD `uniq` treats
    any subsequent token—even flag-like tokens such as `-c`—as the output file).
    """
    positional = 0
    end_of_options = False
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.has_unquoted_glob:
            # Pathname expansion can turn one operand into two (input + output overwrite).
            return False
        if positional >= 1:
            # Any token after the first positional operand may be interpreted as an output file.
            return False
        arg = tok.value
        if end_of_options:
            positional += 1
            idx += 1
            continue
        if arg == "--":
            end_of_options = True
            idx += 1
            continue
        if arg in _UNIQ_BOOL_FLAGS:
            idx += 1
            continue
        if arg in _UNIQ_VALUE_OPTIONS:
            if idx + 1 >= len(tokens):
                return False
            val_tok = tokens[idx + 1]
            if val_tok.has_unquoted_glob or not val_tok.value.isdigit():
                return False
            idx += 2
            continue
        if arg.startswith(("--skip-fields=", "--skip-chars=", "--check-chars=")):
            _, val = arg.split("=", 1)
            if not val.isdigit():
                return False
            idx += 1
            continue
        if arg.startswith(("-f", "-s", "-w")) and len(arg) > 2 and arg[2:].isdigit():
            idx += 1
            continue
        if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1:
            if all(ch in _UNIQ_SHORT_BOOL_CHARS for ch in arg[1:]):
                idx += 1
                continue
            return False
        if arg.startswith("--"):
            return False
        positional += 1
        idx += 1
    return positional <= 1


def _validate_date_args(tokens: List[_ShellToken]) -> bool:
    """Allow only read-only date formatting/inspection options (no clock-setting)."""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.has_unquoted_glob:
            return False
        arg = tok.value
        if arg.startswith("+"):
            idx += 1
            continue
        if arg in _DATE_BOOL_FLAGS:
            idx += 1
            continue
        if arg.startswith(_DATE_PREFIX_OPTIONS):
            idx += 1
            continue
        if arg in _DATE_VALUE_OPTIONS:
            if idx + 1 >= len(tokens) or tokens[idx + 1].has_unquoted_glob:
                return False
            idx += 2
            continue
        # Reject unknown flags and all positional arguments (BSD `date` sets time positionally).
        return False
    return True


def _validate_sort_args(tokens: List[_ShellToken]) -> bool:
    """Allow only explicitly allowlisted read-only sort options (blocks --out= / --comp= abbreviations)."""
    end_of_options = False
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if not end_of_options and tok.has_unquoted_glob:
            return False
        arg = tok.value
        if end_of_options:
            idx += 1
            continue
        if arg == "--":
            end_of_options = True
            idx += 1
            continue
        if arg in _SORT_LONG_BOOL_FLAGS:
            idx += 1
            continue
        if arg in _SORT_VALUE_OPTIONS:
            if idx + 1 >= len(tokens) or tokens[idx + 1].has_unquoted_glob:
                return False
            idx += 2
            continue
        if any(arg.startswith(prefix) and len(arg) > len(prefix) for prefix in _SORT_VALUE_PREFIXES):
            idx += 1
            continue
        if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1:
            if all(ch in _SORT_SHORT_BOOL_CHARS for ch in arg[1:]):
                idx += 1
                continue
            return False
        if arg.startswith("--"):
            return False
        idx += 1
    return True


def _validate_file_args(tokens: List[_ShellToken]) -> bool:
    """Allow only read-only file(1) inspection options (blocks -C/--compile writing magic.mgc)."""
    end_of_options = False
    for tok in tokens:
        if not end_of_options and tok.has_unquoted_glob:
            return False
        arg = tok.value
        if end_of_options:
            continue
        if arg == "--":
            end_of_options = True
            continue
        if arg in _FILE_LONG_BOOL_FLAGS:
            continue
        if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1:
            if all(ch in _FILE_SHORT_BOOL_CHARS for ch in arg[1:]):
                continue
            return False
        if arg.startswith("--"):
            return False
    return True


def _has_safe_args(base_cmd: str, arg_tokens: List[_ShellToken]) -> bool:
    """Validate command-specific flags and operands that can execute code or mutate state."""
    if base_cmd == "env":
        # `env <cmd> ...` or `env -S ...` executes arbitrary commands.
        return len(arg_tokens) == 0

    if base_cmd == "find":
        for tok in arg_tokens:
            if tok.has_unquoted_glob:
                # Unquoted globs can expand to filenames starting with `-delete`/`-exec*`.
                return False
            flag = tok.value.split("=", 1)[0]
            if flag in _FIND_DISALLOWED_ACTIONS or flag.startswith(("-exec", "-ok", "-fprint", "-fls")):
                return False
        return True

    if base_cmd == "sort":
        return _validate_sort_args(arg_tokens)

    if base_cmd == "file":
        return _validate_file_args(arg_tokens)

    if base_cmd == "uniq":
        return _validate_uniq_args(arg_tokens)

    if base_cmd == "date":
        return _validate_date_args(arg_tokens)

    return True


def is_safe_read_only_bash_command(command: str) -> bool:
    """Return True only if *command* is a strictly read-only simple command or pipeline.

    Fail-closed: any shell chaining (`&&`, `||`, `;`), newlines or control chars,
    subshells, command/variable expansion (`$(...)`, `` `...` ``, `$VAR`),
    non-`/dev/null` redirection, command-name quoting/escaping, non-allowlisted
    binary, or dangerous/ambiguous action flag or glob operand returns False.
    """
    if not isinstance(command, str) or _has_control_chars(command):
        return False

    stripped = command.strip(" \t")
    if not stripped:
        return True

    segments = _parse_safe_pipeline(stripped)
    if not segments:
        return False

    for segment in segments:
        base_cmd = _extract_safe_base_command(segment[0])
        if base_cmd is None or base_cmd not in READ_ONLY_COMMANDS:
            return False
        if not _has_safe_args(base_cmd, segment[1:]):
            return False

    return True
