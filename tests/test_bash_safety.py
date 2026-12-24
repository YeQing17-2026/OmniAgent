"""Tests for the shared fail-closed read-only Bash safety classifier."""

import asyncio
from types import SimpleNamespace

import pytest

from omniagent.agents.events import EventBus, EventType
from omniagent.agents.guardian import GuardianAgent, ReviewResult
from omniagent.agents.hooks import ToolHookManager
from omniagent.agents.reflexion import ReflexionAgent
from omniagent.config.models import AgentConfig, GuardianConfig
from omniagent.security.approval import ApprovalManager
from omniagent.security.audit import AuditLogger
from omniagent.security.bash_safety import is_safe_read_only_bash_command
from omniagent.security.policy import ToolPolicy, ToolProfile


@pytest.mark.parametrize(
    "command",
    [
        "",
        "   ",
        "ls -la",
        "/usr/bin/ls -la",
        "ls>/dev/null",
        "ls -la >/dev/null",
        "ls -la 1>/dev/null 2> /dev/null",
        "pwd",
        "env",
        "printenv HOME",
        "date",
        "date -u +%Y-%m-%d",
        "date --iso-8601=seconds",
        "echo 'hello; world && safe'",
        'echo "hello world"',
        'echo "rm -rf /"',
        "grep -rn 'pattern$' omniagent/",
        "find . -name '*.py' -type f",
        "find . -name '*.py' 2>/dev/null | head -n 20",
        "cat README.md | sort -u | uniq -c | wc -l",
        "sort -rn -k 2,2 -t , data.csv",
        "file -bi README.md",
        "file --mime-type README.md",
        "uniq -ci README.md",
        "uniq -f 1 README.md",
        "diff -u a.txt b.txt",
    ],
)
def test_allows_safe_read_only_commands(command: str):
    assert is_safe_read_only_bash_command(command) is True
    assert ReflexionAgent._is_safe_bash_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        # Shell chaining and control operators
        "echo ok && ls",
        "echo ok && id",
        "echo ok || ls",
        "echo ok; ls",
        "ls &",
        "ls\n",
        "ls\nid",
        "ls\rid",
        "(ls)",
        "{ ls; }",
        "ls # comment",
        # Command / variable / process substitution
        "echo $(id)",
        'echo "hello $(id)"',
        "echo `id`",
        'echo "hello `id`"',
        "echo ${PATH}",
        'echo "${PATH}"',
        "ls $HOME",
        'ls "$HOME"',
        "cat <(ls)",
        "echo hi >(cat)",
        # Redirections (other than plain /dev/null)
        "echo hi > out.txt",
        "echo hi >> /dev/null",
        "echo hi >/dev/null2",
        "echo hi 2>/tmp/err.log",
        "cat < /etc/hosts",
        "cat <<EOF",
        # Non-allowlisted pipeline stages / empty stages
        "echo ok | bash",
        "ls | xargs echo",
        "cat README.md | python3 -c 'print(1)'",
        "ls |",
        "| ls",
        "ls | | wc -l",
        "echo ok |& cat",
        # Command name obfuscation, env prefix, or untrusted path
        "'ls'",
        '"ls"',
        r"l\s",
        "/tmp/ls",
        "./ls",
        "/usr/bin/../tmp/ls",
        "PATH=/tmp ls",
        "l*",
        # Dangerous flags & glob expansion hazards on allowlisted commands (#67, #70)
        "find . -exec rm {} ;",
        "find . -execdir python3 -c 'print(1)' ;",
        "find . -ok echo {} ;",
        "find . -okdir echo {} ;",
        "find . -delete",
        "find . -fprint out.txt",
        "find . -fprintf out.txt '%p'",
        "find . -fls out.txt",
        "find *",
        "env python3 --version",
        "env -S 'sh'",
        "sort -o out.txt in.txt",
        "sort -uo out.txt in.txt",
        "sort --output=out.txt in.txt",
        "sort --out=out.txt in.txt",
        "sort --compress-program=sh in.txt",
        "sort --comp=sh in.txt",
        "sort --unknown in.txt",
        "sort *.txt",
        "file -C",
        "file --compile",
        "file -bC",
        "file *",
        "uniq in.txt out.txt",
        "uniq -c in.txt out.txt",
        "uniq in.txt -c",
        "uniq in.txt --count",
        "uniq - -c",
        "uniq *.txt",
        "uniq --unknown-flag in.txt",
        "date -s '2026-01-01'",
        "date --set='2026-01-01'",
        "date -us '2026-01-01'",
        "date 01010000",
        "date --unknown",
        # Malformed quoting / escapes (fail-closed)
        "echo 'unterminated",
        'echo "unterminated',
        "echo trailing\\",
    ],
)
def test_rejects_unsafe_or_chained_commands(command: str):
    assert is_safe_read_only_bash_command(command) is False
    assert ReflexionAgent._is_safe_bash_command(command) is False


def test_guardian_activation_and_quoted_text_consistency():
    guardian = GuardianAgent(GuardianConfig(), AgentConfig())

    # Genuine read-only command (including quoted text) skips Guardian review
    should_review, _ = guardian.should_activate_for_tool_call(
        "bash", {"command": "ls -la"}, policy_risk_level="high"
    )
    assert should_review is False

    should_review, _ = guardian.should_activate_for_tool_call(
        "bash", {"command": 'echo "rm -rf /"'}, policy_risk_level="high"
    )
    assert should_review is False

    # Leading read-only command chained with script execution MUST activate Guardian
    should_review, reason = guardian.should_activate_for_tool_call(
        "bash", {"command": "echo ok && bash deploy.sh"}, policy_risk_level="low"
    )
    assert should_review is True
    assert reason == "bash_executes_script"

    # find -execdir MUST activate Guardian
    should_review, reason = guardian.should_activate_for_tool_call(
        "bash",
        {"command": "find . -execdir python3 -c 'import os' \\;"},
        policy_risk_level="low",
    )
    assert should_review is True
    assert "high_risk_bash" in reason

    # find -delete MUST activate Guardian
    should_review, reason = guardian.should_activate_for_tool_call(
        "bash", {"command": "find . -name '*.tmp' -delete"}, policy_risk_level="low"
    )
    assert should_review is True
    assert "high_risk_bash" in reason


def test_production_guarded_execute_passes_policy_risk_to_guardian_and_blocks_auto_approve(tmp_path):
    """Exercise ReflexionAgent._guarded_execute and _execute_tool with production calling args."""

    async def run():
        agent = ReflexionAgent.__new__(ReflexionAgent)
        agent.enable_security = True
        agent.policy = ToolPolicy(profile=ToolProfile.CODING)
        agent.approval_manager = ApprovalManager(storage_dir=tmp_path / "approvals")
        agent.audit_logger = AuditLogger(log_dir=tmp_path / "audit")
        agent.event_bus = EventBus()
        agent.tool_hook_manager = ToolHookManager()
        agent.memory_manager = None
        agent.conversation_history = []
        agent._loop_repeat_threshold = 3
        agent._check_tool_loop = lambda _action: False
        agent._check_error_repeat = lambda _result: False
        agent._guardian_blocked_events = []
        agent._guardian_annotations = []
        agent._result_hashes = []
        agent.llm = None

        executed = []

        class _FakeBashTool:
            async def execute(self, params):
                executed.append(params["command"])
                return SimpleNamespace(success=True, output="ok", error=None, metadata={})

        agent.tools = {"bash": _FakeBashTool()}

        guardian = GuardianAgent(GuardianConfig(), AgentConfig())
        reviewed_commands = []

        async def _fake_review(tool_name, tool_params, context, llm):
            reviewed_commands.append(tool_params.get("command", ""))
            return ReviewResult(
                risk_level="high",
                passed=False,
                findings=["Chained write command"],
                suggestions=["Request confirmation"],
            )

        guardian.review = _fake_review
        agent._guardian = guardian

        approval_prompts = []

        async def _deny_callback(tool_name, params):
            approval_prompts.append((tool_name, params))
            return False

        agent.approval_callback = _deny_callback

        # 1. Safe read-only command skips Guardian and auto-approves without prompting
        res_safe = await agent._guarded_execute(
            {"tool": "bash", "params": {"command": "ls -la"}, "tool_call_id": "c1"}
        )
        assert res_safe == "ok"
        assert reviewed_commands == []
        assert approval_prompts == []
        assert executed == ["ls -la"]

        # 2. Chained command triggers Guardian via production policy_risk_level AND prompts approval
        res_chained = await agent._guarded_execute(
            {"tool": "bash", "params": {"command": "echo ok && touch x"}, "tool_call_id": "c2"}
        )
        assert reviewed_commands == ["echo ok && touch x"]
        assert len(approval_prompts) == 1
        assert approval_prompts[0][1]["command"] == "echo ok && touch x"
        assert "not approved" in res_chained.lower() or "denied" in res_chained.lower()
        assert executed == ["ls -la"]

        # 3. Failed Guardian review prevents auto-approval even on a read-only command
        failed_review = ReviewResult(risk_level="high", passed=False, findings=["Adverse finding"])
        res_flagged = await agent._execute_tool(
            {"tool": "bash", "params": {"command": "ls -la"}, "tool_call_id": "c3"},
            guardian_review_result=failed_review,
        )
        assert len(approval_prompts) == 2
        assert "not approved" in res_flagged.lower() or "denied" in res_flagged.lower()
        assert executed == ["ls -la"]

    asyncio.run(run())


def test_guardian_low_risk_failure_is_not_auto_approved_without_callback(tmp_path):
    """Gateway default path (approval_callback=None, auto_approve_low_risk=True) must not auto-approve failed Guardian reviews."""

    async def run():
        agent = ReflexionAgent.__new__(ReflexionAgent)
        agent.enable_security = True
        agent.policy = ToolPolicy(profile=ToolProfile.CODING)
        agent.approval_manager = ApprovalManager(
            storage_dir=tmp_path / "approvals",
            auto_approve_low_risk=True,
        )
        agent.audit_logger = AuditLogger(log_dir=tmp_path / "audit")
        agent.event_bus = EventBus()
        agent.memory_manager = None
        agent.approval_callback = None

        executed = []

        class _FakeBashTool:
            async def execute(self, params):
                executed.append(params["command"])
                return SimpleNamespace(success=True, output="ran", error=None, metadata={})

        agent.tools = {"bash": _FakeBashTool()}

        emitted_events = []

        async def _deny_on_event(event):
            emitted_events.append(event.data)
            agent.approval_manager.deny(event.data["request_id"])

        agent.event_bus.subscribe(EventType.APPROVAL_REQUESTED, _deny_on_event)

        failed_low_review = ReviewResult(
            risk_level="low",
            passed=False,
            findings=["Suspicious command flagged by Guardian"],
        )
        result = await agent._execute_tool(
            {"tool": "bash", "params": {"command": "ls -la"}, "tool_call_id": "c_low"},
            guardian_review_result=failed_low_review,
        )

        assert len(emitted_events) == 1
        assert emitted_events[0]["risk_level"] == "medium"
        assert executed == []
        assert "not approved" in result.lower() or "denied" in result.lower()

    asyncio.run(run())
