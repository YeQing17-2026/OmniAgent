"""Tests for Gateway Web UI XSS prevention, inline approvals, and nonce CSP headers."""

import asyncio
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from omniagent.agents.events import AgentEvent, EventBus, EventType
from omniagent.config.models import GatewayConfig, OmniAgentConfig
from omniagent.gateway.server import GatewayServer
from omniagent.security.approval import ApprovalManager, ApprovalStatus

WEB_UI_PATH = Path(__file__).resolve().parents[2] / "omniagent" / "gateway" / "web_ui.html"


def test_web_ui_has_no_inline_html_event_handlers():
    html = WEB_UI_PATH.read_text(encoding="utf-8")
    markup_only = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", html)
    assert not re.search(r"\bon[a-z]+\s*=", markup_only, flags=re.IGNORECASE)
    assert 'onclick="' not in html
    assert "onclick='" not in html


def test_web_ui_uses_safe_encoding_and_escapes_quotes():
    html = WEB_UI_PATH.read_text(encoding="utf-8")

    assert ".replace(/\"/g, '&quot;')" in html
    assert ".replace(/'/g, '&#39;')" in html
    assert "api.get('/sessions/' + encodeURIComponent(id))" in html
    assert "api.del('/sessions/' + encodeURIComponent(id))" in html
    assert "${s.id}" not in html
    assert "${a.id}" not in html
    assert "${data.request_id}" not in html
    assert '<div class="guardian-blocked-msg"' not in html
    assert "div.innerHTML = parts.join" not in html


def test_web_ui_dom_rendering_and_inline_approval_simulation_with_node():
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

// Minimal DOM harness to execute real rendering & click handlers
class NodeEl {
  constructor(tag, id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.dataset = {};
    this.style = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this._html = "";
    this.listeners = {};
    this.value = "";
    this.disabled = false;
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.classList = {
      _set: new Set(),
      add: (c) => this.classList._set.add(c),
      remove: (c) => this.classList._set.delete(c),
      toggle: (c, force) => {
        if (force === undefined) {
          if (this.classList._set.has(c)) this.classList._set.delete(c);
          else this.classList._set.add(c);
        } else if (force) this.classList._set.add(c);
        else this.classList._set.delete(c);
      },
      contains: (c) => this.classList._set.has(c),
    };
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === body) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  set textContent(v) {
    this._text = String(v);
    this._html = "";
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }
  get textContent() {
    if (this.children.length) return this.children.map((c) => c.textContent).join("");
    return this._text;
  }
  set innerHTML(v) {
    this._html = String(v);
    this._text = "";
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }
  get innerHTML() {
    return this._html;
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...items) {
    for (const item of items) this.appendChild(item);
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    child.parentNode = null;
  }
  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }
  addEventListener(ev, fn) {
    (this.listeners[ev] ||= []).push(fn);
  }
  click() {
    for (const fn of this.listeners.click || []) fn({ target: this });
  }
  focus() {}
  querySelector(sel) {
    const cls = sel.startsWith(".") ? sel.slice(1) : null;
    for (const c of this.children) {
      if (cls && c.className.split(/\s+/).includes(cls)) return c;
      const found = c.querySelector(sel);
      if (found) return found;
    }
    return null;
  }
}

const body = new NodeEl("body");
const ids = {};
for (const id of [
  "chat", "msg-input", "send-btn", "typing", "welcome", "status-dot",
  "status-text", "sessions-tbody", "skill-list", "skill-detail",
  "approvals-content", "approval-badge", "dashboard-cards", "tools-content",
]) {
  const el = new NodeEl("div", id);
  body.appendChild(el);
  ids[id] = el;
}

const fetchCalls = [];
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
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  location: { protocol: "http:", host: "127.0.0.1:18790" },
  WebSocket: class FakeWS {
    static OPEN = 1;
    constructor() { this.readyState = 1; }
    send() {}
  },
  fetch: async (url, opts = {}) => {
    fetchCalls.push({ url, method: opts.method || "GET", body: opts.body });
    if (url === "/api/sessions") {
      return { ok: true, status: 201, json: async () => ({ id: "init-sess" }) };
    }
    if (url.startsWith("/api/approvals/")) {
      return { ok: true, status: 200, json: async () => ({ status: "approved" }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  },
  document: {
    body,
    createElement: (tag) => new NodeEl(tag),
    createTextNode: (txt) => { const n = new NodeEl("#text"); n.textContent = txt; return n; },
    getElementById: (id) => ids[id] || null,
    querySelectorAll: () => [],
    querySelector: () => null,
  },
};

vm.createContext(sandbox);
vm.runInContext(
  m[1] + "\nglobalThis.__exports = { panels, approvalCards, escapeHtml, showApprovalPrompt, showActivityHighlights };",
  sandbox
);
const { panels, approvalCards, escapeHtml, showApprovalPrompt, showActivityHighlights } = sandbox.__exports;

// 1. escapeHtml escapes all 5 special characters
const xssPayload = `<img src="x" onerror='alert(1)'>&`;
assert.strictEqual(
  escapeHtml(xssPayload),
  "&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&#39;&gt;&amp;"
);
assert.strictEqual(escapeHtml(null), "");

// 2. Sessions render uses DOM nodes & textContent (never innerHTML with s.id)
panels.sessions._all = [{
  id: `s1');alert(1);//`,
  title: xssPayload,
  state: "active",
  message_count: 2,
  last_active_at: new Date().toISOString(),
}];
panels.sessions.render();
assert.strictEqual(ids["sessions-tbody"].children.length, 1);
assert.strictEqual(ids["sessions-tbody"].innerHTML, "");
const row = ids["sessions-tbody"].children[0];
assert.strictEqual(row.children[0].textContent, xssPayload);

// 3. Skills render uses DOM nodes & closures (safe for quotes in skill name)
panels.skills._skills = [{ name: `bad'"><img src=x>`, description: xssPayload }];
panels.skills.renderList();
assert.strictEqual(ids["skill-list"].children.length, 1);
assert.strictEqual(ids["skill-list"].innerHTML, "");
assert.strictEqual(ids["skill-list"].children[0].children[0].textContent, `bad'"><img src=x>`);

// 4. Guardian activity highlights render safely into #chat without innerHTML
showActivityHighlights([
  { type: "guardian_blocked", events: [{ findings: [xssPayload], time: "12:00" }] },
]);
const hlEl = ids["chat"].children[ids["chat"].children.length - 1];
assert.strictEqual(hlEl.className, "activity-highlights");
assert.strictEqual(hlEl.innerHTML, "");
assert.ok(hlEl.children[0].textContent.includes(xssPayload));

// 5. Inline approval prompt uses REST POST and cleans up approvalCards map
const reqId = `req'"><1>`;
showApprovalPrompt({
  request_id: reqId,
  tool: "bash",
  risk_level: "high",
  description: xssPayload,
  params: { command: "echo hi" },
});
assert.strictEqual(approvalCards.size, 1);
const card = approvalCards.get(reqId);
assert.ok(card.isConnected);
const approveBtn = card.querySelector(".approval-actions").children[0];
approveBtn.click();

setImmediate(() => {
  const approvalCall = fetchCalls.find((c) => c.url.includes("/api/approvals/"));
  assert.ok(approvalCall, "Inline approval must submit via REST endpoint");
  assert.strictEqual(approvalCall.method, "POST");
  assert.strictEqual(
    approvalCall.url,
    "/api/approvals/" + encodeURIComponent(reqId) + "/approve"
  );
  assert.strictEqual(approvalCards.size, 0, "Resolved card must be removed from approvalCards");
});
"""
    proc = subprocess.run(
        [node, "-e", script, str(WEB_UI_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_web_ui_handler_sets_nonce_csp_and_security_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        server = GatewayServer(OmniAgentConfig())
        async with TestClient(TestServer(server.app)) as client:
            resp1 = await client.get("/")
            body1 = await resp1.text()
            assert resp1.status == 200
            csp1 = resp1.headers.get("Content-Security-Policy", "")
            assert "script-src 'nonce-" in csp1
            assert "script-src 'self' 'unsafe-inline'" not in csp1
            assert "connect-src 'self' ws: wss:" not in csp1
            assert f"ws://127.0.0.1:{client.server.port}" in csp1
            assert "frame-ancestors 'none'" in csp1
            assert resp1.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp1.headers.get("X-Frame-Options") == "DENY"
            assert resp1.headers.get("Referrer-Policy") == "no-referrer"

            nonce_match1 = re.search(r"script-src 'nonce-([^']+)'", csp1)
            assert nonce_match1 is not None
            nonce1 = nonce_match1.group(1)
            assert f'<script nonce="{nonce1}">' in body1
            assert "__CSP_NONCE__" not in body1

            resp2 = await client.get("/")
            csp2 = resp2.headers.get("Content-Security-Policy", "")
            nonce_match2 = re.search(r"script-src 'nonce-([^']+)'", csp2)
            assert nonce_match2 is not None
            assert nonce_match2.group(1) != nonce1

    asyncio.run(run())


def test_end_to_end_eventbus_approval_and_rest_broadcast(tmp_path, monkeypatch):
    """Real EventBus + ApprovalManager + GatewayServer + REST decision + WS broadcast."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    async def run():
        event_bus = EventBus()
        approval_manager = ApprovalManager(storage_dir=tmp_path / "approvals")
        fake_agent = SimpleNamespace(
            event_bus=event_bus,
            approval_manager=approval_manager,
        )
        server = GatewayServer(
            OmniAgentConfig(gateway=GatewayConfig(require_auth=False)),
            agent=fake_agent,
        )

        async with TestClient(TestServer(server.app)) as client:
            async with client.ws_connect("/ws") as ws:
                req = approval_manager.request_approval(
                    action="execute_tool_bash",
                    description="Run command",
                    risk_level="high",
                )

                waiter = asyncio.create_task(
                    approval_manager.wait_for_approval(req.id, timeout=5.0)
                )

                # Emitting APPROVAL_REQUESTED on real EventBus must succeed (async subscriber)
                await event_bus.emit(
                    AgentEvent(
                        type=EventType.APPROVAL_REQUESTED,
                        data={
                            "request_id": req.id,
                            "tool": "bash",
                            "params": {"command": "touch x"},
                            "description": req.description,
                            "risk_level": req.risk_level,
                        },
                    )
                )

                prompt_msg = await ws.receive_json()
                assert prompt_msg["type"] == "approval_required"
                assert prompt_msg["request_id"] == req.id

                # Approving via REST resolves waiter AND broadcasts approval_resolved to WS
                approve_resp = await client.post(f"/api/approvals/{req.id}/approve")
                assert approve_resp.status == 200

                final_status = await waiter
                assert final_status == ApprovalStatus.APPROVED

                resolved_msg = await ws.receive_json()
                assert resolved_msg == {
                    "type": "approval_resolved",
                    "request_id": req.id,
                    "decision": "approve",
                }

                # Second decision on already-resolved request returns 409 without overwriting
                dup_resp = await client.post(f"/api/approvals/{req.id}/deny")
                assert dup_resp.status == 409
                assert approval_manager.requests[req.id].status == ApprovalStatus.APPROVED

                # Unknown approval request returns 404
                missing_resp = await client.post("/api/approvals/nonexistent/approve")
                assert missing_resp.status == 404

    asyncio.run(run())


def test_approval_manager_rolls_back_and_remains_retryable_on_save_failure(tmp_path, monkeypatch):
    """APPROVAL-01: persistence failure during approve/deny rolls back status so decision can be retried."""
    am = ApprovalManager(storage_dir=tmp_path / "approvals")
    req_a = am.request_approval("bash", "op a", "high")
    req_d = am.request_approval("bash", "op d", "high")

    real_save = am._save_approval

    def _fail_save(_req):
        raise OSError("disk full")

    monkeypatch.setattr(am, "_save_approval", _fail_save)

    try:
        am.approve(req_a.id)
        assert False, "expected OSError"
    except OSError:
        pass
    assert req_a.status == ApprovalStatus.PENDING
    assert req_a.decided_at is None
    assert not am._events[req_a.id].is_set()

    try:
        am.deny(req_d.id)
        assert False, "expected OSError"
    except OSError:
        pass
    assert req_d.status == ApprovalStatus.PENDING
    assert req_d.decided_at is None
    assert not am._events[req_d.id].is_set()

    # Once persistence recovers, both decisions succeed on retry
    monkeypatch.setattr(am, "_save_approval", real_save)
    assert am.approve(req_a.id) is True
    assert req_a.status == ApprovalStatus.APPROVED
    assert am._events[req_a.id].is_set()

    assert am.deny(req_d.id) is True
    assert req_d.status == ApprovalStatus.DENIED
    assert am._events[req_d.id].is_set()
