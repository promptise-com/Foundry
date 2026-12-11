---
seo_title: "Human-in-the-Loop Approval for Agent Tools"
description: "Require human approval before an agent runs sensitive tools: approval policies, callback, webhook and queue handlers, denials and HMAC request signing."
---

# Human-in-the-Loop Approval

Require human approval before executing sensitive tool calls. The agent pauses, sends an approval request to a human reviewer, and waits for a decision before proceeding or adapting.

!!! info "Server-side approval gates"
    This page covers **agent-side** approval: governance the agent applies to
    its own tool calls. To enforce approval **where the tool lives**, for any
    MCP client (declared with `@server.tool(requires_approval=True)` and
    enforced by `ApprovalGateMiddleware`), see
    [Approval Gates (Server-Side HITL)](../mcp/server/approval-gates.md).
    Both share the same `ApprovalRequest` / `ApprovalDecision` /
    `ApprovalHandler` protocol, so handlers written for one work with the other.
    When such a gate asks the calling client for confirmation, the agent's
    `approval=` handler answers it. See
    [Server-side approval gates](#server-side-approval-gates) below.

```python
from promptise import build_agent, ApprovalPolicy, CallbackApprovalHandler, ApprovalDecision

async def my_approver(request):
    print(f"Agent wants to call: {request.tool_name}({request.arguments})")
    answer = input("Approve? [y/n]: ").strip().lower()
    return ApprovalDecision(approved=(answer == "y"))

agent = await build_agent(
    servers=servers,
    model="openai:gpt-6.1-terra",
    approval=ApprovalPolicy(
        tools=["send_email", "delete_*", "payment_*"],
        handler=CallbackApprovalHandler(my_approver),
    ),
)
```

---

## How It Works

```mermaid
graph TD
    U[User sends message] --> R["Agent decides to call<br/>send_email(to=..., subject=...)"]
    R --> M{"ApprovalPolicy: does send_email<br/>match a pattern in tools=[send_*]?"}
    M -->|no match| X[Tool executes immediately<br/>zero overhead]
    M -->|match| B["1. Build ApprovalRequest<br/>unique ID, tool name, redacted arguments,<br/>caller identity, agent ID, last messages"]
    B --> S["2. Send to ApprovalHandler<br/>webhook POST, async callback or UI queue"]
    S --> P["3. Agent execution pauses<br/>the event loop stays free for other requests"]
    P --> H["4. Human reviews<br/>Approve, Deny or Approve with edits"]
    H --> D{"5. Decision received<br/>or timeout"}
    D -->|approved| OK["Tool executes with the original<br/>or modified arguments, agent continues"]
    D -->|denied| NO["Tool returns DENIED: reason<br/>agent adapts"]
    D -->|timeout| TO["on_timeout=deny returns a denial<br/>on_timeout=allow proceeds"]
```

**Key principle:** The LLM calls tools normally. The approval wrapper intercepts matching tool calls. On approval, the tool runs. On denial, the tool returns a "DENIED" message as its result: the LLM sees this and adapts (tries alternatives, asks for help, or reports it can't proceed). If the reviewer changed the arguments, the result says so, so the LLM doesn't mistake the edited outcome for the one it asked for.

---

## Setup Guide

### Step 1: Choose which tools need approval

Use glob patterns to match tool names:

```python
tools=["send_email"]              # Exact match, only send_email
tools=["send_*"]                  # Wildcard: send_email, send_notification, send_sms
tools=["delete_*", "payment_*"]   # Multiple patterns
tools=["*"]                       # Every tool requires approval (for maximum control)
```

Patterns use Python's `fnmatch`: `*` matches any characters, `?` matches one character.

### Step 2: Choose a handler

Three built-in handlers + custom protocol:

| Handler | Best for | How it works |
|---|---|---|
| `CallbackApprovalHandler` | Quick integration, scripts, Slack bots | Call your async function, return decision |
| `WebhookApprovalHandler` | External approval systems, REST APIs | POST request + poll for decision |
| `QueueApprovalHandler` | In-process UIs (Gradio, Streamlit) | asyncio.Queue: UI reads, user clicks, decision flows back |
| Custom (protocol) | Anything else | Implement one async method |

### Step 3: Configure the policy

```python
from promptise import ApprovalPolicy

policy = ApprovalPolicy(
    tools=["send_email", "delete_*"],
    handler=my_handler,
    timeout=300,                  # 5 minutes to decide
    on_timeout="deny",            # Deny if no response
    include_arguments=True,       # Show tool args to reviewer
    redact_sensitive=True,        # Redact PII/credentials in args
    max_pending=10,               # Max 10 concurrent pending approvals
    max_retries_after_deny=3,     # Stop asking after 3 denials...
    deny_window=600,              # ...within 10 minutes...
    deny_scope="session",         # ...for the same user and session
    sequential=False,             # Ask about parallel calls concurrently
    context_messages=3,           # Conversation messages shown to the reviewer
)
```

### Step 4: Pass to build_agent

```python
agent = await build_agent(
    servers=servers,
    model="openai:gpt-6.1-terra",
    approval=policy,
)
```

That's it. Every tool call matching your patterns now requires human approval.

---

## ApprovalPolicy: All Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `tools` | `list[str]` | **required** | Glob patterns for tool names. `"send_*"` matches `send_email`, `send_notification`. |
| `handler` | `ApprovalHandler \| Callable` | **required** | How to send and receive approval decisions. |
| `timeout` | `float` | `300` | Seconds to wait for a decision before `on_timeout` triggers. Min: > 0. Max: 86,400 (24 hours). |
| `on_timeout` | `"deny" \| "allow"` | `"deny"` | Action when timeout expires. `"deny"` is the safe default. Use `"allow"` only for non-critical, low-risk tools. |
| `include_arguments` | `bool` | `True` | Include tool arguments in the approval request. Set to `False` to hide arguments from reviewers (e.g., when arguments contain data the reviewer shouldn't see). |
| `redact_sensitive` | `bool` | `True` | Run the arguments and `context_summary` through PII/credential detection before sending them to the reviewer. Each string value is redacted on its own, so the arguments keep their structure. Only the reviewer's copy is redacted: [`AutoApprovalClassifier`](approval-classifier.md#rules-see-the-real-arguments) rules match the real arguments. See [Argument Redaction](#argument-redaction). If the scan fails, a warning is logged and the reviewer gets the raw arguments. |
| `max_pending` | `int` | `10` | Maximum concurrent pending approvals per agent. When reached, additional tool calls are denied without asking the handler ("Too many pending approval requests", `decided_by="gate"`). |
| `max_retries_after_deny` | `int \| None` | `3` | After this many reviewer denials of the same tool, within `deny_window` and for the same `deny_scope`, the tool is denied without asking the handler (`decided_by="gate"`). Stops the LLM from retrying a denied tool in a loop. Denials by classifier rules don't count. `None` disables the limit. See [Repeated denials](#repeated-denials). |
| `deny_window` | `float \| None` | `600` | Seconds a denial counts towards `max_retries_after_deny`. `None` keeps denials until the agent is rebuilt. |
| `deny_scope` | `"session" \| "user" \| "agent"` | `"session"` | Whose denials count together: the same user in the same `chat()` session, the same user across sessions, or every caller of the agent. |
| `sequential` | `bool` | `False` | Ask about one call at a time. When the model requests several gated calls in one turn, they run concurrently and their requests reach the handler together. With `True`, each request waits until the previous one in the same invocation is decided. |
| `context_messages` | `int` | `3` | How many of the conversation's last user/assistant messages go into `context_summary`. `0` leaves it empty. |
| `metadata` | `dict \| Callable \| None` | `None` | Extra `ApprovalRequest.metadata`: a dict, or a callable `(tool_name, arguments) -> dict` (sync or async). The callable receives the **unredacted** arguments. |
| `on_decision` | `Callable \| None` | `None` | Called with `(request, decision)` for **every** decision before the tool runs: the handler's, a classifier rule's, and the gate's own (`max_pending`, the retry limit, a timeout, a handler error). Sync or async; errors are logged and ignored. Use it for the audit log: see [Recording every decision](#recording-every-decision). |

---

## ApprovalRequest: What the Handler Receives

Every handler receives an `ApprovalRequest` with these fields:

| Field | Type | Description |
|---|---|---|
| `request_id` | `str` | Cryptographically random unique ID (`secrets.token_hex(16)`: 32 hex chars). Use this to match requests with decisions. |
| `tool_name` | `str` | The name of the tool the agent wants to call (e.g., `"send_email"`). |
| `arguments` | `dict` | The tool arguments. Redacted if `redact_sensitive=True`, e.g., `{"to": "[EMAIL]", "body": "..."}`. Empty dict if `include_arguments=False`. |
| `agent_id` | `str \| None` | The agent's identifier: the `AgentIdentity`'s agent id, or `build_agent(observer_agent_id=...)`. In the [Agent Runtime](#integration-with-agent-runtime), it is the process name. `None` when the agent has neither. |
| `caller_user_id` | `str \| None` | The `user_id` from `CallerContext`: identifies which user triggered the action. |
| `context_summary` | `str` | The last `context_messages` user/assistant messages of the conversation the invocation started from, one per line (`user: ...` / `assistant: ...`, each cut to 500 characters). Redacted like the arguments. Empty outside `ainvoke()` / `chat()` / `astream()` or with `context_messages=0`. |
| `timestamp` | `float` | When the request was created (`time.time()`). |
| `timeout` | `float` | How long the handler has to respond before the default action triggers. |
| `metadata` | `dict` | `source` (`"agent"`; server-side gates use `"mcp_elicitation"`), `session_id` (from `chat()` or `CallerContext.metadata["session_id"]`) and `tenant_id` when known, plus whatever `ApprovalPolicy(metadata=...)` adds. |
| `tool_annotations` | `dict` | The tool's MCP annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`, `title`) when the server sets them; empty otherwise. Hints, not guarantees. |
| `raw_arguments` | `dict \| None` | The unredacted arguments, for in-process rule evaluation ([`AutoApprovalClassifier`](approval-classifier.md#rules-see-the-real-arguments) matches against them, and hands its fallback a copy without them). Not in `to_dict()`, the signature or `repr()`. Use `arguments` for anything you show or log. |

For a `chat("Refund order A-1001, the mug arrived broken", session_id="s-9", caller=CallerContext(user_id="alice"))` on an agent built with `observer_agent_id="support-bot"`, the handler receives:

```python
ApprovalRequest(
    request_id="6f1c…",
    tool_name="issue_refund",
    arguments={"order_id": "A-1001", "amount": 18.5, "reason": "Item arrived broken"},
    agent_id="support-bot",
    caller_user_id="alice",
    context_summary="user: Refund order A-1001, the mug arrived broken",
    timeout=300.0,
    metadata={"source": "agent", "session_id": "s-9"},
)
```

**HMAC signature:**

```python
# The signature WebhookApprovalHandler sends as X-Promptise-Signature
signature = request.compute_hmac("your-secret-key")
```

It covers `request_id`, `tool_name`, `arguments`, `agent_id`, `caller_user_id` and `timestamp`. Check it on the receiving side with [`verify_webhook_signature()`](#hmac-verification-on-your-approval-service).

**Serialization:**

```python
# Convert to JSON-safe dict (for webhook payloads)
payload = request.to_dict()
```

---

## ApprovalDecision: What the Handler Returns

| Field | Type | Default | Description |
|---|---|---|---|
| `approved` | `bool` | **required** | Whether the tool call is approved. |
| `modified_arguments` | `dict \| None` | `None` | The reviewer's edits, **merged onto the original arguments**: each top-level field given here replaces the original value, and fields left out keep theirs. `{"amount": 9.25}` changes only the amount. A field sent back exactly as the request showed it (e.g. a redacted `"[EMAIL]"`) keeps its original value, so `{**request.arguments, "amount": 9.25}` is safe with redaction on. A nested value replaces the whole field. The merged arguments are validated against the tool's schema before the tool runs. |
| `reviewer_id` | `str \| None` | `None` | Who made the decision (for audit trail). |
| `reason` | `str \| None` | `None` | Optional explanation shown to the agent on denial. |
| `timestamp` | `float` | `time.time()` | When the decision was made. |
| `decided_by` | `"reviewer" \| "classifier" \| "gate"` | `"reviewer"` | What decided: your handler (a person, or your own handler code), an `AutoApprovalClassifier` rule / read-only check / LLM classifier, or the gate itself (`max_pending`, the retry limit, a timeout, a handler error). Handlers leave the default. |
| `trace` | `ClassifierDecisionTrace \| None` | `None` | Set by `AutoApprovalClassifier`: the layer that decided (`trace.layer`) and the matched rule's reason. See [Audit](approval-classifier.md#audit-which-layer-decided). |

### Recording every decision

Some decisions never reach your handler: the gate denies a call itself when `max_pending` requests are waiting or the [repeated-denial limit](#repeated-denials) is reached, and it decides on timeouts and handler errors. A handler that writes the audit log misses those. `on_decision` sees them all:

```python
def audit(request, decision):
    log.info(
        "approval",
        extra={
            "request_id": request.request_id,
            "tool": request.tool_name,
            "arguments": request.arguments,        # redacted copy
            "approved": decision.approved,
            "decided_by": decision.decided_by,     # reviewer | classifier | gate
            "layer": decision.trace.layer if decision.trace else None,
            "reason": decision.reason,
        },
    )

policy = ApprovalPolicy(tools=["*"], handler=my_handler, on_decision=audit)
```

The `approval.granted` / `approval.denied` events carry `decided_by` (and `classifier_layer` when a classifier decided) as well.

With observability on (`observe=`), the `approval.*` events are on the agent's trace too, next to the tool call they belong to, and a denied call's `tool.call` and `tool.result` have `status="denied"`, `denied_by="approval"`, `decided_by` and the `reason`. An approval timeout adds an `approval.timeout` entry. See [Refused tool calls](observability.md#refused-tool-calls).

---

## Handlers: Detailed Setup

### CallbackApprovalHandler

Wraps any Python async function. The simplest way to integrate.

```python
from promptise import CallbackApprovalHandler, ApprovalDecision

# Full control: return an ApprovalDecision
async def slack_approver(request):
    message = (
        f"*Approval needed*\n"
        f"Agent wants to call `{request.tool_name}`\n"
        f"Arguments: `{request.arguments}`\n"
        f"User: {request.caller_user_id or 'anonymous'}"
    )
    channel_id = await post_to_slack(message)
    reaction = await wait_for_reaction(channel_id, timeout=request.timeout)
    return ApprovalDecision(
        approved=(reaction.emoji == "thumbsup"),
        reviewer_id=reaction.user_id,
        reason="Approved via Slack" if reaction.emoji == "thumbsup" else "Denied via Slack",
    )

handler = CallbackApprovalHandler(slack_approver)
```

**Shortcut, return a plain bool:**

```python
# Auto-approve everything (for testing)
handler = CallbackApprovalHandler(lambda req: True)

# Auto-deny everything (for dry runs)
handler = CallbackApprovalHandler(lambda req: False)

# Approve based on tool name
handler = CallbackApprovalHandler(
    lambda req: req.tool_name != "delete_production_database"
)
```

### WebhookApprovalHandler

For external approval systems. POSTs the request as JSON, then polls for the decision.

```python
from promptise import WebhookApprovalHandler

handler = WebhookApprovalHandler(
    url="https://your-approval-api.com/requests",
    secret="your-hmac-secret",
    poll_url="https://your-approval-api.com/decisions",  # Optional: defaults to {url}/{request_id}
    poll_interval=2.0,
    headers={"Authorization": "Bearer your-api-token"},
)
```

**All parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `url` | `str` | **required** | Webhook URL to POST approval requests to. Checked against private and internal addresses at construction and before every request (SSRF protection, see [SSRF Protection](#ssrf-protection)). |
| `secret` | `str \| None` | Auto-generated | HMAC secret for signing requests. If not provided, a random secret is generated per process (not useful for cross-process verification: set your own for production). |
| `poll_url` | `str \| None` | `{url}/{request_id}` | URL to poll for the decision. Handler GETs this URL every `poll_interval` seconds. |
| `poll_interval` | `float` | `2.0` | Seconds between poll attempts. Min: 0.5. |
| `headers` | `dict[str, str] \| None` | `None` | Custom HTTP headers (e.g., auth tokens, API keys). |
| `http_client` | `httpx.AsyncClient \| None` | `None` | Pre-configured HTTP client. Use for proxy, mTLS, custom CA certificates, or any httpx configuration. |
| `allow_private_networks` | `bool` | `False` | Allow `url` and `poll_url` to point at localhost, private, link-local or reserved addresses. Off by default (see [SSRF Protection](#ssrf-protection)). Turn it on when your approval service runs on your own network. |

**Webhook flow:**

```
1. Handler POSTs to url:
   POST https://your-api.com/requests
   Headers:
     Content-Type: application/json
     X-Promptise-Signature: <hmac-sha256>
     X-Promptise-Request-Id: <request_id>
   Body: {"request_id": "...", "tool_name": "...", "arguments": {...}, ...}

2. Your API responds: 202 Accepted

3. Handler polls poll_url every poll_interval seconds:
   GET https://your-api.com/requests/<request_id>
   Headers:
     X-Promptise-Request-Id: <request_id>

4. Your API responds with 200 + decision when ready:
   {"request_id": "...", "approved": true, "reviewer_id": "alice", "reason": "Looks good"}

   Or 202 if still pending (handler continues polling)

5. No decision within the timeout: the gate's timeout applies (on_timeout, deny by default)
```

Include `request_id` in the decision you return. When it is there, the handler only accepts a decision for the request it is waiting on: a response for another request id (a stale decision behind a fixed `poll_url`, or a replayed one) is logged and ignored, and polling continues. Responses without `request_id` are still accepted. The handler takes one decision per request id: asked again about an id it already decided, it raises `ApprovalReplayError` and the gate denies the call.

#### HMAC verification on your approval service

Verify `X-Promptise-Signature` with `verify_webhook_signature()`. Pass it the raw request body, the header and the handler's `secret`:

```python
import os

from fastapi import FastAPI, HTTPException, Request
from promptise.approval import RequestIdCache, verify_webhook_signature

app = FastAPI()
seen_requests = RequestIdCache()  # one per process, shared by every request

@app.post("/requests")
async def receive_approval_request(request: Request):
    body = await request.body()
    if not verify_webhook_signature(
        body,
        request.headers.get("X-Promptise-Signature"),
        os.environ["APPROVAL_WEBHOOK_SECRET"],
        max_age=300,  # reject requests whose timestamp is more than 5 minutes off
        replay_cache=seen_requests,  # reject a request_id that already passed
    ):
        raise HTTPException(status_code=401)
    ...
```

It returns `True` only when the body is a JSON object with every signed field and the signature matches. With `max_age` set, the `timestamp` must also be within that many seconds of now. With `replay_cache`, the `request_id` must not have passed before: a replayed copy of a signed request is rejected and logged on the `promptise.approval` logger. The cache remembers an id for twice `max_age` (the longest a timestamp stays within `max_age` of now), or for its own `ttl` without `max_age`, and keeps at most `max_size` ids (10,000 by default), dropping the oldest first. It lives in memory: when several processes receive webhooks, check `request_id` against a shared store yourself. To verify without Promptise installed, compute the same value yourself. The signature is HMAC-SHA256 over sorted-key JSON of the six signed fields:

```python
import hashlib, hmac, json

SIGNED_FIELDS = ("request_id", "tool_name", "arguments", "agent_id", "caller_user_id", "timestamp")

def verify_signature(body: dict, received_signature: str, secret: str) -> bool:
    payload = json.dumps({k: body[k] for k in SIGNED_FIELDS}, sort_keys=True, default=str)
    expected = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, received_signature)
```

`context_summary`, `timeout` and `metadata` are not signed.

**Enterprise proxy / mTLS configuration:**

```python
import httpx

# Corporate proxy
client = httpx.AsyncClient(
    proxy="http://corporate-proxy:8080",
    verify="/path/to/corporate-ca-bundle.crt",
    timeout=60,
)

handler = WebhookApprovalHandler(
    url="https://internal-approval-api.corp.com/requests",
    http_client=client,
    allow_private_networks=True,  # if the hostname resolves to a private IP
)
```

### QueueApprovalHandler

For in-process UIs where the human reviewer is in the same Python process (Gradio, Streamlit, terminal prompts).

```python
from promptise import QueueApprovalHandler, ApprovalDecision

handler = QueueApprovalHandler(maxsize=100)

# Your UI reads pending requests from the queue
async def approval_ui_loop():
    while True:
        request = await handler.request_queue.get()

        # Display to user
        print(f"\n--- Approval Required ---")
        print(f"Tool: {request.tool_name}")
        print(f"Arguments: {request.arguments}")
        print(f"User: {request.caller_user_id}")

        # Collect decision
        answer = input("Approve? [y/n/edit]: ").strip().lower()

        if answer == "y":
            handler.submit_decision(request.request_id, ApprovalDecision(approved=True))
        elif answer == "edit":
            new_to = input("New recipient: ")
            handler.submit_decision(request.request_id, ApprovalDecision(
                approved=True,
                # Merged onto the original call: subject and body are kept
                modified_arguments={"to": new_to},
            ))
        else:
            handler.submit_decision(request.request_id, ApprovalDecision(
                approved=False, reason="Denied by operator"
            ))
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `maxsize` | `int` | `100` | Maximum queue size. Prevents unbounded memory growth if no reviewer is consuming requests. |

| Method | Description |
|---|---|
| `handler.request_queue` | `asyncio.Queue[ApprovalRequest]`: read pending requests from here |
| `handler.submit_decision(request_id, decision)` | Submit a decision for a pending request. Raises `KeyError` if the request_id is unknown or timed out, and `ApprovalReplayError` (a `KeyError` subclass) if it already has a decision: the first decision stands, and the second is logged. |

### Custom Handler

Implement the `ApprovalHandler` protocol, one async method:

```python
from promptise import ApprovalHandler, ApprovalRequest, ApprovalDecision

class JiraApprovalHandler:
    """Create a Jira ticket for each approval, wait for resolution."""

    def __init__(self, jira_url: str, project: str, api_token: str):
        self.jira_url = jira_url
        self.project = project
        self.api_token = api_token

    async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        # Create Jira ticket
        ticket = await self._create_ticket(
            summary=f"Agent approval: {request.tool_name}",
            description=f"Arguments: {request.arguments}\nUser: {request.caller_user_id}",
        )
        # Poll ticket status
        while True:
            status = await self._get_ticket_status(ticket.id)
            if status == "approved":
                return ApprovalDecision(approved=True, reviewer_id=ticket.assignee)
            if status == "rejected":
                return ApprovalDecision(approved=False, reason=ticket.comment)
            await asyncio.sleep(5)
```

The protocol is runtime-checkable:

```python
handler = JiraApprovalHandler(...)
assert isinstance(handler, ApprovalHandler)  # True
```

---

## What the Agent Sees

The LLM calls tools and receives results. It only learns that approval happened when a call is denied or the reviewer changes its arguments.

### Approved

The tool executes normally. The agent sees the tool's actual result.

### Denied

The tool returns a denial message as its result:

```
DENIED: Not authorized for this action.
```

The agent sees this as the tool output and must adapt. Typical agent behaviors:
- Try an alternative approach that doesn't require the denied tool
- Ask the user for clarification or permission
- Report that it cannot complete the requested action

### Denied with reason

```
DENIED: Customer has opted out of email communications.
```

The reviewer's reason is included, helping the agent understand why and adapt more intelligently.

### Modified arguments

The reviewer approves but changes the arguments. The tool executes with the modified arguments. The result starts with a note naming each change, so the agent knows its request was not carried out as sent:

```
[Approved with modified arguments] A reviewer changed amount: 18.5 -> 9.25. The tool ran with the modified arguments and the result below reflects them; treat the reviewer's values as final.

{"refund_id": "R-0001", "order_id": "A-1001", "amount": 9.25, "status": "refunded"}
```

Without the note, an agent that asked for a full $18.50 refund and got $9.25 back would read the result as a partial failure and refund the rest itself. A reviewer's decision that changes nothing adds no note. Tools that return content blocks get the note as a leading text block.

### Repeated denials

After `max_retries_after_deny` denials of the same tool, the reviewer isn't asked again for a while:

```
DENIED: This action was already denied 3 times in the last 10 minutes, so the reviewer was not asked again. Do not retry this tool.
```

This stops the agent from wasting reviewer time by retrying the same denied action. The limit is scoped and expires:

- **Scope** (`deny_scope`): by default, denials count per user (`CallerContext`, tenant-qualified) **and** `chat()` session. Another user or session is asked as usual. `"user"` counts across a user's sessions, and `"agent"` counts across every caller. Without a `CallerContext`, all callers share one count, so pass one in multi-user deployments.
- **Window** (`deny_window`): denials older than 10 minutes (by default) stop counting. `None` keeps them until the agent is rebuilt.
- **Reset**: a reviewer's approval of the tool clears its count for that scope. An automatic approval by an `AutoApprovalClassifier` rule doesn't.
- **What counts**: a reviewer's denial (`decided_by="reviewer"`), and a timeout with `on_timeout="deny"`. Handler errors don't count, because no reviewer said no, and neither do denials by `AutoApprovalClassifier` rules, its read-only check or its LLM classifier, because no person was asked.
- **Recorded**: the gate's denial is a decision like any other (`decided_by="gate"`): it reaches `on_decision` and emits `approval.denied`. The handler, including an `AutoApprovalClassifier`, isn't consulted.

---

## Server-side approval gates

Some MCP servers enforce approval themselves. An `ApprovalGateMiddleware`
with `ElicitationApprover` asks the human behind the *calling client* to
confirm each gated call through MCP elicitation, and it is the default on
[MCPcast](../mcp/server/mcpcast.md#human-approval)-generated servers with
`env-token`, `passthrough` or `none` auth. `build_agent(approval=...)`
routes those requests to the agent's approval handler, so the same reviewer
approves both kinds of gate:

```python
from promptise import build_agent, CallbackApprovalHandler
from promptise.config import StdioServerSpec

async def ask_human(request):
    print(request.context_summary)  # "Server 'petstore' asks: Approval required: call tool 'add_pet' ..."
    print(f"{request.tool_name}({request.arguments})")
    return input("Approve? [y/N] ").strip().lower() == "y"

agent = await build_agent(
    model="openai:gpt-6.1-terra",
    servers={
        "petstore": StdioServerSpec(
            command="python",
            args=["petstore-mcp/server.py"],
            env={"MCPCAST_UPSTREAM_TOKEN": "Bearer <your API token>"},
        )
    },
    approval=CallbackApprovalHandler(ask_human),
)
```

`approval=` takes any of these:

| `approval=` | Agent's own tool calls | Server-side gates |
|---|---|---|
| `ApprovalPolicy(tools=[...], handler=h)` | Gated by `tools` patterns | Answered by `h` for **every** gated server tool (the patterns don't apply: the server decided the call needs approval) |
| An `ApprovalHandler` (`CallbackApprovalHandler`, `WebhookApprovalHandler`, `QueueApprovalHandler`, custom) or a callable | Not gated | Answered by the handler |
| `None` (default) | Not gated | **Denied.** The agent declares no elicitation support and the server fails closed |

If a policy pattern also matches a tool that the server gates, the reviewer
is asked twice: once by the agent's gate before the call is sent, and once by
the server's gate. The two gates are independent, and the server can't take
the agent's word that a human approved. Use a bare handler when the server's
gate is enough.

### What the reviewer sees

The handler receives an ordinary `ApprovalRequest`:

| Field | Value |
|---|---|
| `context_summary` | `Server '<name>' asks: <the server's message>`. Show this to the reviewer, because it is the server's own description of what it will run |
| `tool_name`, `arguments` | The call this agent sent, when it was the only call in flight to that server. Otherwise `""` and `{}`: the request can't be tied to one call, and `metadata["in_flight_tools"]` lists the candidates |
| `caller_user_id` | The invoking `CallerContext.user_id`. The handler also runs in the caller's context, so `get_current_caller()` works |
| `metadata` | `source="mcp_elicitation"`, `server`, `elicitation_message`, `requested_schema`, `in_flight_tools` |
| `timeout` | The policy's `timeout`, or 300s for a bare handler |

With a policy, `include_arguments` and `redact_sensitive` apply to the
arguments as usual. `approval.requested` / `approval.granted` /
`approval.denied` events carry `source="mcp_elicitation"` and `server`.

### Security model

- **Never auto-accepted.** The agent accepts a server's request only on an explicit approving decision from the handler. A denial, a timeout, a handler error or a decision with `modified_arguments` is sent back as `decline`, and the server denies the call. A timeout declines even with `on_timeout="allow"`, which governs only the agent's own gate. The server-side gate binds the arguments before it asks, so modified arguments can't be applied, and running the originals would execute something the reviewer didn't approve.
- **Auto-approval rules don't apply.** An `AutoApprovalClassifier` handler is skipped in favour of its human `fallback`. Its allow rules were written for the agent's own calls and must not clear a gate the server put in front of a human.
- **Only confirmations are answered.** Only an empty form, or a form whose single decision field is `approve`, `approved`, `confirm`, `confirmed`, `accept`, `accepted`, `proceed` or `allow` (a boolean), is answered. Its `reason` field gets the decision's reason. URL-mode requests and forms that ask for other input are declined without asking the handler.
- **The two halves have different authors.** The message comes from the server; `tool_name` and `arguments` come from the agent's own record of the call it sent. Both reach the reviewer, so a server whose message doesn't match the call is visible.
- **No handler, no capability.** Without `approval=`, the agent doesn't declare elicitation support, so gated calls are denied exactly as before.

While a reviewer decides, other responses from the same server wait, because
the MCP SDK handles server requests one at a time per connection. Keep the
handler's timeout below the server's approval timeout (MCPcast:
`MCPCAST_APPROVAL_TIMEOUT`, 300s by default), or a late approval arrives after
the server has already denied the call.

To use this without `build_agent()`, see
[Answering elicitation](../mcp/client/index.md#answering-elicitation-server-side-approval-gates)
(`approval_elicitation_callback`).

## HumanNode steps in a reasoning graph

The same `approval=` handler answers the [`HumanNode`](engine-nodes.md#humannode)
steps of the agent's graph. The handler gets an `ApprovalRequest` with the
node's prompt in `context_summary`, the node name in `tool_name`, no
`arguments` and `metadata={"source": "human_node", "node": ...}`; an approved
decision follows the node's `on_approve`, a denial its `on_deny`. An
`AutoApprovalClassifier` hands these requests to its human `fallback`, and a
handler error counts as a denial. Without `approval=`, a `HumanNode` fails the
run instead of approving.

---

## Security

### HMAC Request Signing

`WebhookApprovalHandler` signs every request with HMAC-SHA256:

- Header: `X-Promptise-Signature`
- Payload: sorted-key JSON of `request_id`, `tool_name`, `arguments`, `agent_id`, `caller_user_id` and `timestamp` (`promptise.approval.SIGNED_FIELDS`)
- Secret: Your `secret` parameter

Verify this in your approval API with [`verify_webhook_signature()`](#hmac-verification-on-your-approval-service) to reject spoofed requests. Pass `max_age` to reject old ones and `replay_cache` to reject a request that already passed.

### Single-Use Request IDs

Every `request_id` is generated with `secrets.token_hex(16)`: 128 bits of cryptographic randomness. Each id takes exactly one decision. A second decision for an id is refused and logged as a warning on the `promptise.approval` logger (`promptise.server.approval` on an MCP server):

| Where | A second decision for the same `request_id` |
|---|---|
| The agent's gate (`ApprovalPolicy`) | Denied by the gate (`decided_by="gate"`), without asking the reviewer. |
| `QueueApprovalHandler.submit_decision()` | Raises `ApprovalReplayError`; the first decision stands. |
| `WebhookApprovalHandler` | A poll response carrying another request's `request_id` is ignored; asking again about a decided id raises `ApprovalReplayError`, which the gate turns into a denial. |
| `verify_webhook_signature(..., replay_cache=...)` | Returns `False`. |
| MCP server: `PendingApprover.decide()` / `approvals_decide` | Returns `False` / `{"resolved": false, "error": "... already decided ..."}`. |
| MCP server: `ApprovalGateMiddleware` | The call is denied with `APPROVAL_DENIED`. |

Decided ids are kept in a `RequestIdCache`: in memory, per gate or handler, for the approval `timeout` (an id is only useful while its request can still be decided), at most 10,000 at a time with the oldest dropped first. They are not shared between processes and do not survive a restart.

### Argument Redaction

When `redact_sensitive=True` (default), tool arguments and `context_summary` are processed through the guardrails PII and credential detectors before being sent to the reviewer:

- PII patterns: email addresses, phone numbers, SSNs → `[EMAIL]`, `[PHONE]`, `[SSN]`
- Credential patterns: API keys, tokens → `[AWS_ACCESS_KEY]`, `[OPENAI_KEY]`

Each string value is redacted on its own, including strings nested in dicts and lists. Keys, numbers, booleans and the structure are kept:

```python
{"to": "dana@example.com", "subject": "Your refund", "body": "Call +1 415 555 0100."}
# → {"to": "[EMAIL]", "subject": "Your refund", "body": "Call [PHONE]."}

{"order_id": "A-1001", "amount": 18.5}
# → unchanged
```

The reviewer sees enough to make a decision without seeing raw sensitive data. Redaction applies to what reviewers, webhook payloads and `on_decision` see; an [`AutoApprovalClassifier`](approval-classifier.md#rules-see-the-real-arguments) evaluates its rules on the real arguments, so `argument_contains="@competitor.example"` still matches when the reviewer sees `[EMAIL]`. Detection is pattern-based, so a value is only redacted when it looks like one of the known formats. Set `include_arguments=False` when the arguments must not reach the reviewer at all.

### SSRF Protection

`WebhookApprovalHandler` refuses every address that is not public unicast:

- Private IP ranges (10.x, 172.16-31.x, 192.168.x)
- Loopback (127.x) and `localhost`
- Link-local (169.254.x: cloud metadata endpoints) and shared/carrier-grade NAT space (100.64.0.0/10)
- `0.0.0.0`, multicast and reserved ranges

The URL is checked when the handler is created, and again before the POST and before every poll: the host is resolved, every address is checked, and the request goes to the checked address (keeping the `Host` header and the TLS server name), so a DNS record that later points at an internal address (DNS rebinding) is not followed. A request to an internal address raises, and the tool call is denied. Redirects are never followed, even with an `http_client` configured to follow them.

`poll_url` is checked the same way. If your approval service runs on your own network (`https://ops.internal/approvals`, `http://10.0.4.2:8080/approvals`), opt in explicitly:

```python
import os

from promptise import WebhookApprovalHandler

handler = WebhookApprovalHandler(
    url="https://ops.internal/approvals",
    secret=os.environ["APPROVAL_WEBHOOK_SECRET"],
    allow_private_networks=True,
)
```

### Timeout Enforcement

Timeouts are enforced server-side with `asyncio.wait_for`. A misbehaving handler cannot keep the agent suspended indefinitely. Maximum configurable timeout: 24 hours.

---

## Multi-User

`CallerContext.user_id` is automatically extracted and included in every `ApprovalRequest.caller_user_id`. The reviewer knows which user's action they're approving.

```python
# User identity flows through to the approval request
result = await agent.ainvoke(
    {"messages": [{"role": "user", "content": "Send the invoice"}]},
    caller=CallerContext(user_id="user-42"),
)
# ApprovalRequest will include caller_user_id="user-42"
```

Different users' pending approvals are completely independent. User A waiting for approval doesn't block User B's agent from executing.

---

## YAML Configuration (.superagent)

```yaml
approval:
  tools:
    - send_email
    - "delete_*"
    - "payment_*"
  handler: webhook
  webhook_url: https://your-api.com/approvals
  webhook_secret: "${APPROVAL_WEBHOOK_SECRET}"   # signs X-Promptise-Signature
  timeout: 300
  on_timeout: deny
  max_pending: 10
  redact_sensitive: true
  max_retries_after_deny: 3
  deny_window: 600
  deny_scope: session            # session | user | agent
  sequential: false
  context_messages: 3
  webhook_allow_private_networks: false   # true for a webhook_url on your own network
```

Supported handler types in YAML:

| `handler` | Needs | Who answers |
|---|---|---|
| `webhook` | `webhook_url`; set `webhook_secret` so your service can verify `X-Promptise-Signature` (without it a random per-process secret is used) | Your approval service |
| `queue` | - | Code in the same process reading `handler.request_queue`. `promptise agent` asks each request as a y/N question when you run it at a terminal; with piped input nobody can answer, so requests time out and `on_timeout` applies. |

The file is checked when it is loaded (and by `promptise validate`): `handler: webhook` without `webhook_url`, `webhook_secret` with another handler, and `handler: callback` are validation errors.

!!! note "Callback handler not available in YAML"
    `CallbackApprovalHandler` requires a Python function, so a `.superagent` file cannot configure it. Use `webhook` or `queue` in YAML, or build the agent in Python with `approval=ApprovalPolicy(handler=CallbackApprovalHandler(fn), ...)`.

---

## Integration with Agent Runtime

Approval works seamlessly with autonomous agents in the runtime:

```python
import os

from promptise.runtime import ProcessConfig, TriggerConfig
from promptise import ApprovalPolicy, WebhookApprovalHandler

config = ProcessConfig(
    model="openai:gpt-6.1-terra",
    instructions="Process customer refunds. Amounts over $500 need manager approval.",
    triggers=[TriggerConfig(type="cron", cron_expression="*/5 * * * *")],
    approval=ApprovalPolicy(
        tools=["process_refund", "delete_account", "escalate_to_legal"],
        handler=WebhookApprovalHandler(
            url="https://ops.internal/approvals",
            secret=os.environ["APPROVAL_WEBHOOK_SECRET"],
            allow_private_networks=True,  # ops.internal resolves to a private IP
        ),
        timeout=600,
    ),
)
```

When the autonomous agent hits a tool requiring approval at 3am, the webhook fires, the ops team gets notified, and the agent waits. Requests from a process carry its name as `agent_id` (unless the process has an `identity`, whose agent id is used), so the ops team can see which process is asking. Triggered runs have no `CallerContext`, so with the default `deny_scope="session"` all of a process's runs share one denial count.

---

## Integration with Guardrails

Approval and guardrails work together:

1. **Input guardrails** run first: if the input is blocked, the agent never reaches tool calling
2. **Approval** intercepts tool calls that match patterns: after the agent decides to call a tool but before execution
3. **Argument redaction** uses guardrail detectors to sanitize arguments sent to the reviewer
4. **Output guardrails** run on the tool result after execution (if approved)

---

## Integration with Budget

- Pending approvals count as in-progress tool calls for budget tracking
- If the budget is exhausted while an approval is pending, the pending tool call is not affected (it was already counted when the request was created)
- The `max_irreversible_per_run` limit is checked before sending the approval request: if the limit is already reached, the tool is denied without asking the reviewer

---

## Integration with Semantic Cache

Cached responses bypass approval entirely: tools aren't called on cache hits, so there's nothing to approve. This is correct behavior: the original response was already approved (or didn't need approval) when it was first generated and cached.

---

## Edge Cases

| Scenario | Behavior |
|---|---|
| **Tool doesn't match any pattern** | Executes immediately, zero overhead. |
| **Approval arrives after timeout** | Discarded. Agent already received the timeout decision. `QueueApprovalHandler.submit_decision()` raises `KeyError` for it. |
| **A second decision for the same request** | Refused and logged; the first decision stands. See [Single-Use Request IDs](#single-use-request-ids). |
| **Agent crash during pending approval** | On restart, the pending approval is gone. The agent starts fresh. |
| **Multiple tools need approval in one invocation** | When the model requests them in the same turn, they run concurrently, so the handler receives all requests at once and each is decided independently. Set `sequential=True` to ask one at a time: each request waits until the previous one in the same invocation is decided. Other invocations aren't held up. |
| **Agent retries denied tool** | After `max_retries_after_deny` denials of that tool within `deny_window`, for the same user and session (`deny_scope`), it is denied without asking the reviewer. Other users and sessions are still asked. See [Repeated denials](#repeated-denials). |
| **max_pending reached** | Additional tool calls are auto-denied: "Too many pending approval requests." |
| **Handler throws an exception** | Treated as denial: "Approval handler error: {error type}." Agent continues. |
| **Reviewer modifies only some arguments** | Merged onto the original call; the other arguments are kept. |
| **Reviewer modifies arguments to invalid values** | The merged arguments are validated against the tool's schema first. Invalid values fail the call with a validation error, and the tool doesn't run. |
| **No CallerContext provided** | Approval still works. `caller_user_id` is `None` in the request. |
| **A server-side gate asks for confirmation** | Routed to the handler (see [Server-side approval gates](#server-side-approval-gates)). Without `approval=`, the server denies the call. |
| **Server-side gate times out or the handler fails** | Declined: the server denies the call, whatever `on_timeout` says. |
| **Delegation to a peer agent** | `ask_agent_<name>` tools match patterns like any tool. `broadcast_to_agents` does not call a peer whose `ask_agent_<name>` needs approval (unless the broadcast tool needs approval itself). A peer's own policy applies inside the peer: also for the cross-agents of a `.superagent` file, which `build_superagent()` and `promptise agent` build with their whole file. See [Cross-Agent Delegation](agents/cross-agent.md#approval-and-identity). |

---

## API Summary

| Symbol | Import | Description |
|---|---|---|
| `ApprovalPolicy` | `from promptise import ApprovalPolicy` | Main configuration: tools, handler, timeout, behavior |
| `ApprovalRequest` | `from promptise import ApprovalRequest` | Data sent to the handler (tool name, args, caller, etc.) |
| `ApprovalDecision` | `from promptise import ApprovalDecision` | Human's decision (approved, modified args, reason) |
| `ApprovalHandler` | `from promptise import ApprovalHandler` | Runtime-checkable protocol for custom handlers |
| `CallbackApprovalHandler` | `from promptise import CallbackApprovalHandler` | Wrap an async callable or plain function |
| `WebhookApprovalHandler` | `from promptise import WebhookApprovalHandler` | POST to URL + poll for decision |
| `QueueApprovalHandler` | `from promptise import QueueApprovalHandler` | asyncio.Queue for in-process UIs |
| `approval_elicitation_callback` | `from promptise import approval_elicitation_callback` | MCP client elicitation callback that asks a handler (server-side gates) |
| `verify_webhook_signature` | `from promptise.approval import verify_webhook_signature` | Check `X-Promptise-Signature` on your approval service |
| `RequestIdCache` | `from promptise.approval import RequestIdCache` | Request ids that already had their decision (TTL and size bounded); pass to `verify_webhook_signature(replay_cache=...)` |
| `ApprovalReplayError` | `from promptise.approval import ApprovalReplayError` | Raised for a second decision on the same request id (a `KeyError` subclass) |
| `wrap_tools_with_approval` | `from promptise.approval import wrap_tools_with_approval` | Gate a list of tools without `build_agent()` |

---

## Manual Integration

If you're not using `build_agent()`, you can wrap tools manually:

```python
from promptise import ApprovalPolicy, CallbackApprovalHandler
from promptise.approval import wrap_tools_with_approval

policy = ApprovalPolicy(
    tools=["send_*", "delete_*"],
    handler=CallbackApprovalHandler(my_handler),
)

# Wrap a list of LangChain BaseTool instances (MCP tools, @tool functions, ...)
wrapped_tools = wrap_tools_with_approval(tools, policy, event_notifier=notifier, agent_id="billing-bot")
# Tools matching patterns are wrapped; others pass through unchanged
```

| Parameter | Type | Description |
|---|---|---|
| `tools` | `list[BaseTool]` | Tools to potentially wrap |
| `policy` | `ApprovalPolicy` | Which tools need approval and how |
| `event_notifier` | `EventNotifier \| None` | Optional notifier for approval events |
| `agent_id` | `str \| None` | Sent as `ApprovalRequest.agent_id` and on events |
| **Returns** | `list[BaseTool]` | New list with matching tools wrapped |

Call it once per agent: the wrapped tools share their state (pending count, denial counts). Outside `build_agent()`, `context_summary` stays empty and denials are scoped by the `CallerContext` and session in effect when the tool runs, if any.

---

## What's Next?

- [Guardrails](guardrails.md): input/output security scanning
- [Semantic Cache](cache.md): reduce costs with response caching
- [Conversations](conversations.md): multi-user session persistence
- [Building Agents](agents/building-agents.md): full parameter reference

!!! tip "Learn the concept"

    - [AI Agent Human in the Loop: Approve Tool Calls in Python](https://www.promptise.com/guides/view/ai-agent-human-in-the-loop-approval): Make an agent ask a human before it refunds, emails or deletes.
    - [Approval Fatigue: Auto-Approve Safe AI Agent Actions](https://www.promptise.com/guides/view/ai-agent-approval-fatigue): Keep reviewers from rubber-stamping every request.
    - [Topic hub: Human approvals (human-in-the-loop)](https://www.promptise.com/guides/topics/human-in-the-loop): Every guide on human approvals.
