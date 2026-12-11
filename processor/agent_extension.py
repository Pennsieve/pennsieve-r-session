"""The notebook's code assistant (processor/agent.py), served by the Jupyter
server, which main.py loads as a server extension.

    GET  /pennsieve-agent   whether there's one: {"available", "model"}
    POST /pennsieve-agent   ask it; the reply is server-sent events:
         {"type": "step", tool, summary, state}   a look or a run, as it goes
         {"type": "run", attempt, of}             Fix and run trying its fix
         {"type": "note", text}                   what the model says between
         {"type": "usage", input_tokens, output_tokens, …}   this request's tokens so far
         {"type": "budget", requestUsd, runUsedUsd, runBudgetUsd, …}   its cost, at the end
         {"type": "budget_exceeded", message, scope, partial}   no AI budget left (instead of a proposal)
         {"type": "proposal", kind, code, answer, summary, placement, outputs, conversationId}
              placement "replace" (the cell's code) or "below" (a new cell after it)
              kind "code" (a cell's code) or "answer" (words, for a question)
         {"type": "error", message}

The server is reachable only through the session sidecar, which checks the
user's session token; so is this. A request names the kernel (the notebook's)
the agent may look in; one request at a time runs per kernel. A fix's
conversation is kept so Fix and run can continue it ({conversationId,
allowRun: true}), and a follow-up too ({conversationId, prompt, cell,
outputs}: the change asked, with the cell as it is now and its last run's
outputs, when it ran since).
"""

import asyncio
import inspect
import json
import logging
import os
import time
import urllib.request
import uuid

from jupyter_server.base.handlers import APIHandler
from jupyter_server.utils import url_path_join
from tornado import web

from processor.agent import (
    Agent,
    continued as continued_with,
    continuation,
    placement_of,
    request_meta,
    AgentError,
    Conversations,
    Execution,
    FIX_AND_RUN,
    WRITING,
    Refused,
    SessionFiles,
    Stopped,
    governor_url,
    MODES,
    parse_request,
    preferred_model,
    request_message,
)

log = logging.getLogger("pennsieve-agent")

PATH = "/pennsieve-agent"
# The model choice is kept a while; a failed look for one, briefly.
MODEL_TTL, NONE_TTL = 600.0, 30.0
# Outputs handed back to the cell, at most (a figure or two).
MAX_OUTPUT_BYTES = 4 * 1024 * 1024


class Models:
    """The model to use: the node's preferred allowed one, from the governor."""

    def __init__(self, base_url):
        self.base_url = base_url
        self.model, self.checked = "", 0.0
        self.lock = asyncio.Lock()

    async def pick(self):
        async with self.lock:
            ttl = MODEL_TTL if self.model else NONE_TTL
            if self.checked and time.monotonic() - self.checked < ttl:
                return self.model
            self.checked = time.monotonic()
            try:
                body = await asyncio.to_thread(self._fetch)
                ids = [m.get("modelId", "") for m in body.get("models", []) if isinstance(m, dict)]
                self.model = preferred_model([i for i in ids if i])
            except Exception as e:  # noqa: BLE001 — no model: no assistant
                log.warning("pennsieve-agent: the governor's models: %s", e)
                self.model = ""
            return self.model

    def _fetch(self):
        with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=15) as resp:
            return json.loads(resp.read() or b"{}")


def run_budget(base_url):
    """The run's spend and budget, as the governor prices them (GET
    /v1/budget, with the step's token the sidecar adds), or None."""
    try:
        with urllib.request.urlopen(f"{base_url}/v1/budget", timeout=10) as resp:
            body = json.loads(resp.read() or b"{}")
        return body if isinstance(body, dict) else None
    except Exception as e:  # noqa: BLE001 — no figures, no harm
        log.info("pennsieve-agent: the run's budget: %s", e)
        return None


def budget_event(before, after):
    """The request's cost (the run's spend after less before: other calls in
    the run may land in between, so it's an estimate) and the run's totals."""
    if not after:
        return None
    used = after.get("executionUsedUsd")
    event = {
        "type": "budget",
        "runUsedUsd": used,
        "runBudgetUsd": after.get("executionBudgetUsd"),
        "periodUsedUsd": after.get("periodUsedUsd"),
        "periodBudgetUsd": after.get("periodBudgetUsd"),
        "period": after.get("budgetPeriod"),
    }
    if before and used is not None and before.get("executionUsedUsd") is not None:
        event["requestUsd"] = round(max(0.0, used - before["executionUsedUsd"]), 6)
    return event


class KernelBridge:
    """Runs code in a live kernel the way the notebook does, and gathers what
    it outputs (nbformat outputs) and its error.

    One connection per kernel, kept open: a new one's iopub subscription
    takes a moment, and output published before it's in place is lost (so
    a fast reply would look empty, or never finish)."""

    def __init__(self, kernel_manager):
        self.km = kernel_manager
        self.client = None

    async def _client(self):
        if self.client is None:
            client = self.km.client()
            client.start_channels()
            # Answers once the kernel replies on both channels.
            if inspect.iscoroutinefunction(client.wait_for_ready):
                await client.wait_for_ready(timeout=30)
            else:
                await asyncio.to_thread(client.wait_for_ready, timeout=30)
            self.client = client
        return self.client

    def close(self):
        if self.client is not None:
            self.client.stop_channels()
            self.client = None

    async def execute(self, code, silent, timeout):
        # Only when the notebook isn't running anything: the agent's code
        # would queue behind the user's cell, and its timeout would interrupt
        # that cell.
        # (The server reports "starting" until a browser connects; only busy
        # means something is running.)
        if getattr(self.km, "execution_state", None) == "busy":
            raise Refused("The notebook is running a cell: propose the cell without looking or running more.")
        try:
            client = await self._client()
        except Exception:  # noqa: BLE001 — try once more with a new connection
            self.close()
            client = await self._client()
        execution = Execution()
        msg_id = client.execute(code, silent=silent, store_history=False, allow_stdin=False, stop_on_error=False)
        deadline = time.monotonic() + timeout
        started = False  # the kernel is running ours (not something else)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                execution.timed_out = True
                # Interrupt only what's ours: never the user's cell.
                if started:
                    await _maybe(self.km.interrupt_kernel())
                break
            try:
                msg = await _receive(client.get_iopub_msg, min(remaining, 5))
            except Exception:  # noqa: BLE001 — queue.Empty: keep waiting
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = msg["msg_type"], msg["content"]
            if kind == "status" and content.get("execution_state") == "busy":
                started = True
            if kind == "status" and content.get("execution_state") == "idle":
                break
            _gather(execution, kind, content)
        if not execution.timed_out and execution.error is None:
            # A silent run's error is only in its reply.
            reply = await _reply(client, msg_id, max(1.0, deadline - time.monotonic()))
            if reply and reply.get("status") == "error":
                execution.error = {k: reply.get(k) for k in ("ename", "evalue", "traceback")}
        if execution.error:
            execution.outputs.append({"output_type": "error", **execution.error})
        return execution


async def _maybe(value):
    return await value if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future) else value


async def _receive(method, timeout):
    """A message from a kernel client's channel: awaited from an async
    client, or, from a blocking one, waited for on a thread, never on the
    server's event loop."""
    if inspect.iscoroutinefunction(method):
        return await method(timeout=timeout)
    return await asyncio.to_thread(method, timeout=timeout)


async def _reply(client, msg_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            msg = await _receive(client.get_shell_msg, min(deadline - time.monotonic(), 5))
        except Exception:  # noqa: BLE001
            continue
        if msg.get("parent_header", {}).get("msg_id") == msg_id:
            return msg["content"]
    return None


def _gather(execution, kind, content):
    if kind == "stream":
        last = execution.outputs[-1] if execution.outputs else None
        if last and last["output_type"] == "stream" and last["name"] == content["name"]:
            last["text"] += content["text"]
        else:
            execution.outputs.append({"output_type": "stream", "name": content["name"], "text": content["text"]})
    elif kind in ("display_data", "execute_result"):
        out = {"output_type": kind, "data": content.get("data", {}), "metadata": content.get("metadata", {})}
        if kind == "execute_result":
            out["execution_count"] = None
        execution.outputs.append(out)
    elif kind == "error":
        execution.error = {k: content.get(k) for k in ("ename", "evalue", "traceback")}


def _language(kernel_name):
    k = (kernel_name or "").strip().lower()
    return "r" if k == "r" or k.startswith("r ") or k == "ir" else "python"


def _fits(outputs):
    return outputs is not None and len(json.dumps(outputs)) <= MAX_OUTPUT_BYTES


class AgentHandler(APIHandler):
    """GET: whether there's an assistant. POST: ask it (see the module)."""

    def initialize(self, state):
        self.state = state

    @web.authenticated
    async def get(self):
        model = await self.state["models"].pick() if self.state["models"] else ""
        budget = budget_event(None, await asyncio.to_thread(run_budget, self.state["base_url"])) if model else None
        # modes: what a POST may ask, so an app newer than this session knows;
        # followUps: a conversation continues with a follow-up, not only Fix and run.
        self.finish(json.dumps({"available": bool(model), "model": model, "budget": budget, "modes": list(MODES), "followUps": True}))

    @web.authenticated
    async def post(self):
        state = self.state
        # JSON only: a cross-site form can't send it.
        if self.request.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            raise web.HTTPError(415, "The request must be JSON (Content-Type: application/json).")
        try:
            req = parse_request(self.request.body)
        except AgentError as e:
            raise web.HTTPError(400, str(e))
        model = await state["models"].pick() if state["models"] else ""
        if not model:
            raise web.HTTPError(503, "This session has no AI assistant.")
        kernel_id = req["kernelId"]
        try:
            km = self.kernel_manager.get_kernel(kernel_id)
        except KeyError:
            raise web.HTTPError(404, "No such kernel in this session.")
        lock = state["locks"].setdefault(kernel_id, asyncio.Lock())
        if lock.locked():
            raise web.HTTPError(409, "The assistant is already working in this notebook.")

        async with lock:
            self.set_header("Content-Type", "text/event-stream")
            self.set_header("Cache-Control", "no-cache")
            allow_run = bool(req.get("allowRun"))
            conversation_id = req.get("conversationId") or ""
            continued = 0
            meta = request_meta(req, allow_run, _language(req.get("kernel")))
            if conversation_id:
                stored = state["conversations"].get(conversation_id, kernel_id)
                if stored is None:
                    self._send({"type": "error", "code": "conversation_ended", "message": "That conversation has ended (it's kept for 30 minutes and a few follow-ups): start over with a new request."})
                    return self.finish()
                messages, continued, kept = stored
                # The stored turns may end with the last calls' finish note
                # ("This is your last model call…"): left as it was sent, so
                # the cached prefix stays the same; this new turn follows it.
                meta, turn = continuation(req, allow_run, kept)
                messages = continued_with(messages, turn)
                continued += 1
            else:
                conversation_id = uuid.uuid4().hex
                messages = None  # the first message, made below
            bridge = state["bridges"].get(kernel_id)
            if bridge is None or bridge.km is not km:
                bridge = state["bridges"][kernel_id] = KernelBridge(km)
            agent = Agent(
                client=state["client"],
                model=model,
                kernel=bridge,
                files=state["files"],
                language=meta["language"],
                kernel_name=meta["kernel"],
                emit=self._send,
                limits=FIX_AND_RUN if allow_run else WRITING,
            )
            before = await asyncio.to_thread(run_budget, state["base_url"])
            # No budget left: say so at once, without a call the governor
            # would refuse.
            used_up = budget_used_up(before)
            if used_up:
                self._send({"type": "budget_exceeded", "message": budget_words(used_up, partial=False, runs=0), "scope": used_up["scope"], "partial": False})
                event = budget_event(before, before)
                if event:
                    self._send(event)
                return self.finish()
            try:
                if messages is None:
                    # The asked-about file's first lines, and the kernel's
                    # variables, go in the first message: round trips fewer
                    # than asking for them.
                    preview = None
                    if req.get("file"):
                        try:
                            preview = await asyncio.to_thread(state["files"].read, req["file"], 15, 4096)
                        except Exception:  # noqa: BLE001 — not on the disk (a stack: its note says how), or not readable
                            preview = None
                    variables, values, tables = await agent.kernel_context()
                    messages = [{"role": "user", "content": request_message(req, preview, variables, values, tables)}]
                proposal = await agent.run(messages, allow_run=allow_run, answers=meta["answers"], offer_run=meta["offer_run"])
                # An answer in words goes nowhere: its conversation keeps no placement.
                proposal.placement = "" if proposal.answer else placement_of(proposal.placement, req, continued, meta.get("placement"))
                state["conversations"].put(conversation_id, kernel_id, messages, continued, {**meta, "placement": proposal.placement})
                self._send(
                    {
                        "type": "proposal",
                        "kind": "answer" if proposal.answer else "code",
                        "answer": proposal.answer,
                        "code": proposal.code,
                        "summary": proposal.summary,
                        "placement": proposal.placement,
                        "outputs": proposal.outputs if _fits(proposal.outputs) else None,
                        "conversationId": conversation_id,
                    }
                )
            except Stopped:
                log.info("pennsieve-agent: the browser went away; stopped")
                return
            except AgentError as e:
                self._send({"type": "error", "message": str(e)})
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — the governor's refusal or an outage, in words
                log.warning("pennsieve-agent: %s", e)
                refused = budget_refusal(e)
                if refused:
                    # Ran out partway: what was done so far is said, not lost silently.
                    partial = bool(agent.usage["output_tokens"]) or agent.runs > 0
                    self._send({"type": "budget_exceeded", "message": budget_words(refused, partial=partial, runs=agent.runs), "scope": refused["scope"], "partial": partial})
                else:
                    self._send({"type": "error", "message": _governor_message(e)})
            event = budget_event(before, await asyncio.to_thread(run_budget, state["base_url"]))
            if event:
                self._send(event)
            self.finish()

    def on_connection_close(self):
        self.closed = True

    def _send(self, event):
        # The browser gone (Stop, the page closed): the request ends.
        stream = self.request.connection.stream
        if getattr(self, "closed", False) or (stream and stream.closed()):
            raise Stopped()
        self.write(f"data: {json.dumps(event)}\n\n")
        self.flush()


# ---------------------------------------------------------------- budget ---

PERIOD_WORDS = {"daily": ("today", "tomorrow"), "weekly": ("this week", "next week"), "monthly": ("this month", "next month")}


def budget_used_up(budget):
    """{scope, period, limit} when the governor's figures (GET /v1/budget)
    leave nothing to spend: the run's budget or the node's for the period;
    else None."""
    if not budget:
        return None
    if budget.get("executionBudgetUsd") and (budget.get("executionUsedUsd") or 0) >= budget["executionBudgetUsd"]:
        return {"scope": "run", "limit": budget["executionBudgetUsd"], "period": budget.get("budgetPeriod")}
    if budget.get("periodBudgetUsd") and (budget.get("periodUsedUsd") or 0) >= budget["periodBudgetUsd"]:
        return {"scope": "node", "limit": budget["periodBudgetUsd"], "period": budget.get("budgetPeriod")}
    return None


def budget_refusal(e):
    """{scope, period, limit} when e is the governor refusing a call for its
    budget (402 budget_exceeded, its own flat error shape), else None."""
    body = getattr(e, "body", None)
    if getattr(e, "status_code", None) != 402 or not isinstance(body, dict) or body.get("error") != "budget_exceeded":
        return None
    info = body.get("budgetRemaining") or {}
    message = str(body.get("message") or "")
    if message.lower().startswith("execution"):
        return {"scope": "run", "limit": info.get("executionBudgetUsd"), "period": info.get("budgetPeriod")}
    return {"scope": "node", "limit": info.get("periodBudgetUsd"), "period": info.get("budgetPeriod")}


def budget_words(used_up, partial, runs):
    """What the user is told when there's no AI budget left."""
    limit = used_up.get("limit")
    amount = f" (${limit:.2f})" if isinstance(limit, (int, float)) and limit else ""
    if used_up["scope"] == "run":
        text = f"This run's AI budget{amount} is used up: start a new notebook to use the assistant again."
    else:
        now, then = PERIOD_WORDS.get(used_up.get("period") or "daily", ("for this period", "next period"))
        text = f"This compute node's AI budget for {now}{amount} is used up. It resets {then}; the node's owner can raise it in the node's settings."
    if partial:
        text += " It stopped before proposing code"
        if runs == 1:
            text += "; the run it made stays in your kernel."
        elif runs:
            text += f"; the {runs} runs it made stay in your kernel."
        else:
            text += "."
    return text


def _governor_message(e):
    """What the governor said (a model it refuses, an outage), or what went
    wrong, in words."""
    status = getattr(e, "status_code", None)
    body = getattr(e, "body", None)
    message = ""
    if isinstance(body, dict):
        error = body.get("error")
        # The governor's own shape is flat ({error: code, message}); the
        # Anthropic API's nests it.
        message = error.get("message", "") if isinstance(error, dict) else str(body.get("message") or "")
    if status == 429:
        return message or "The assistant's model is busy: try again in a moment."
    if status:
        return message or f"The assistant's model answered with an error ({status})."
    return "The assistant couldn't reach its model."


def _client(base_url):
    # The SDK is only needed with LLM access; imported here so the rest of
    # the image (and CI) doesn't need it.
    import anthropic

    # api_key is a placeholder: the sidecar ignores it and adds the step's run
    # token; nothing here can reach a model except through it.
    return anthropic.AsyncAnthropic(base_url=base_url, api_key="pennsieve-governor", max_retries=2, timeout=300.0)


def _jupyter_server_extension_points():
    return [{"module": "processor.agent_extension"}]


def _load_jupyter_server_extension(serverapp):
    # The server's auth is the session sidecar's (no token of its own), so the
    # assistant, which reads files and runs code in the kernel, is only for a
    # server that only the sidecar can reach.
    if str(getattr(serverapp, "ip", "")) not in ("127.0.0.1", "localhost", "::1"):
        log.warning("pennsieve-agent: off: the server listens on %r, not only on localhost", serverapp.ip)
        return
    base_url = governor_url()
    if base_url and any(os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")):
        # The step's LLM sidecar is in the task: never through a proxy.
        no_proxy = os.environ.get("NO_PROXY", "")
        os.environ["NO_PROXY"] = ",".join(p for p in (no_proxy, "localhost", "127.0.0.1") if p)
    state = {
        "base_url": base_url,
        "models": Models(base_url) if base_url else None,
        "client": _client(base_url) if base_url else None,
        "files": SessionFiles(os.environ.get("INPUT_DIR", ""), os.environ.get("OUTPUT_DIR", "")),
        "conversations": Conversations(),
        "locks": {},
        "bridges": {},
    }
    route = url_path_join(serverapp.web_app.settings["base_url"], PATH)
    serverapp.web_app.add_handlers(".*$", [(route, AgentHandler, {"state": state})])
    log.info("pennsieve-agent: %s", f"on {route}, models through {base_url}" if base_url else "off (no LLM access)")
