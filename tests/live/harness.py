"""Text-only conversation runner for live prompt-compliance tests.

It drives the real model with the real system prompt and tool schemas, and runs the real tool
handlers against a temporary database, the way the voice pipeline would, minus audio:
- each scripted caller line is one user turn (the bot's ``on_user_turn_started``);
- each spoken assistant reply ends an assistant turn, uninterrupted
  (the bot's ``on_assistant_turn_stopped``), so the consent check behaves as on a call;
- tool calls run until the model speaks, at most MAX_STEPS model calls per caller turn.

Every model call is streamed so time to first token is measured, and the usage numbers give
prompt and cached token counts. Model settings match ``app.bot.create_llm``.

Only ``LLM_API_KEY`` is read from the environment; it is never printed or logged.
"""

import importlib.util
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from openai import AsyncOpenAI

from app.appointment_service import AppointmentService
from app.prompts import build_system_prompt
from app.tools import CallSession, build_tools

MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")  # same default as app.bot.create_llm
MAX_STEPS = 5
CALL_ID = "CA00000000000000000000000000000LIVE"
NOW = datetime(2026, 11, 16, 8, 0, tzinfo=ZoneInfo("America/New_York"))  # Monday 8:00 AM


def prompt_builder():
    """The prompt under test: app.prompts, or another prompts.py given by LIVE_PROMPT_FILE
    (used to measure a previous version with exactly the same scenarios)."""
    path = os.getenv("LIVE_PROMPT_FILE")
    if not path:
        return build_system_prompt
    spec = importlib.util.spec_from_file_location("prompt_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_system_prompt


@dataclass
class Event:
    kind: str  # "say" (assistant speech) | "tool" | "user"
    name: str = ""
    args: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    text: str = ""


@dataclass
class Metric:
    ttft: float
    prompt_tokens: int
    cached_tokens: int


@dataclass
class Run:
    events: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    ended: bool = False
    service: AppointmentService | None = None

    def said(self) -> str:
        return " ".join(e.text for e in self.events if e.kind == "say")

    def tools(self, name: str | None = None) -> list[Event]:
        return [e for e in self.events if e.kind == "tool" and (name is None or e.name == name)]

    def ok(self, name: str) -> list[Event]:
        return [e for e in self.tools(name) if e.result.get("ok")]


class _Context:
    def __init__(self, messages):
        self._messages = messages

    def get_messages(self):
        return self._messages


class _Worker:
    def __init__(self, run: Run):
        self.run = run

    async def queue_frames(self, frames):
        for frame in frames:
            text = getattr(frame, "text", None)
            if text:  # the goodbye spoken by end_call
                self.run.events.append(Event("say", text=text))


@dataclass
class _Params:
    function_name: str
    arguments: dict
    context: _Context
    pipeline_worker: _Worker
    results: list = field(default_factory=list)
    run_llm: bool = True

    async def result_callback(self, result, properties=None):
        self.results.append(result)
        if properties is not None and getattr(properties, "run_llm", True) is False:
            self.run_llm = False


def _tool_format(schemas) -> list[dict]:
    return [{"type": "function", "function": {
        "name": s.name, "description": s.description,
        "parameters": {"type": "object", "properties": s.properties, "required": s.required}}}
        for s in schemas]


async def _complete(client, messages, tools, run: Run) -> dict:
    """One streamed model call. Returns the assistant message (content and tool calls)."""
    started = time.perf_counter()
    first = None
    content, calls, usage = [], {}, None
    stream = await client.chat.completions.create(
        model=MODEL, messages=messages, tools=tools, stream=True,
        stream_options={"include_usage": True}, max_completion_tokens=150,
        reasoning_effort="none")
    async for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if (delta.content or delta.tool_calls) and first is None:
            first = time.perf_counter() - started
        if delta.content:
            content.append(delta.content)
        for tc in delta.tool_calls or []:
            slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            slot["id"] = tc.id or slot["id"]
            if tc.function and tc.function.name:
                slot["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
    cached = 0
    if usage is not None:
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        run.metrics.append(Metric(first or 0.0, usage.prompt_tokens, cached))
    # A message with tool calls may have no text; one without must have a string, even empty.
    message = {"role": "assistant", "content": "".join(content) or (None if calls else "")}
    if calls:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
            for _, c in sorted(calls.items())]
    return message


async def converse(db_path, caller_lines, overrides=None, setup=None) -> Run:
    """Run one scripted call. ``overrides`` maps a tool name to the result it returns instead
    of running (to simulate timeouts and errors); ``setup(service)`` may patch the service."""
    run = Run()
    service = AppointmentService(db_path, clock=lambda: NOW)
    run.service = service
    if setup:
        setup(service)
    session = CallSession(call_id=CALL_ID)
    schemas = build_tools(service, session)
    handlers = {s.name: s.handler for s in schemas}
    tools = _tool_format(schemas)
    client = AsyncOpenAI(api_key=os.environ["LLM_API_KEY"])
    messages = [{"role": "system",
                 "content": prompt_builder()(service.clinic, service.now())}]
    context, worker = _Context(messages), _Worker(run)
    try:
        for line in caller_lines:
            if run.ended:
                break
            session.user_turn_started()
            messages.append({"role": "user", "content": line})
            run.events.append(Event("user", text=line))
            for _ in range(MAX_STEPS):
                reply = await _complete(client, messages, tools, run)
                messages.append(reply)
                if reply["content"]:
                    run.events.append(Event("say", text=reply["content"]))
                if not reply.get("tool_calls"):
                    session.assistant_turn_stopped(reply["content"], interrupted=False)
                    break
                again = True
                for call in reply["tool_calls"]:
                    name = call["function"]["name"]
                    args = json.loads(call["function"]["arguments"] or "{}")
                    params = _Params(name, args, context, worker)
                    if overrides and name in overrides:
                        await params.result_callback(overrides[name])
                    else:
                        await handlers[name](params)
                    result = params.results[0] if params.results else {}
                    run.events.append(Event("tool", name=name, args=args, result=result))
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(result)})
                    if name == "end_call" and result.get("ok"):
                        run.ended = True
                    again = again and params.run_llm
                if not again or run.ended:
                    break
    finally:
        await client.close()
    return run
