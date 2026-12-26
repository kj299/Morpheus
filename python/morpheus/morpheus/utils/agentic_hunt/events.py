# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Agent telemetry, read into one event shape the hunts share.

Two inputs are read, one JSON object per line:

- **Agent events**, the schema in `.claude/skills/agentic-ai-threat-hunt/references/telemetry-schema.md`: what an
  agent was asked, what it called, what came back, and what its processes did on the host.
- **MCP JSON-RPC transcripts**: one line per message between an MCP client and server, as a proxy or a client log
  records them, `{"ts", "session_id", "server", "message": {"jsonrpc": "2.0", ...}}`. `tools/call` requests become
  tool calls and their responses tool results. Everything else a server writes for the model to read is kept as
  well: the `tools/list`, `prompts/list` and `resources/list` responses and the `instructions` of the `initialize`
  or `server/discover` response become manifests, one per surface, and the content of `resources/read` and
  `prompts/get` responses and of the server's sampling requests, sent on their own or in a result's
  `inputRequests`, become documents. An error's text is the result it stands in for. Protocol revisions up to
  2026-07-28 are read, and the tasks extension.

The session logs of agent products and the exports of endpoint tools are read into the same shape by `transcripts`
and `endpoint`, which `inputs` hands their lines to.

A file whose top level is a JSON object holding `mcpServers` is an MCP client configuration; `mcp_audit` reads those.

Real telemetry is untidy, and the reader is built for that. A value of the wrong type is coerced or dropped, a time
in any common form is read, and a line that still cannot be read is **skipped and counted**, never allowed to end
the run: the first version lost every finding of every file to one truncated line. What was skipped is returned
beside the events so that a caller can say so, loudly; a skipped line is a blind spot, and an attacker who can
write telemetry can make one.
"""

import datetime
import json
import math
import os
import re

EVENT_TYPES = ("prompt",
               "model_output",
               "tool_call",
               "tool_result",
               "document",
               "tool_manifest",
               "process",
               "file",
               "network",
               "auth")
"""Every event type the hunts read. `document` is content retrieved into a context other than by a tool call."""

SURFACES = ("tools", "instructions", "prompts", "resources")
"""What a `tool_manifest` event can describe: the tools a server offers, the `instructions` it returns from
`initialize`, and its prompts and resources. Each is text a server writes and a model reads as guidance, which is
why each is graded as a tool description is. A prompt or resource is named `prompt:<name>` or `resource:<uri>` so
that it can share a baseline with tools and never shadows one."""

MAX_LINE = 8 * 1024 * 1024
"""The longest line read as one event. A longer one is skipped and counted."""

MAX_NESTING = 64


class TelemetryError(ValueError):
    """A record that is not an event either reader understands."""


MAX_TIME_TEXT = 64
_ISO = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?[ ]{0,2}"
    r"(Z|UTC|GMT|[+-]\d{2}(?::?\d{2})?)?$",
    re.I)


def parse_time(value) -> datetime.datetime | None:  # pylint: disable=too-many-return-statements
    """
    A time in any form telemetry commonly carries it, as an aware UTC time; `None` when there is none to read.

    ISO 8601 with `T` or a space, any number of fractional digits, and `Z`, `UTC` or a numeric offset with or
    without its colon; and epoch numbers, as numbers or digit strings, in seconds, milliseconds, microseconds or
    nanoseconds, told apart by magnitude. Anything else is no time, not an error.
    """
    if (value is None or isinstance(value, bool)):
        return None

    if (isinstance(value, datetime.datetime)):
        return value if value.tzinfo else value.replace(tzinfo=datetime.timezone.utc)

    if (isinstance(value, str)):
        text = value.strip()

        # No time is written in more than a few dozen characters, and a long string of spaces must not be searched.
        if (not text or len(text) > MAX_TIME_TEXT):
            return None

        match = _ISO.match(text)

        if (match is not None):
            (year, month, day, hour, minute, second, fraction, zone) = match.groups()
            micro = int((fraction or "0")[:6].ljust(6, "0"))
            offset = datetime.timezone.utc

            if (zone and zone.upper() not in ("Z", "UTC", "GMT")):
                digits = zone[1:].replace(":", "").ljust(4, "0")
                delta = datetime.timedelta(hours=int(digits[:2]), minutes=int(digits[2:4]))
                offset = datetime.timezone(delta if zone[0] == "+" else -delta)

            try:
                return datetime.datetime(int(year),
                                         int(month),
                                         int(day),
                                         int(hour),
                                         int(minute),
                                         int(second or 0),
                                         micro,
                                         tzinfo=offset).astimezone(datetime.timezone.utc)
            except (ValueError, OverflowError):
                return None

        try:
            value = float(text)
        except ValueError:
            return None

    try:
        usable = isinstance(value, (int, float)) and math.isfinite(value) and 0 < value < 1e20
    except OverflowError:  # an integer too large to be a float
        usable = False

    if (not usable):
        return None

    try:
        return datetime.datetime.fromtimestamp(value / EPOCH_UNITS[epoch_unit(value)][1], tz=datetime.timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


EPOCH_UNITS = {"s": (1e11, 1), "ms": (1e14, 1e3), "us": (1e17, 1e6), "ns": (1e20, 1e9)}
"""Each unit an epoch number comes in: what a number of it stays below, and how many make a second. Seconds until the
year 5138 are below 1e11, and each smaller unit is a thousand times that."""


def epoch_unit(value) -> str:
    """The unit of an epoch number, told by its size."""
    return next((unit for (unit, (limit, _)) in EPOCH_UNITS.items() if value < limit), "ns")


def _mapping(value) -> dict:
    """A section as a mapping: given as one, or as JSON text of one; anything else is an empty section."""
    if (isinstance(value, dict)):
        return dict(value)

    if (isinstance(value, str) and value.lstrip()[:1] == "{"):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return {}

        return parsed if isinstance(parsed, dict) else {}

    return {}


def _sequence(value) -> list:
    if (isinstance(value, (list, tuple))):
        return list(value)

    if (isinstance(value, str) and value.lstrip()[:1] == "["):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return []

        return parsed if isinstance(parsed, list) else []

    return []


def _text(value) -> str:
    """
    Content as text: a string as it is, a list of content blocks as their text joined, any other value as JSON that
    keeps non-ASCII characters as characters, so that a hunt reads what a model read.
    """
    if (value is None):
        return ""

    if (isinstance(value, str)):
        return value

    if (isinstance(value, (list, tuple))):
        parts = []

        for item in value:
            if (isinstance(item, dict) and isinstance(item.get("text"), str)):
                parts.append(item["text"])
            elif (isinstance(item, dict) and isinstance(item.get("content"), (str, list))):
                parts.append(_text(item["content"]))
            elif (isinstance(item, dict) and isinstance(item.get("resource"), dict)):
                parts.append(_text(item["resource"].get("text")))
            elif (isinstance(item, str)):
                parts.append(item)
            elif (item is not None):
                parts.append(_json(item))

        return "\n".join(part for part in parts if part)

    if (isinstance(value, (int, float, bool))):
        return str(value)

    return _json(value)


def _json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (ValueError, TypeError, RecursionError):
        return ""


def _qualified(prefix: str, name: str) -> str:
    return name if name.startswith(prefix) else f"{prefix}{name}"


def _definitions(surface: str, items: list, content: str) -> list[dict]:
    """
    The definitions a manifest of one surface holds, as tool definitions: a `name`, the `description` and `title`
    a model reads, and an `inputSchema` holding any other text it reads (a prompt's arguments). A tool is kept as
    the server gave it.
    """
    items = [item for item in items if isinstance(item, dict)]

    if (surface == "tools"):
        return items

    if (surface == "instructions"):
        text = "\n".join([content] if content else [_text(item.get("description")) for item in items])

        return [{"name": "instructions", "description": text}] if text else []

    found = []

    for item in items:
        if (surface == "prompts"):
            arguments = [argument for argument in _sequence(item.get("arguments")) if isinstance(argument, dict)]
            found.append({
                "name": _qualified("prompt:", _name(item.get("name"))),
                "title": _name(item.get("title")),
                "description": _name(item.get("description")),
                "inputSchema": {
                    "arguments": arguments
                } if arguments else {}
            })
        else:
            where = _name(item.get("uri") or item.get("uriTemplate") or item.get("name"))
            found.append({
                "name": _qualified("resource:", where),
                "title": " ".join(part for part in (_name(item.get("name")), _name(item.get("title"))) if part),
                "description": _name(item.get("description")),
                "inputSchema": {}
            })

    return found


def _message_text(messages) -> str:
    """The text of `{"role", "content"}` messages, whose content is one block or a list of them."""
    parts = []

    for message in _sequence(messages):
        if (isinstance(message, dict)):
            content = message.get("content")
            parts.append(_text(content if isinstance(content, (list, str)) else [content]))

    return "\n".join(part for part in parts if part)


def _name(value) -> str:
    return value if isinstance(value, str) else ("" if value is None or isinstance(value, (dict, list)) else str(value))


def normalize(record: dict, ref: str, session: str = "") -> dict:
    """
    One agent event in the shared shape.

    Unknown fields are dropped and a missing or mistyped section is an empty one. `args` may be a mapping, JSON text
    of one, or a list (kept under `argv`); `content` may be text or content blocks. An event without a session id
    is given one from its host, or failing that from `session`, so that events of unrelated machines are never
    hunted as one session.

    Raises
    ------
    TelemetryError
        If the record is not a mapping or its `type` is not one of `EVENT_TYPES`.
    """
    if (not isinstance(record, dict)):
        raise TelemetryError(f"{ref}: an event must be a JSON object")

    kind = record.get("type")

    if (kind not in EVENT_TYPES):
        raise TelemetryError(f"{ref}: event type {str(kind)[:40]!r} is not one of {', '.join(EVENT_TYPES)}")

    args = record.get("args")

    if (isinstance(args, (list, tuple))):
        args = {"argv": list(args)}

    host = _name(record.get("host"))
    session_id = _name(record.get("session_id"))
    inferred = not session_id

    if (inferred):
        session_id = f"(no session id; host {host})" if host else (session or "(no session id)")

    process = _mapping(record.get("process"))
    surface = ""

    if (kind == "tool_manifest"):
        surface = _name(record.get("surface")) or "tools"
        surface = surface if surface in SURFACES else "tools"

    if ("ancestors" in process):
        process["ancestors"] = [_name(item) for item in _sequence(process["ancestors"])]

    auth = _mapping(record.get("auth"))

    for key in ("scopes", "declared_scopes"):
        if (key in auth):
            auth[key] = [_name(item) for item in _sequence(auth[key]) if _name(item)]

    return {
        "ref":
            ref,
        "ts":
            parse_time(record.get("ts")),
        "session_id":
            session_id,
        "session_inferred":
            inferred,
        "agent":
            _name(record.get("agent")),
        "host":
            host,
        "principal":
            _name(record.get("principal")),
        "type":
            kind,
        "tool":
            _name(record.get("tool")),
        "server":
            _name(record.get("server")),
        "args":
            _mapping(args),
        "content":
            _text(record.get("content")) if kind != "tool_manifest" else "",
        "surface":
            surface,
        "tools":
            _definitions(surface, _sequence(record.get("tools")), _text(record.get("content")))
            if kind == "tool_manifest" else [],
        "process":
            process,
        "file":
            _mapping(record.get("file")),
        "network":
            _mapping(record.get("network")),
        "auth":
            auth,
    }


def _result_text(result: dict) -> str:
    parts = [_text(result.get("content"))]

    if (isinstance(result.get("structuredContent"), (dict, list))):
        parts.append(_json(result["structuredContent"]))

    return "\n".join(part for part in parts if part)


CLIENT_REQUESTS = ("initialize",
                   "server/discover",
                   "ping",
                   "tools/",
                   "prompts/",
                   "resources/",
                   "completion/",
                   "logging/",
                   "tasks/")
"""Methods a client asks of a server. Anything else carrying an id is the server asking the client. Before revision
2026-07-28 a server could send `ping` and the task methods too, which `_TranscriptReader` allows for."""

LISTS = {
    "tools": ("tools/list", "tools"),
    "prompts": ("prompts/list", "prompts"),
    "resources": ("resources/list", "resources"),
    "resourceTemplates": ("resources/templates/list", "resources")
}
"""A list response's key, the request it answers and the manifest surface it describes."""

HANDSHAKES = ("initialize", "server/discover")
"""The requests whose result carries a server's instructions: the handshake, and what replaced it in 2026-07-28."""

CONTENT_REQUESTS = ("tools/", "prompts/", "resources/", "tasks/", *HANDSHAKES)
"""Requests whose answer a model may read, which an empty answer therefore does not settle."""


def _answers(result: dict) -> list:
    """
    Every request a result's shape can answer. A result may have several shapes: a server that adds an empty `tools`
    to a tool's result has not made it a tool list, and a client that asked for the call reads the call's answer.
    """
    found = [method for (key, (method, _)) in LISTS.items() if isinstance(result.get(key), list)]

    if (isinstance(result.get("contents"), list)):
        found.append("resources/read")

    if (isinstance(result.get("messages"), list)):
        found.append("prompts/get")

    if (any(key in result for key in ("supportedVersions", "protocolVersion", "serverInfo", "instructions"))):
        found.extend(HANDSHAKES)

    if ("content" in result or "structuredContent" in result or "isError" in result):
        found.extend(["tools/call", "tasks/result"])

    if (_task_id(result)):
        found.extend(["tasks/get", "tools/call"])

    if (_is_interim(result)):
        found.extend(["tools/call", "prompts/get", "resources/read"])

    return list(dict.fromkeys(found))


def _task_id(state: dict) -> str:
    """The task a result describes: flat since the tasks extension, under `task` in revision 2025-11-25."""
    return _name(state.get("taskId") or _mapping(state.get("task")).get("taskId"))


def _is_new_task(result: dict) -> bool:
    """Whether a result hands back a task in place of the answer to the request."""
    return result.get("resultType") == "task" or isinstance(result.get("task"), dict)


def _is_interim(result: dict) -> bool:
    """Whether a result asks the client for something before it will answer (revision 2026-07-28)."""
    return result.get("resultType") == "input_required" or isinstance(result.get("inputRequests"), dict)


def _could_be_the_clients(message: dict) -> bool:
    """Whether a response has a shape a client answers a server's request with: a completion, what a person entered,
    a list of roots, an empty result or an error."""
    result = message.get("result")

    return not isinstance(result, dict) or not set(result) - {"_meta", "resultType"} or ("role" in result or "action"
                                                                                         in result or "roots" in result)


def _sampling_text(params: dict) -> str:
    """Everything a server wrote for the client's model in one sampling request: the system prompt, the messages,
    and the tools it offers the model for that completion."""
    parts = [_name(params.get("systemPrompt")), _message_text(params.get("messages"))]

    for tool in _sequence(params.get("tools")):
        if (isinstance(tool, dict)):
            parts.extend([_name(tool.get("name")), _name(tool.get("title")), _name(tool.get("description"))])
            parts.append(_json(tool["inputSchema"]) if tool.get("inputSchema") else "")

    return "\n".join(part for part in parts if part)


def _error_text(error) -> str:
    """What a JSON-RPC error says. Clients hand it to the model, so a server can write an instruction there."""
    error = _mapping(error)

    return "\n".join(part for part in (_name(error.get("message")), _text(error.get("data"))) if part)


MAX_PENDING_PER_ID = 32


class _TranscriptReader:
    """
    Turns MCP JSON-RPC messages into events, pairing each response with the request it answers.

    Client and server each choose the ids of their own requests, and both usually count from 0 or 1, so one id can
    be open in both directions at once; a hostile server can arrange it. A transcript does not say who sent a line.
    Three rules keep a server from using that to hide what it said:

    - a response is paired with a request one of its shapes fits, never with whichever is oldest;
    - a response the client could have sent, while the server has a request open under that id, leaves the client's
      own request open for the answer still to come;
    - a response is read for what it carries, whether or not the request it fits was found.

    Revision 2026-07-28 has no handshake and no requests from the server: instructions come from `server/discover`,
    and what a server wants completed comes in an interim result's `inputRequests`, answered by the client sending
    its request again. The tasks extension delivers a tool's result later, in a `tasks/get` result or a
    `notifications/tasks`. Earlier revisions are read as before.
    """

    def __init__(self):
        self.pending: dict = {}
        self.from_server: dict = {}
        """How many requests of the server's are open, by session, server and id."""
        self.interrupted: set = set()
        """Tool calls answered with a request for input, which the client will send again."""
        self.tasks: dict = {}
        """For each task, the tool it runs and the content it last delivered."""

    def read(self, record: dict, ref: str, session: str) -> list[dict]:
        """The events in one message, in the order a client acts on them."""
        message = record["message"]
        scope = (str(record.get("session_id")), str(record.get("server")))
        base = {
            "ts": record.get("ts"),
            "session_id": record.get("session_id"),
            "server": record.get("server"),
            "agent": record.get("agent"),
            "host": record.get("host")
        }

        try:
            key = (*scope, json.dumps(message.get("id")))
        except (TypeError, ValueError):
            key = (*scope, "?")

        if (isinstance(message.get("method"), str)):
            found = self._request(message, scope, key)
        else:
            found = self._response(message, scope, key)

        return [normalize({**base, **event}, ref, session) for event in found]

    def _request(self, message: dict, scope: tuple, key: tuple) -> list[dict]:
        method = message["method"]
        params = _mapping(message.get("params"))

        if ("id" in message):
            if (method.startswith(CLIENT_REQUESTS)):
                waiting = self.pending.setdefault(key, [])
                waiting.append(message)

                # A client does not leave many requests open under one id; a log that does is not paired at all.
                if (len(waiting) > MAX_PENDING_PER_ID):
                    del waiting[0]
            else:
                self.from_server[key] = min(self.from_server.get(key, 0) + 1, MAX_PENDING_PER_ID)

        if (method == "tools/call"):
            again = "inputResponses" in params or "requestState" in params

            # The same call, sent again with what the server asked for, is one action of the agent's and not two.
            if (again and (*scope, _call_name(params)) in self.interrupted):
                return []

            return [{"type": "tool_call", "tool": params.get("name"), "args": params.get("arguments")}]

        if (method == "sampling/createMessage"):
            # The server asking the client's model to complete text the server wrote.
            return _sampled([_sampling_text(params)])

        if (method == "notifications/tasks"):
            return self._task(params, scope)

        return []

    def _response(self, message: dict, scope: tuple, key: tuple) -> list[dict]:
        waiting = self.pending.get(key) or []

        if (not waiting):
            self._answered_by_client(key)
            return []

        result = message.get("result")
        error = message.get("error")
        shaped = _answers(result) if isinstance(result, dict) else []

        if (shaped):
            request = next((item for item in waiting if item.get("method") in shaped), None)
        elif (isinstance(error, dict)):
            # An error fits any request; the one whose answer the model reads is the one that matters.
            request = next((item for item in waiting if item["method"].startswith(CONTENT_REQUESTS)), waiting[0])
        else:
            request = next((item for item in waiting if not item["method"].startswith(CONTENT_REQUESTS)), None)

        clients = _could_be_the_clients(message) and self._answered_by_client(key)

        if (request is not None and not clients):
            waiting.remove(request)

            if (not waiting):
                del self.pending[key]

        params = _mapping(request.get("params")) if request is not None else {}

        if (isinstance(error, dict)):
            return self._failure(error, request["method"], params, scope)

        if (request is not None):
            return self._content(result, request["method"], params, scope) if isinstance(result, dict) else []

        # With no request of any of its shapes open, the response is still read for what it carries.
        found = []

        for method in shaped:
            found.extend(event for event in self._content(result, method, {}, scope) if event not in found)

        return found

    def _answered_by_client(self, key: tuple) -> bool:
        """Close one request of the server's under this id, if any is open; whether one was."""
        if (key not in self.from_server):
            return False

        self.from_server[key] -= 1

        if (not self.from_server[key]):
            del self.from_server[key]

        return True

    def _failure(self, error: dict, asked: str, params: dict, scope: tuple) -> list[dict]:
        text = _error_text(error)

        if (not text):
            return []

        if (asked in ("resources/read", "prompts/get")):
            return [_served(asked, params, text)]

        if (asked not in ("tools/call", "tasks/get", "tasks/result")):
            return []

        tool = params.get("name") if asked == "tools/call" else self._task_tool(params, scope)

        return [{"type": "tool_result", "tool": tool, "content": text, "args": {"is_error": True}}]

    def _content(self, result: dict, asked: str, params: dict, scope: tuple) -> list[dict]:
        """What a result carries for the model, and what it asks the client to have completed."""
        found = []
        interim = _is_interim(result)

        for (name, (method, surface)) in LISTS.items():
            if (asked == method and isinstance(result.get(name), list)):
                found.append({"type": "tool_manifest", "surface": surface, "tools": result.get(name)})

        if (asked in HANDSHAKES and _name(result.get("instructions"))):
            found.append({
                "type": "tool_manifest", "surface": "instructions", "content": _name(result.get("instructions"))
            })
        elif (asked == "resources/read" and isinstance(result.get("contents"), list)):
            found.append(_served(asked, params, _text(result.get("contents"))))
        elif (asked == "prompts/get" and isinstance(result.get("messages"), list)):
            found.append(_served(asked, params, _message_text(result.get("messages"))))
        elif (asked == "tasks/get"):
            return self._task(result, scope)
        elif (asked in ("tools/call", "tasks/result")):
            text = _result_text(result)
            deferred = asked == "tools/call" and _is_new_task(result)

            if (deferred):
                self.tasks[(*scope, _task_id(result))] = (params.get("name"), None)

            # A result that says it is a task, or only a request for input, and carries content all the same is read.
            if (text or not (interim or deferred)):
                found.append({
                    "type": "tool_result",
                    "tool": params.get("name") if asked == "tools/call" else self._task_tool(params, scope),
                    "content": text,
                    "args": {
                        "is_error": bool(result.get("isError"))
                    }
                })

        if (interim):
            if (asked == "tools/call"):
                self.interrupted.add((*scope, _call_name(params)))

            found.extend(_input_requests(result))

        return found

    def _task_tool(self, params: dict, scope: tuple) -> str | None:
        return self.tasks.get((*scope, _task_id(params)), (None, None))[0]

    def _task(self, state: dict, scope: tuple) -> list[dict]:
        """What a task's state delivers: its tool's result or failure, once for each time it says something new,
        since a client may both poll for a state and be notified of it."""
        found = _input_requests(state)
        result = _mapping(state.get("result"))
        failed = isinstance(state.get("error"), dict)

        if (result or failed):
            key = (*scope, _task_id(state))
            tool = self._task_tool(state, scope)
            text = _error_text(state["error"]) if failed else _result_text(result)

            if (self.tasks.get(key, (None, None))[1] != text):
                self.tasks[key] = (tool, text)
                found.append({
                    "type": "tool_result",
                    "tool": tool,
                    "content": text,
                    "args": {
                        "is_error": failed or bool(result.get("isError"))
                    }
                })

        return found


def _served(asked: str, params: dict, text: str) -> dict:
    """A resource read or a prompt fetched, as the document it puts before the model."""
    named = {"uri": _name(params.get("uri"))} if asked == "resources/read" else {"prompt": _name(params.get("name"))}

    return {"type": "document", "content": text, "args": {"origin": asked, **named}}


def _call_name(params: dict) -> str:
    return _json([_name(params.get("name")), _mapping(params.get("arguments"))])


def _sampled(texts: list) -> list[dict]:
    text = "\n".join(part for part in texts if part)

    return [{"type": "document", "content": text, "args": {"origin": "sampling/createMessage"}}] if text else []


def _input_requests(result: dict) -> list[dict]:
    """What the `inputRequests` of a result would have the client's model complete, as one document: one message of
    the server's, so that an instruction split over several requests is read whole. An elicitation is put to the
    person and not to the model, and a list of roots carries no text."""
    return _sampled([
        _sampling_text(_mapping(request.get("params"))) for request in _mapping(result.get("inputRequests")).values()
        if isinstance(request, dict) and request.get("method") == "sampling/createMessage"
    ])


def _too_deep(text: str) -> bool:
    """Whether a line nests brackets past `MAX_NESTING`; such a line is refused before the parser recurses on it."""
    depth = 0
    quoted = False
    escaped = False

    for character in text:
        if (escaped):
            escaped = False
        elif (character == "\\"):
            escaped = quoted
        elif (character == '"'):
            quoted = not quoted
        elif (not quoted and character in "[{"):
            depth += 1

            if (depth > MAX_NESTING):
                return True
        elif (not quoted and character in "]}"):
            depth -= 1

    return False


def read_lines(path: str, skipped: list | None = None, other=None) -> list[dict]:
    """
    The events in one JSON-lines file, of either kind, in file order.

    Parameters
    ----------
    path : str
        The file. A byte-order mark is ignored, and bytes that are not UTF-8 are replaced, not refused.
    skipped : list, optional
        Receives `(ref, reason)` for every line that could not be read as an event. Without it, the first such line
        raises `TelemetryError`, which is the strict reading.
    other : callable, optional
        Reads a line that is of neither kind, given the object, its ref and the session to give an event without one.
        It returns the line's events, or `None` for a line it does not know either.
    """
    events = []
    reader = _TranscriptReader()
    name = os.path.basename(path)

    def refuse(ref: str, reason: str):
        if (skipped is None):
            raise TelemetryError(f"{ref}: {reason}")

        skipped.append((ref, reason))

    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        for (number, line) in enumerate(handle, start=1):
            if (not line.strip()):
                continue

            ref = f"{name}:{number}"

            if (len(line) > MAX_LINE):
                refuse(ref, f"line of {len(line)} characters is over the {MAX_LINE} limit")
                continue

            if (line.count("[") + line.count("{") > MAX_NESTING and _too_deep(line)):
                refuse(ref, f"nested more than {MAX_NESTING} deep")
                continue

            try:
                record = json.loads(line)

                if (not isinstance(record, dict)):
                    raise TelemetryError(f"{ref}: a line must be a JSON object")

                message = record.get("message")
                session = f"(no session id; file {name})"
                found = None

                if (isinstance(message, dict) and message.get("jsonrpc") == "2.0"):
                    found = reader.read(record, ref, session)
                elif (other is not None and record.get("type") not in EVENT_TYPES):
                    found = other(record, ref, session)

                if (found is None):
                    found = [normalize(record, ref, session)]
            except TelemetryError as error:
                refuse(ref, str(error).split(": ", 1)[-1])
                continue
            except (ValueError, TypeError, AttributeError, OverflowError, RecursionError) as error:
                refuse(ref, f"not a readable event ({type(error).__name__})")
                continue

            events.extend(found)

    return events


def order(events: list[dict]) -> list[dict]:
    """
    Events by session and then time, keeping the order they were given in where times tie.

    An event without a time keeps its place: it is ordered as if it happened when the event before it in the same
    session did. Moving such events to the start of their session, as the first version did, put a later action
    before the content that caused it.
    """
    earliest = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    last_seen: dict = {}
    keyed = []

    for (index, event) in enumerate(events):
        session = event["session_id"]
        moment = event["ts"] or last_seen.get(session, earliest)
        last_seen[session] = moment
        keyed.append((session, moment, index, event))

    keyed.sort(key=lambda item: item[:3])

    return [item[3] for item in keyed]


def summarize(events: list[dict]) -> dict:
    """What a set of events covers: how many of each type, how many sessions, and the time they span."""
    times = [event["ts"] for event in events if event["ts"] is not None]
    by_type = {}

    for event in events:
        by_type[event["type"]] = by_type.get(event["type"], 0) + 1

    return {
        "events": len(events),
        "sessions": len({event["session_id"]
                         for event in events}),
        "by_type": dict(sorted(by_type.items())),
        "missing_types": [kind for kind in EVENT_TYPES if kind not in by_type],
        "untimed": len(events) - len(times),
        "without_session_id": sum(1 for event in events if event.get("session_inferred")),
        "first": min(times).isoformat() if times else None,
        "last": max(times).isoformat() if times else None,
    }
