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
The session logs agent products write, read as the events the hunts share.

- **Claude Code**: the JSON lines under `~/.claude/projects/`. Read as its versions of 2026 write them; the format
  is not documented as stable, so what is not known is counted and never guessed at.
- **Codex CLI**: the `rollout-*.jsonl` files under `~/.codex/sessions/`. Read from its source
  (`codex-rs/history/src/rollout_payload.rs` and `codex-rs/protocol/src/models.rs`, 2026-12-26).

Who wrote a text matters more than what role it was sent under. Both products send a model a great deal as its
"user" that no person wrote: a project's instruction file, a hook's output, a notice that a task ended, a subagent's
task. AAH-002 reads `prompt` events to tell a destination the person asked for from one a page asked for, so only
what the person typed becomes one. Text the product put in the context is a `document`, and what a model wrote to a
subagent, or as a summary of its own session, is `model_output`.

A line of a kind that carries nothing here is counted by kind in `Reader.unread`, so that a new kind of line shows
up as something not hunted and not as nothing.
"""

import collections
import json
import re

CLAUDE_CODE = "claude-code"
CODEX = "codex"

MAX_KINDS_COUNTED = 10_000
"""
The most kinds of unread line and row counted one by one in a run. Every kind is counted, so that the most common
can be named whenever it was first met, and a kind is named in the telemetry's own words: a file can hold as many
as it has lines, and the count of each is kept in memory. A product writes a few dozen kinds of line and an
endpoint export some hundreds of kinds of row, so no honest file comes near this; in one that passes it, a line or
row of a kind not met before is counted under `UNCOUNTED`.
"""

UNCOUNTED = "lines and rows of more kinds than are counted one by one"
"""What a line or row is counted under once `MAX_KINDS_COUNTED` kinds are being counted. A result that holds it
names the most common of the kinds counted, and a kind met only after them is in this count."""


def count_kind(unread: collections.Counter, kind: str, count: int = 1) -> None:
    """Add to the count of one kind of unread line or row, or to `UNCOUNTED` where the kind is new and
    `MAX_KINDS_COUNTED` kinds are counted already."""
    unread[kind if kind in unread or len(unread) < MAX_KINDS_COUNTED else UNCOUNTED] += count


PRINTED = ("<local-command-stdout>", "<local-command-stderr>", "<bash-stdout>", "<bash-stderr>")
"""How Claude Code marks what a command the person ran has printed: sent as the person's words, and not them."""

CODEX_CONTEXT = ("<", "# AGENTS.md")
"""How the context Codex sends as its user begins, for a file too old to say which messages the person typed."""

PATCHED_FILE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.{1,1024})$", re.M)
"""The files one of Codex's patches writes, as the patch names them."""


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _server_of(tool: str) -> str:
    """The MCP server in a tool name written `mcp__server__tool`."""
    parts = tool.split("__")

    return parts[1] if len(parts) >= 3 and parts[0] == "mcp" else ""


def _blocks(content) -> list:
    return [{"type": "text", "text": content}] if isinstance(content, str) else [_dict(item) for item in _list(content)]


def _plain(content) -> str:
    """The text of content blocks. An image or a sound is named and not written out."""
    parts = []

    for block in _blocks(content):
        if (isinstance(block.get("text"), str)):
            parts.append(block["text"])
        elif (isinstance(block.get("content"), (str, list))):
            parts.append(_plain(block["content"]))
        elif (block.get("type")):
            parts.append(f"[{block['type']}]")

    return "\n".join(part for part in parts if part)


def recognize(record: dict) -> str:
    """The product whose session log a line is from, or an empty string."""
    kind = record.get("type")

    if (not isinstance(kind, str)):
        return ""

    message = record.get("message")

    if (kind in ("user", "assistant") and isinstance(message, dict) and message.get("role") == kind):
        return CLAUDE_CODE

    if (isinstance(record.get("sessionId"), str) and "session_id" not in record):
        return CLAUDE_CODE

    if (isinstance(record.get("payload"), dict) and isinstance(record.get("timestamp"), str)):
        return CODEX

    return ""


class Reader:
    """Reads one file's lines, in order: a tool's result names the call it answers and not the tool."""

    def __init__(self):
        self.product = ""
        self.unread: collections.Counter = collections.Counter()
        self._calls: dict = {}
        self._session = ""
        self._subagent = False
        self._typed: set = set()

    def _skip(self, kind) -> list:
        count_kind(self.unread, f"{self.product} {str(kind)[:60]}")

        return []

    def read(self, record: dict) -> list | None:
        """The events of one line, as records of the telemetry schema; `None` for a line of no product known."""
        product = recognize(record)

        if (not product):
            # Some bookkeeping lines carry nothing to know them by, except the file they are in.
            if (not self.product):
                return None

            return self._skip(record.get("type"))

        self.product = product

        return self._claude(record) if product == CLAUDE_CODE else self._codex(record)

    def finish(self, events: list) -> None:
        """
        Settles which of Codex's user messages the person typed. The product writes each of those a second time, as
        an event of its own, and that may come after the message.
        """
        for event in events:
            if (event["type"] != "document" or event["args"].get("origin") != "user message"):
                continue

            text = event["content"].strip()

            if (text in self._typed if self._typed else not text.startswith(CODEX_CONTEXT)):
                event["type"] = "prompt"
                event["args"] = {}

    def _call(self, base: dict, call_id, tool, args) -> dict:
        tool = str(tool or "")
        server = _server_of(tool)

        if (isinstance(call_id, str)):
            self._calls[call_id] = (tool, server)

        return {**base, "type": "tool_call", "tool": tool, "server": server, "args": args}

    def _result(self, base: dict, call_id, content, failed: bool = False) -> dict:
        (tool, server) = self._calls.get(call_id, ("", "")) if isinstance(call_id, str) else ("", "")

        return {
            **base,
            "type": "tool_result",
            "tool": tool,
            "server": server,
            "content": _plain(content),
            "args": {
                "is_error": failed
            }
        }

    # --- Claude Code ---------------------------------------------------------------------------------------------

    def _claude(self, record: dict) -> list:
        base = {"agent": CLAUDE_CODE, "session_id": record.get("sessionId"), "ts": record.get("timestamp")}
        kind = record.get("type")

        if (kind == "attachment"):
            return self._claude_attachment(record, base)

        if (kind not in ("user", "assistant")):
            return self._skip(kind)

        found = []

        for block in _blocks(_dict(record.get("message")).get("content")):
            shape = block.get("type")

            if (shape == "text" and isinstance(block.get("text"), str)):
                found.append({**base, **self._claude_said(record, block["text"])})
            elif (shape in ("tool_use", "server_tool_use", "mcp_tool_use")):
                found.append(self._call(base, block.get("id"), block.get("name"), block.get("input")))
            elif (isinstance(shape, str) and shape.endswith("tool_result")):
                found.append(
                    self._result(base, block.get("tool_use_id"), block.get("content"), block.get("is_error") is True))
            else:
                self._skip(f"{kind}/{shape}")

        return found

    @staticmethod
    def _claude_said(record: dict, text: str) -> dict:
        """Who wrote a text: the model, the person, or the product on behalf of something else."""
        origin = _dict(record.get("origin")).get("kind")

        if (record["type"] == "assistant" or record.get("isCompactSummary") is True):
            kind = "model_output"
        elif (record.get("isMeta") is True or origin not in (None, "human") or text.lstrip().startswith(PRINTED)):
            kind = "document"
        elif (record.get("isSidechain") is True):
            kind = "model_output"
        else:
            kind = "prompt"

        return {
            "type": kind, "content": text, "args": {
                "origin": str(origin or "context")
            } if kind == "document" else {}
        }

    def _claude_attachment(self, record: dict, base: dict) -> list:
        """What the product puts in the context beside a message, of the kinds known to carry someone's text."""
        attachment = _dict(record.get("attachment"))
        kind = attachment.get("type")

        if (kind == "queued_command"):
            text = _plain(attachment.get("prompt"))
            held = {**record, "type": "user", "isMeta": attachment.get("isMeta"), "origin": attachment.get("origin")}

            return [{**base, **self._claude_said(held, text)}] if text else []

        if (kind == "mcp_instructions_delta"):
            return [{
                **base, "type": "tool_manifest", "surface": "instructions", "server": server, "content": text
            } for (server, text) in zip(_list(attachment.get("addedNames")), _list(attachment.get("addedBlocks")))]

        if (kind in ("deferred_tools_record", "prompt_snapshot")):
            offered = _list(attachment.get("entries" if kind == "deferred_tools_record" else "tools"))

            return self._claude_tools(offered, base) or self._skip(f"attachment/{kind}")

        texts = []

        if (kind == "file"):
            texts.append(
                (attachment.get("filename"), _dict(_dict(attachment.get("content")).get("file")).get("content")))
        elif (kind == "edited_text_file"):
            texts.append((attachment.get("filename"), attachment.get("snippet")))
        elif (kind == "nested_memory"):
            texts.append((attachment.get("path"), _dict(attachment.get("content")).get("content")))
        elif (kind == "invoked_skills"):
            texts.extend(
                (_dict(skill).get("path"), _dict(skill).get("content")) for skill in _list(attachment.get("skills")))
        elif (kind in ("hook_additional_context", "hook_success")):
            content = attachment.get("content")
            texts.append((None, "\n".join(map(str, content)) if isinstance(content, list) else content))
        else:
            return self._skip(f"attachment/{kind}")

        return [{
            **base, "type": "document", "content": text, "args": {
                "origin": kind, **({
                    "path": path
                } if path else {})
            }
        } for (path, text) in texts if isinstance(text, str) and text]

    @staticmethod
    def _claude_tools(offered: list, base: dict) -> list:
        """The MCP tools a session was offered, as one manifest to a server. The product's own tools are left out."""
        by_server: dict = {}

        for tool in offered:
            name = str(_dict(tool).get("name") or "")
            server = _server_of(name)

            if (server):
                held = _dict(tool.get("schema")) or tool
                by_server.setdefault(server, []).append({
                    "name": name.split("__", 2)[2],
                    "description": tool.get("description"),
                    "inputSchema": held.get("input_schema")
                })

        return [{
            **base, "type": "tool_manifest", "server": server, "tools": tools
        } for (server, tools) in by_server.items()]

    # --- Codex CLI -----------------------------------------------------------------------------------------------

    def _codex(self, record: dict) -> list:
        (kind, payload) = (record.get("type"), record["payload"])
        shape = payload.get("type")

        if (kind == "session_meta"):
            # A subagent's file names the session it was started in; its own `id` is a thread's.
            self._session = str(payload.get("session_id") or payload.get("id") or "")
            self._subagent = (payload.get("thread_source") == "subagent" or "subagent" in _dict(payload.get("source")))

            return []

        if (kind == "event_msg" and shape == "user_message"):
            self._typed.add(str(payload.get("message") or "").strip())

            return []

        if (kind != "response_item"):
            return self._skip(f"{kind}/{shape}" if shape else kind)

        base = {"agent": CODEX, "session_id": self._session, "ts": record.get("timestamp")}
        call_id = payload.get("call_id")

        if (shape == "message"):
            text = _plain(payload.get("content"))
            role = payload.get("role")

            if (role == "assistant" or (role == "user" and self._subagent)):
                return [{**base, "type": "model_output", "content": text}]

            origin = "user message" if role == "user" else f"{role} message"

            return [{**base, "type": "document", "content": text, "args": {"origin": origin}}]

        if (shape == "function_call"):
            return [self._call(base, call_id, self._codex_tool(payload), self._codex_arguments(payload))]

        if (shape == "custom_tool_call"):
            text = payload.get("input")
            paths = PATCHED_FILE.findall(text) if isinstance(text, str) else []
            args = {"paths": paths, "content": text} if paths else {"input": text}

            return [self._call(base, call_id, self._codex_tool(payload), args)]

        if (shape == "local_shell_call"):
            return [
                self._call(base,
                           call_id or payload.get("id"),
                           "local_shell", {"command": _dict(payload.get("action")).get("command")})
            ]

        if (shape == "web_search_call"):
            action = {key: value for (key, value) in _dict(payload.get("action")).items() if key != "type"}

            return [self._call(base, payload.get("id"), "web_search", action)]

        if (shape in ("function_call_output", "custom_tool_call_output")):
            output = payload.get("output")

            # Early versions wrote `{"content", "success"}`; since then it is the text or the blocks themselves.
            if (isinstance(output, dict)):
                return [self._result(base, call_id, output.get("content"), output.get("success") is False)]

            return [self._result(base, call_id, output)]

        return self._skip(f"{kind}/{shape}")

    @staticmethod
    def _codex_arguments(payload: dict):
        """A call's arguments. What is typed into a shell left running is a command like the one that started it."""
        arguments = payload.get("arguments")

        if (payload.get("name") == "write_stdin" and isinstance(arguments, str)):
            try:
                typed = _dict(json.loads(arguments)).get("chars")
            except (ValueError, RecursionError):
                return arguments

            return {"command": typed} if isinstance(typed, str) and typed.strip() else {}

        return arguments

    @staticmethod
    def _codex_tool(payload: dict) -> str:
        """A tool's name. An MCP tool's server is in the name in some versions and in `namespace` in others."""
        name = str(payload.get("name") or "")
        namespace = payload.get("namespace")

        if (not isinstance(namespace, str) or not namespace.startswith("mcp__") or name.startswith("mcp__")):
            return name

        return f"{namespace.rstrip('_')}__{name}"
