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
The files a hunt is pointed at, sorted by what they are.

- `.jsonl` / `.jsonlines` / `.ndjson`, in any letter case: agent events or MCP JSON-RPC transcripts
  (`events.read_lines`).
  So are the session logs of agent products (`transcripts`) and endpoint events exported from an EDR (`endpoint`),
  each line by what it holds.
- `.csv`, and `.json` holding a list of rows, an API's `Results` or a search's hits: endpoint events exported from an
  EDR. A directory's `.csv` files are read only where the columns are an EDR's.
- `.json` holding MCP servers in any of the shapes clients use (`mcp_audit.servers_in`): an MCP client
  configuration.
- `.json` holding hooks, folder-open tasks or a dev container's commands (`mcp_audit.startup_commands_in`), and a
  `.code-workspace` file: audited as a configuration is.
- `.json` holding `tools`, `prompts`, `resources` or `resourceTemplates`: a captured `tools/list`, `prompts/list`
  or `resources/list` result, read as one manifest event per list; and a captured `initialize` or `server/discover`
  result holding `instructions`, read as the server's instructions. The server is the document's `server` field (or
  the name in its `serverInfo` or its `_meta`), or the file name without its extension.
- A rule file, an instruction file or a skill (`mcp_audit.RULE_FILE`: `.cursorrules`, `.windsurfrules`, `AGENTS.md`,
  `CLAUDE.md`, `SKILL.md` and the like): text, audited for what it has the agent do (`mcp_audit.audit_rule`).
- A `node_modules` folder inside a skill, found while a directory is walked.
- A directory: every such file under it.

A file that cannot be read is skipped and reported, with every other file still hunted; `strict` makes it an
error instead.
"""

import collections
import csv
import json
import os

from . import endpoint
from . import events
from . import mcp_audit
from . import transcripts

LINE_SUFFIXES = (".jsonl", ".jsonlines", ".ndjson")
MAX_BYTES = 64 * 1024 * 1024
"""The largest file read. A hunt over more belongs in a SIEM; the queries under `queries/` are for that."""

MAX_FILES = 5000
MAX_RULE_BYTES = 1024 * 1024
"""The largest rule file read: a rule is prose for a model, and one larger than this is not a rule."""


class InputError(ValueError):
    """A file a hunt cannot read."""


MANIFEST_KEYS = {"tools": "tools", "prompts": "prompts", "resources": "resources", "resourceTemplates": "resources"}
"""The lists a captured MCP response holds, and the manifest surface each describes."""


def _manifest_events(document: dict, path: str) -> list[dict]:
    name = os.path.basename(path)
    # A result names its server in `_meta` since revision 2026-07-28, and in `serverInfo` before.
    meta = document.get("_meta") if isinstance(document.get("_meta"), dict) else {}
    named = (document.get("serverInfo"), meta.get("io.modelcontextprotocol/serverInfo"))
    info = next((item for item in named if isinstance(item, dict)), {})
    server = str(document.get("server") or info.get("name") or os.path.splitext(name)[0])
    base = {
        "type": "tool_manifest", "server": server, "session_id": document.get("session_id"), "ts": document.get("ts")
    }
    session = f"(no session id; file {name})"
    found = [
        events.normalize({
            **base, "surface": surface, "tools": document[key]
        }, name, session) for (key, surface) in MANIFEST_KEYS.items() if isinstance(document.get(key), list)
    ]

    if (isinstance(document.get("instructions"), str) and document["instructions"]):
        found.append(
            events.normalize({
                **base, "surface": "instructions", "content": document["instructions"]
            }, name, session))

    return found


def _is_manifest(document) -> bool:
    return isinstance(document, dict) and (any(isinstance(document.get(key), list) for key in MANIFEST_KEYS)
                                           or isinstance(document.get("instructions"), str))


NOT_A_FILE = "not a file (a pipe, a socket or a device), so it was not opened"
"""Why a name found under a directory was left out: see `expand`."""


class _Lines:
    """Reads the lines that are neither agent events nor MCP messages, for one file, and counts what they hold that no
    hunt reads, by kind. Every kind is counted, whenever it is first met, so that whoever reports the counts can
    name the most common: an export names the kind of each row in words of its own, and the commonest kind of a
    file may be the last one in it. `transcripts.count_kind` bounds how many kinds that is."""

    def __init__(self, unread: collections.Counter):
        self.transcript = transcripts.Reader()
        self._unread = unread

    def read(self, record: dict, ref: str, session: str) -> list | None:
        found = self.transcript.read(record)

        if (found is not None):
            return [events.normalize(item, ref, session) for item in found]

        return self.row(record, ref)

    def row(self, record: dict, ref: str) -> list | None:
        event = endpoint.convert(record, ref) if isinstance(record, dict) else None

        if (isinstance(event, str)):
            transcripts.count_kind(self._unread, event[:80])

            return []

        return None if event is None else [event]

    def finish(self, found: list) -> None:
        self.transcript.finish(found)

        for (kind, count) in self.transcript.unread.items():
            transcripts.count_kind(self._unread, kind, count)


def _csv_rows(path: str):
    """The rows of a CSV file, each with the number of the line it ends on."""
    before = csv.field_size_limit(events.MAX_LINE)

    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            names = [endpoint.column(name) for name in next(reader, [])]

            for values in reader:
                yield (reader.line_num, dict(zip(names, values)))
    finally:
        csv.field_size_limit(before)


def _is_endpoint_csv(path: str) -> bool:
    """Whether a file's first line names an EDR's columns. A link is not opened to find out, since `expand` is asked
    before its caller has checked where a link leads."""
    if (not os.path.isfile(path)):
        return False

    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
            names = next(csv.reader([handle.readline(65536)]), [])
    except (OSError, csv.Error):
        return False

    return endpoint.recognize(dict.fromkeys(map(endpoint.column, names), "")) is not None


def expand(paths: list[str], irregular: list | None = None) -> list[str]:
    """
    The files named, with each directory replaced by the readable files under it, in a stable order and each once. A
    skill's `node_modules` is kept as a folder, whether a directory above it was named or, as the MCP server does
    once it has resolved one, the folder itself.

    Under a directory, a name that is there and is not a file (a pipe, a socket, a device) is left out and added to
    `irregular`: opening a pipe nobody writes to waits for ever, and whoever filled the directory chose the name. A
    path the caller named is kept whatever it is, so a hunt can still be given a pipe on purpose.
    """
    found = []

    def packaged(folder: str) -> bool:
        return mcp_audit.skill_modules_folder(os.path.abspath(folder)) == os.path.abspath(folder)

    for path in paths:
        if (os.path.isdir(path)):
            if (packaged(path)):
                found.append(path)

            for (root, directories, names) in os.walk(path):
                directories.sort()

                # Only the outermost one: the folder is the finding, not each package in it.
                if ("node_modules" in directories):
                    folder = os.path.join(root, "node_modules")

                    if (packaged(folder)):
                        found.append(folder)

                for name in sorted(names):
                    if (name.lower().endswith((*LINE_SUFFIXES, ".json", ".code-workspace"))
                            or mcp_audit.is_rule_file(os.path.join(root, name)) or
                        (name.lower().endswith(".csv") and
                         (os.path.islink(os.path.join(root, name)) or _is_endpoint_csv(os.path.join(root, name))))):
                        file = os.path.join(root, name)

                        # A link that leads nowhere is still handed on: it is refused, by name, where it is opened.
                        if (os.path.exists(file) and not os.path.isfile(file)):
                            if (irregular is not None):
                                irregular.append(file)
                        else:
                            found.append(file)

                if (len(found) > MAX_FILES):
                    raise InputError(f"{path} holds more than {MAX_FILES} files; name a narrower directory")
        else:
            found.append(path)

    return list(dict.fromkeys(found))


def load(paths: list[str],
         strict: bool = False,
         unread: collections.Counter | None = None,
         left_out: list | None = None) -> tuple:
    """
    `(events, configs, skipped)`: the ordered events of every events file and manifest, each configuration as
    `(name, document)`, and `(ref, reason)` for every line or file that could not be read. `unread` receives how many
    lines and rows of each kind were read and hold nothing a hunt uses, or belong to no agent. `left_out` is
    `(ref, reason)` for what a caller that expanded the directories itself left out of `paths`, which is skipped
    here as what this finds under a directory and does not open is.

    Raises
    ------
    InputError
        Under `strict`, for the first thing that could not be read. Otherwise only when nothing could be.
    """
    found = []
    configs = []
    skipped = []
    unread = collections.Counter() if unread is None else unread
    irregular = []
    files = expand(paths, irregular)

    def refuse(ref: str, reason: str):
        if (strict):
            raise InputError(f"{ref}: {reason}")

        skipped.append((ref, reason))

    for path in irregular:
        refuse(os.path.basename(path), NOT_A_FILE)

    for (ref, reason) in left_out or ():
        refuse(str(ref), str(reason))

    def read_rows(name: str, rows):
        lines = _Lines(unread)

        for (number, row) in rows:
            try:
                item = lines.row(row, f"{name}:{number}")
            except (ValueError, TypeError, AttributeError, OverflowError, RecursionError) as error:
                refuse(f"{name}:{number}", f"not a readable row ({type(error).__name__})")
                continue

            if (item is None):
                refuse(f"{name}:{number}", "a row that is not an endpoint event")
            else:
                found.extend(item)

    for path in files:
        name = os.path.basename(path)

        if (os.path.isdir(path)):
            configs.append((name, mcp_audit.carrier_document(path, None)))
            continue

        try:
            if (os.path.getsize(path) > MAX_BYTES):
                refuse(name, f"over {MAX_BYTES // (1024 * 1024)} MiB")
                continue

            if (path.lower().endswith(LINE_SUFFIXES)):
                problems = []
                lines = _Lines(unread)
                read = events.read_lines(path, problems, lines.read)
                lines.finish(read)
                found.extend(read)

                for (ref, reason) in problems:
                    refuse(ref, reason)

                continue

            if (path.lower().endswith(".csv")):
                if (_is_endpoint_csv(path)):
                    read_rows(name, _csv_rows(path))
                else:
                    refuse(name, "CSV, but not with the columns of an endpoint export")

                continue

            if (mcp_audit.is_rule_file(path)):
                if (os.path.getsize(path) > MAX_RULE_BYTES):
                    refuse(name, f"a rule file over {MAX_RULE_BYTES // 1024} KiB")
                    continue

                with open(path, encoding="utf-8", errors="replace") as handle:
                    configs.append((name, mcp_audit.rule_document(path, handle.read())))

                continue

            with open(path, encoding="utf-8-sig", errors="replace") as handle:
                document = json.load(handle)
        except InputError:
            raise
        except OSError as error:
            refuse(name, f"cannot be opened ({error.strerror or type(error).__name__})")
            continue
        except (ValueError, RecursionError, csv.Error):
            refuse(name, "neither JSON lines nor a JSON document" if not path.lower().endswith(".csv") else "not CSV")
            continue

        rows = endpoint.rows_of(document)

        if (rows is not None):
            read_rows(name, enumerate(rows, start=1))
            continue

        if (mcp_audit.servers_in(document) or mcp_audit.startup_commands_in(document)):
            configs.append((name, document))
        elif (_is_manifest(document)):
            try:
                found.extend(_manifest_events(document, path))
            except (ValueError, TypeError, OverflowError, RecursionError) as error:
                refuse(name, f"a tool manifest that could not be read ({type(error).__name__})")
        else:
            refuse(
                name,
                "JSON, but not an MCP configuration, a tool manifest, an endpoint export, or a file of hooks, "
                "folder-open tasks or container commands")

    if (files and not found and not configs and skipped and len(skipped) >= len(files)):
        raise InputError(f"nothing could be read: {skipped[0][0]}: {skipped[0][1]}")

    (found, outside) = endpoint.link(found)

    if (outside):
        unread["endpoint events outside any agent's process tree"] += outside

    return (events.order(found), configs, skipped)


def load_baseline(path: str | None) -> dict:
    """A tool baseline, `{server: {tool: digest}}`, as `hunt.py baseline` writes it; empty without a path."""
    if (not path):
        return {}

    try:
        with open(path, encoding="utf-8-sig") as handle:
            document = json.load(handle)
    except (ValueError, RecursionError) as error:
        raise InputError(f"{os.path.basename(path)} is not a tool baseline") from error

    if (not isinstance(document, dict) or not all(isinstance(tools, dict) for tools in document.values())):
        raise InputError(f"{os.path.basename(path)} is not a tool baseline")

    return document
