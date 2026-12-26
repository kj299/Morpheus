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
Endpoint telemetry exported from an EDR, read as the `process`, `file` and `network` events the hunts share.

- **Microsoft Defender XDR**, advanced hunting: rows of `DeviceProcessEvents`, `DeviceNetworkEvents` and
  `DeviceFileEvents`, as the portal exports them to CSV, as the API returns them, or one JSON object to a line. The
  same tables in Microsoft Sentinel have the same columns, with `TimeGenerated`.
- **Elastic Common Schema**: process, network and file events from Elastic Defend, Winlogbeat's Sysmon module or
  anything else that writes ECS, nested or with dotted names, one to a line or as search hits.

An export holds everything an endpoint did, and the hunts are about what agents did. `link` works out each event's
ancestors from every process the files name, keeps the events that belong to an agent's process tree, and makes one
session of each tree: an export has no session of its own, and one for the whole machine would join a person's
browser to an agent's credential read. What it leaves out is counted, since an agent whose process is not known by
name (`hunts.AGENT_PROCESS`) is left out too.
"""

import re

from . import events
from . import hunts

MAX_DEPTH = 64
"""The most ancestors an event is given. The agent is looked for above them too, so that starting one shell from
another a hundred times does not take what the last one does out of the agent's session."""

LINEAGE = "lineage"
"""Where a converted event carries what its row says of its own process and that one's parents, until `link`."""

DEFENDER_FILE_OPS = {
    "FileCreated": "create", "FileModified": "modify", "FileRenamed": "rename", "FileDeleted": "delete"
}
ECS_FILE_OPS = {"creation": "create", "change": "modify", "deletion": "delete", "access": "read"}


def _text(value) -> str:
    return "" if value is None or isinstance(value, (dict, list)) else str(value)


def _join(folder: str, name: str) -> str:
    """A file's whole path. Defender's `FolderPath` is documented as the folder and holds the file's name as well."""
    if (not folder or not name or re.split(r"[/\\]", folder)[-1].lower() == name.lower()):
        return folder or name

    return folder.rstrip("/\\") + ("\\" if "\\" in folder else "/") + name


# --- Microsoft Defender XDR -----------------------------------------------------------------------------------------


def _defender_id(row: dict, prefix: str) -> str:
    """A process by its number and the second it started, since numbers are used again."""
    number = _text(row.get(f"{prefix}Id"))

    if (number in ("", "0")):
        return ""

    started = events.parse_time(row.get(f"{prefix}CreationTime"))

    return f"{number}@{started.replace(microsecond=0).isoformat()}" if started else number


def _defender(row: dict) -> tuple:
    action = _text(row.get("ActionType"))
    account = _text(row.get("InitiatingProcessAccountName") or row.get("AccountName"))
    base = {
        "ts": row.get("Timestamp") or row.get("TimeGenerated"),
        "host": _text(row.get("DeviceName") or row.get("DeviceId")),
        "principal": account
    }
    actor = (_defender_id(row, "InitiatingProcess"),
             _join(_text(row.get("InitiatingProcessFolderPath")), _text(row.get("InitiatingProcessFileName"))),
             _text(row.get("InitiatingProcessCommandLine")))
    parent = (_defender_id(row, "InitiatingProcessParent"), _text(row.get("InitiatingProcessParentFileName")), "")
    path = _join(_text(row.get("FolderPath")), _text(row.get("FileName")))

    if (action == "ProcessCreated" or (not action and row.get("ProcessCommandLine"))):
        own = (_defender_id(row, "Process"), path, _text(row.get("ProcessCommandLine")))

        return ({**base, "type": "process"}, [own, actor, parent])

    if (action.startswith("Connection") or action.endswith("ConnectionInspected")
            or (not action and (row.get("RemoteUrl") or row.get("RemoteIP")))):
        remote = _text(row.get("RemoteUrl"))
        network = {
            # A URL here comes with or without its scheme.
            "dest_host":
                re.sub(r"^[a-z][a-z0-9+.-]{0,15}://", "", remote, flags=re.I).split("/", 1)[0].split(":", 1)[0],
            "dest_ip":
                _text(row.get("RemoteIP")),
            "dest_port":
                row.get("RemotePort")
        }

        return ({**base, "type": "network", "network": network}, [actor, parent])

    if (action in DEFENDER_FILE_OPS):
        return ({**base, "type": "file", "file": {"path": path, "op": DEFENDER_FILE_OPS[action]}}, [actor, parent])

    return (f"defender {action or 'row of another table'}", None)


# --- Elastic Common Schema ------------------------------------------------------------------------------------------


def _field(record: dict, name: str):
    """A field by its dotted name, whether the record nests it, writes the dots, or does both."""
    parts = name.split(".")

    for cut in range(len(parts), 0, -1):
        key = ".".join(parts[:cut])

        if (key in record):
            if (cut == len(parts)):
                return record[key]

            if (isinstance(record[key], dict)):
                found = _field(record[key], ".".join(parts[cut:]))

                if (found is not None):
                    return found

    return None


def _first(record: dict, *names: str) -> str:
    """The first of the fields that has a value. A search returns every field as a list."""
    for name in names:
        value = _field(record, name)
        value = value[0] if isinstance(value, list) and value else value

        if (_text(value)):
            return _text(value)

    return ""


def _all(record: dict, name: str) -> list:
    value = _field(record, name)

    return [_text(item) for item in value] if isinstance(value, list) else [_text(value)] if _text(value) else []


def _ecs_process(record: dict, prefix: str) -> tuple:
    return (_first(record, f"{prefix}.entity_id") or _first(record, f"{prefix}.pid"),
            _first(record, f"{prefix}.executable", f"{prefix}.name"),
            _first(record, f"{prefix}.command_line") or " ".join(_all(record, f"{prefix}.args")))


def _ecs(record: dict) -> tuple:
    # A CSV export writes a field's several values in one cell.
    (categories, types) = ([part.strip() for text in _all(record, name) for part in text.split(",")]
                           for name in ("event.category", "event.type"))
    action = _first(record, "event.action")
    base = {
        "ts": _first(record, "@timestamp"),
        "host": _first(record, "host.name", "host.hostname", "agent.name"),
        "principal": _first(record, "user.name")
    }
    chain = [_ecs_process(record, "process"), _ecs_process(record, "process.parent")]

    # A fork is the parent's command line once more; what the child then runs is an event of its own.
    if ("process" in categories and "start" in types and action != "fork"):
        return ({**base, "type": "process"}, chain)

    if ("network" in categories and _first(record, "network.direction") not in ("ingress", "inbound")
            and _first(record, "destination.domain", "destination.ip", "url.domain", "dns.question.name")):
        network = {
            "dest_host": _first(record, "destination.domain", "url.domain", "dns.question.name"),
            "dest_ip": _first(record, "destination.ip"),
            "dest_port": _first(record, "destination.port"),
            "bytes_out": _first(record, "source.bytes")
        }

        return ({**base, "type": "network", "network": network}, chain)

    if ("file" in categories and _first(record, "file.path")):
        op = next((ECS_FILE_OPS[name] for name in types if name in ECS_FILE_OPS), "")
        op = "rename" if action == "rename" else op

        if (op):
            return ({**base, "type": "file", "file": {"path": _first(record, "file.path"), "op": op}}, chain)

    return (f"ecs {'/'.join(categories) or 'event'} {action}".rstrip(), None)


# --- Both -----------------------------------------------------------------------------------------------------------


def recognize(record: dict):
    """The function that reads a row, or `None` for a row of neither kind."""
    if ("ProcessCommandLine" in record or "InitiatingProcessFileName" in record
            or "InitiatingProcessCommandLine" in record):
        return _defender

    if ("@timestamp" in record and (_field(record, "event.category") is not None)):
        return _ecs

    return None


def unwrap(record: dict) -> dict:
    """A search hit's own document."""
    return record["_source"] if isinstance(record.get("_source"), dict) else record


def convert(record: dict, ref: str) -> dict | str | None:
    """
    The event of one exported row, for `link` to finish; the name of its kind, for a row of a kind the hunts have no
    use for; `None` for a row of neither product.
    """
    record = unwrap(record)
    reader = recognize(record)

    if (reader is None):
        return None

    (row, lineage) = reader(record)

    if (lineage is None):
        return row

    event = events.normalize(row, ref)
    event[LINEAGE] = lineage

    return event


def rows_of(document) -> list | None:
    """The rows of an exported JSON document: a list of them, an API's `Results`, or a search's hits."""
    if (isinstance(document, dict)):
        hits = document.get("hits")
        document = next((document[key] for key in ("Results", "results") if isinstance(document.get(key), list)),
                        hits.get("hits") if isinstance(hits, dict) else None)

    if (not isinstance(document, list) or not document):
        return None

    known = any(isinstance(row, dict) and recognize(unwrap(row)) for row in document[:20])

    return document if known else None


def column(name: str) -> str:
    """A CSV column's name. Some exports write the time zone after it."""
    return re.sub(r"\s{0,3}\[UTC\]$", "", (name or "").strip("\ufeff\" "))


def _is_agent(image: str, cmdline: str) -> bool:
    """Whether a process is an agent's own: by its program, or by the script an interpreter was started with. Not by
    any later word, since a folder can be named `claude`."""
    return any(hunts.AGENT_PROCESS.search(text) for text in (image, " ".join(cmdline.split(None, 3)[:3])) if text)


def _ancestry(host: str, lineage: list, known: dict) -> list:
    """`(id, image, command line)` for a process and each ancestor, as far as the row and the other rows say."""
    chain = []
    seen = set()
    (process, rest) = (lineage[0], lineage[1:])

    while (process is not None and len(chain) < MAX_DEPTH):
        (identity, image, cmdline) = process
        (known_image, known_cmdline, parent) = known.get((host, identity),
                                                         ("", "", None)) if identity else ("", "", None)
        chain.append((identity, max(image, known_image, key=len), max(cmdline, known_cmdline, key=len)))
        seen.add(identity)
        process = None

        # The row's own word for the parent, where it has one; another row's, where it only leaves a gap.
        if (rest and any(rest[0])):
            (process, rest) = (rest[0], rest[1:])
            process = (process[0] or parent or "", *process[1:])
        elif (parent):
            (process, rest) = ((parent, "", ""), [])

        if (process is not None and process[0] and process[0] in seen):
            break

    return chain


class _Agents:
    """The outermost agent at or above each process the rows name, worked out once for each."""

    def __init__(self, known: dict):
        self._known = known
        self._found: dict = {}

    def above(self, key: tuple) -> tuple | None:
        """`(id, image, command line)` of the outermost agent at or above the process `(host, id)`."""
        path = []
        seen = set()

        while (key in self._known and key not in self._found and key not in seen):
            seen.add(key)
            path.append(key)
            key = (key[0], self._known[key][2])

        agent = self._found.get(key)

        for held in reversed(path):
            (image, cmdline, _) = self._known[held]
            agent = agent or ((held[1], image, cmdline) if _is_agent(image, cmdline) else None)
            self._found[held] = agent

        return agent


def link(found: list[dict]) -> tuple:
    """
    `(events, outside)`: the events with every exported one placed in the session of the agent whose process tree it
    belongs to, and how many exported ones belong to none and are left out. Other events are returned as they are.
    """
    known: dict = {}

    for event in found:
        chain = event.get(LINEAGE) or []

        for (place, (identity, image, cmdline)) in enumerate(chain):
            if (not identity):
                continue

            parent = chain[place + 1][0] if place + 1 < len(chain) else None
            before = known.get((event["host"], identity), ("", "", None))
            # A row names a parent's parent by file name only: the fullest of what the rows say is kept.
            known[(event["host"],
                   identity)] = (max(image, before[0], key=len), max(cmdline, before[1], key=len), before[2] or parent)

    kept = []
    outside = 0
    agents = _Agents(known)

    for event in found:
        if (LINEAGE not in event):
            kept.append(event)
            continue

        host = event["host"]
        chain = _ancestry(host, event.pop(LINEAGE), known)
        # For a process, the ones above it; for a file or a connection, the process that made it too.
        above = chain[1:] if event["type"] == "process" else chain
        higher = agents.above((host, chain[-1][0])) if len(chain) > 1 or event["type"] != "process" else None
        # The outermost: an agent started by an agent works in the session of the first.
        agent = higher or next((process for process in reversed(chain) if _is_agent(*process[1:])), None)

        if (agent is None):
            outside += 1
            continue

        (_, image, cmdline) = chain[0]
        event["process"] = {
            "image": image,
            "cmdline": cmdline,
            "parent_image": chain[1][1] if len(chain) > 1 else "",
            "ancestors": [name for (_, name, _) in chain[1:] if name],
            "agent_lineage": higher is not None or any(_is_agent(*process[1:]) for process in above)
        }
        program = re.split(r"[/\\]", agent[1])[-1] or "agent"
        event["session_id"] = f"{program} {agent[0] or '(process unknown)'} on {host}"
        event["session_inferred"] = False
        kept.append(event)

    return (kept, outside)
