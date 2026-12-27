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
What names a finding from one run to the next, and the list of those known to be harmless.

Each finding has two names, worked out from the telemetry and never from where it was read or when it was hunted:

- **`id`** (`F-...`) is this finding. Hunting the same telemetry again gives it again, whatever the file is called and
  whatever was added after it, and a sequence keeps it as it grows. A configuration finding (AAH-008) is the
  exception: the file is what it is about, so its name is part of the `id`. It is what a ticket should quote.
- **`pattern_id`** (`P-...`) is this and every finding like it: the same hunt over the same command, text, definition
  or set of credential and destination, in whatever session. It is what a nightly job's finding shares with the next
  night's. A finding of a credential, a call rate or a file count has none: the engine will not say that two
  credentials are the same one, and a rate is tuned with its threshold.

A **suppression** hides a finding by either name, and is built so that it cannot hide more than was looked at. It
names one finding or one exact pattern, with no wildcard. It holds up to a severity, so a sequence that gets worse is
reported again. It gives a reason, and it ends on a date unless it is told not to. What it hid is counted in every
result. A list that cannot be read whole is an error, since an entry half understood hides the wrong thing.

A credential is never part of a name: text is redacted before it is hashed.
"""

import collections
import datetime
import hashlib
import json
import os
import re

from . import catalog
from . import text_indicators

NAME = re.compile(r"[FP]-[0-9a-f]{32}")
MAX_REDACTED = 200_000
"""The longest text redacted before it is hashed. In one longer than this, no credential can be guessed at."""

ENTRY_KEYS = frozenset(["id", "up_to", "reason", "until", "added", "hunt_id", "summary"])
"""What an entry may hold. The last three are for the person who reads the list, and nothing is decided on them."""


class SuppressionError(ValueError):
    """A list of suppressions that cannot be used."""


def _held(value):
    """A value with every credential in it replaced by its kind and length."""
    if (isinstance(value, str)):
        return value if len(value) > MAX_REDACTED else text_indicators.redact(value)

    if (isinstance(value, dict)):
        return {str(key): _held(item) for (key, item) in value.items()}

    if (isinstance(value, (list, tuple, set, frozenset))):
        return [_held(item) for item in (sorted(value, key=str) if isinstance(value, (set, frozenset)) else value)]

    return value


def _name(kind: str, *parts) -> str:
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)

    return f"{kind}-{hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}"


def _deed(event: dict, command_of) -> list:
    """What an event did or said, without whose it was or when. One command is one deed, whether the tool call or the
    process it started is what was recorded."""
    command = command_of(event)

    if (command):
        return ["command", _held(command)]

    network = event["network"]

    return [
        event["type"],
        event["tool"],
        event["server"],
        _held(event["args"]),
        _held(event["content"]),
        [event["file"].get("op"), event["file"].get("path"), _held(event["file"].get("content"))],
        [network.get("dest_host"), network.get("dest_ip"), network.get("dest_port")],
        _held(event["auth"]),
        _held(event["tools"])
    ]


def _id(finding, first: dict | None, command_of) -> str:
    details = finding.details
    parts: list = [finding.hunt_id, sorted(details)]

    if (first is None):
        # A configuration has no event: it is its own pattern.
        return _name("F", *parts, finding.summary, finding.evidence, finding.basis, finding.refs)

    parts.extend([first["host"], "" if first["session_inferred"] else finding.session_id])

    # A rate or a count is one to a session, and its first event moves as the window does.
    if ("calls" in details or "files" in details):
        return _name("F", *parts)

    if (finding.hunt_id == "AAH-006"):
        return _name("F", *parts, details["tool"])

    # One event can be reported for two things: two tools of a list, two flags of a line, two hosts it sends to.
    which = [details.get(key) for key in ("server", "tool", "flag", "identity", "source", "where")]
    which.append(details.get("hosts") if details.get("same_command") else None)

    return _name("F", *parts, str(first["ts"]), _deed(first, command_of), which, finding.basis)


def _pattern(finding, events: list, command_of) -> str:
    details = finding.details
    hunt_id = finding.hunt_id

    if (hunt_id == "AAH-012" or "calls" in details or "files" in details):
        return ""

    if (hunt_id == "AAH-001"):
        basis = [_deed(events[0], command_of)]
    elif (hunt_id == "AAH-002"):
        # The text, and the whole of what followed it: another action after the same text is another pattern.
        followed = {json.dumps(_deed(event, command_of), sort_keys=True, default=str) for event in events[1:]}
        basis = [_deed(events[0], command_of), sorted(followed)]
    elif (hunt_id == "AAH-003"):
        basis = [details.get("same_command"), sorted(details["secret_paths"]), details["hosts"], details.get("grades")]
    elif (hunt_id in ("AAH-005", "AAH-008")):
        basis = [details["server"], details.get("tool"), details.get("check"), finding.evidence, finding.basis]
    elif (hunt_id in ("AAH-006", "AAH-007", "AAH-009")):
        basis = [details]
    else:
        basis = [_deed(events[0], command_of), details, finding.evidence]

    return _name("P", hunt_id, sorted(details), basis)


def identify(findings: list, events: list, command_of) -> None:
    """Gives each finding its `id` and `pattern_id`. `command_of` is `hunts.command_of`, handed in by its caller."""
    wanted = {ref for finding in findings for ref in finding.refs}
    by_ref = {event["ref"]: event for event in events if event["ref"] in wanted}

    for finding in findings:
        held = [by_ref[ref] for ref in finding.refs if ref in by_ref]
        finding.id = _id(finding, held[0] if held else None, command_of)
        finding.pattern_id = _pattern(finding, held, command_of) if held or finding.hunt_id == "AAH-008" else ""


# --- Suppressions ---------------------------------------------------------------------------------------------------


def _entry(entry, where: str) -> dict:
    """One entry, checked. Everything it says is understood, or none of the list is used."""
    if (not isinstance(entry, dict)):
        raise SuppressionError(f"{where} is not an object")

    unknown = sorted(set(entry) - ENTRY_KEYS)

    if (unknown):
        raise SuppressionError(f"{where} holds {text_indicators.clean(', '.join(map(str, unknown)), 80)}, which means "
                               "nothing here")

    if (not isinstance(entry.get("id"), str) or not NAME.fullmatch(entry["id"])):
        raise SuppressionError(f"{where} needs an id: the id or pattern_id of a finding")

    if (entry.get("up_to") not in catalog.SEVERITIES):
        raise SuppressionError(f"{where} needs up_to, the highest severity it hides: {', '.join(catalog.SEVERITIES)}")

    if (not isinstance(entry.get("reason"), str) or not entry["reason"].strip()):
        raise SuppressionError(f"{where} needs a reason")

    if (entry.get("until") is not None):
        try:
            datetime.date.fromisoformat(entry["until"])
        except (TypeError, ValueError) as error:
            raise SuppressionError(f"{where} has an until that is not a date such as 2027-03-31") from error

    return entry


def load(path: str) -> list:
    """The entries of a suppressions file, `{"suppressions": [...]}`."""
    name = text_indicators.clean(os.path.basename(path), 120)

    try:
        with open(path, encoding="utf-8-sig") as handle:
            document = json.load(handle)
    except (ValueError, RecursionError) as error:
        raise SuppressionError(f"{name} is not a list of suppressions") from error

    entries = document.get("suppressions") if isinstance(document, dict) else None

    if (not isinstance(entries, list)):
        raise SuppressionError(f"{name} is not a list of suppressions")

    checked = [_entry(entry, f"{name}, entry {place}") for (place, entry) in enumerate(entries, start=1)]
    twice = [held for (held, count) in collections.Counter(entry["id"] for entry in checked).items() if count > 1]

    if (twice):
        raise SuppressionError(f"{name} names {twice[0]} twice")

    return checked


def _over(entry: dict, today: datetime.date) -> bool:
    return entry.get("until") is not None and datetime.date.fromisoformat(entry["until"]) < today


def apply(findings: list, entries: list, today: datetime.date | None = None) -> tuple:
    """
    `(kept, report)`: the findings no entry hides, and what the entries did. An entry hides a finding of its name at
    or below `up_to`, up to and including the day `until`.
    """
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    by_name = {entry["id"]: entry for entry in entries}
    kept = []
    hidden: dict = {}
    worse = set()
    ended = set()

    for finding in findings:
        for name in (finding.id, finding.pattern_id):
            entry = by_name.get(name)

            if (entry is None):
                continue

            if (_over(entry, today)):
                ended.add(name)
            elif (catalog.SEVERITIES.index(finding.severity) > catalog.SEVERITIES.index(entry["up_to"])):
                worse.add(name)
            else:
                hidden.setdefault(name, []).append(finding)
                break
        else:
            kept.append(finding)

    severities = collections.Counter(finding.severity for found in hidden.values() for finding in found)

    return (
        kept,
        {
            "total": sum(severities.values()),
            "counts": dict(severities),
            "by_entry": [{
                "id": name,
                "findings": len(found),
                "hunt_id": found[0].hunt_id,
                "reason": text_indicators.clean(by_name[name]["reason"], 200)
            } for (name, found) in hidden.items()],  # Reported again, and why: the two ways an entry stops holding.
            "ended": sorted(ended),
            "outgrown": sorted(worse),
            "unused": len(set(by_name) - set(hidden) - ended - worse)
        })


def add(path: str,
        name: str,
        reason: str,
        result: dict,
        days: int | None = 90,
        today: datetime.date | None = None) -> dict:
    """
    Adds an entry for a finding of `result`, which is what a run returned, to the file at `path`, and returns it. An
    entry of the same name is replaced. The entry holds up to the severity the finding was looked at with.
    """
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    findings = result.get("findings") if isinstance(result, dict) else None
    named = [
        finding for finding in (findings if isinstance(findings, list) else [])
        if isinstance(finding, dict) and name in (finding.get("id"), finding.get("pattern_id"))
    ]

    if (not NAME.fullmatch(name) or not named):
        raise SuppressionError(f"no finding in those results is named {text_indicators.clean(name, 60)}")

    entry = {
        "id": name,
        "up_to": max((finding.get("severity") for finding in named), key=catalog.SEVERITIES.index),
        "reason": reason,
        "until": (today + datetime.timedelta(days=days)).isoformat() if days else None,
        "added": today.isoformat(),
        "hunt_id": named[0].get("hunt_id"),
        "summary": named[0].get("summary")
    }
    _entry(entry, "the new entry")
    entries = [held for held in (load(path) if os.path.exists(path) else []) if held["id"] != name] + [entry]
    # Written beside the file and moved into its place, so that a list is never left half written.
    partial = f"{path}.partial"

    with open(partial, "w", encoding="utf-8") as handle:
        json.dump({"suppressions": entries}, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    os.replace(partial, path)

    return entry
