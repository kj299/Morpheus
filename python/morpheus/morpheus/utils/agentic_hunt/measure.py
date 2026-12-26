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
What the hunts' thresholds would report on a body of telemetry, as numbers and nothing else.

A threshold is only as good as the ordinary work it was set against, and ordinary work is in logs that hold
credentials, source and people's words. This reads them where they are and returns counts: how busy each session's
busiest minute was, how many files each read, what each window and score would report. No name, path, host, command
or text of the telemetry is in the result, and a test holds it to that, so a person can pass it on.

The numbers describe whatever was given. Where that is not known to be ordinary work, neither is what they call usual.
"""

import collections
import os

from . import catalog
from . import hunts
from . import inputs
from . import text_indicators

WINDOWS = (60, 300, 600, 1800, 3600, 7200)
"""The windows, in seconds, the sequence hunts are run over; the default is one of them."""

SCORES = range(text_indicators.LIKELY_SCORE, 11)
"""The indicator scores counted one by one. Nothing is reported below the first, whatever the threshold."""

PERCENTILES = (50, 75, 90, 95, 99, 100)
SEQUENCE_HUNTS = ("AAH-002", "AAH-003")
BATCH_BYTES = 128 * 1024 * 1024
"""How much is read at once. Weeks of session logs do not fit in memory, and a session is in few files."""


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _together(path: str) -> str:
    """What a file has to be read with. Claude Code keeps a session in `<id>.jsonl` and its subagents under `<id>/`."""
    (stem, _) = os.path.splitext(path)
    folder = os.path.dirname(path)

    while (os.path.dirname(folder) != folder):
        if (os.path.exists(f"{folder}.jsonl")):
            return folder

        folder = os.path.dirname(folder)

    return stem


def batches(paths: list[str]) -> list[list[str]]:
    """The files named, in groups small enough to read at once. Files of any kind but a session log are kept in one
    group, since the rows of one endpoint export can explain another's."""
    groups: dict = {}

    for path in inputs.expand(paths):
        groups.setdefault(_together(path) if path.lower().endswith(".jsonl") else "", []).append(path)

    found: list = []
    held = 0

    for group in groups.values():
        size = sum(map(_size, group))

        if (not found or held + size > BATCH_BYTES):
            found.append([])
            held = 0

        found[-1].extend(group)
        held += size

    return found


def _percentile(values: list, percent: int):
    """The value that `percent` of the sorted values are at or below."""
    return values[max(0, -(-len(values) * percent // 100) - 1)]


def _spread(values: list, default: int) -> dict:
    """How a number is spread over sessions, and how many sessions are above the default and so reported."""
    values = sorted(values)

    return {
        "default": default,
        "sessions": len(values),
        "above_default": sum(value > default for value in values),
        "percentiles": {
            str(percent): _percentile(values, percent)
            for percent in PERCENTILES
        } if values else {}
    }


def measure(paths: list[str]) -> dict:
    """The counts, for the files and directories named."""
    ctx = hunts.HuntContext()
    calls = []
    files = []
    scores: collections.Counter = collections.Counter()
    sequences = {window: collections.Counter() for window in WINDOWS}
    found: dict = {}
    read: collections.Counter = collections.Counter()
    failed = set()
    days = set()

    for batch in batches(paths):
        unread: collections.Counter = collections.Counter()

        try:
            (loaded, configs, skipped) = inputs.load(batch, unread=unread)
        except inputs.InputError:
            read["skipped"] += len(batch)
            continue

        read.update({
            "events": len(loaded),
            "configurations": len(configs),
            "skipped": len(skipped),
            "not_hunted": sum(unread.values()),
            "untimed": sum(event["ts"] is None for event in loaded)
        })
        days.update(event["ts"].date() for event in loaded if event["ts"] is not None)

        for (_, group) in hunts.sessions(loaded):
            read["sessions"] += 1
            (busiest, _, _) = hunts.busiest_minute(group)
            opened = len(hunts.files_read(group))

            if (busiest):
                calls.append(busiest)

            if (opened):
                files.append(opened)

        for event in loaded:
            if (event["type"] in ("tool_result", "document")):
                read["texts"] += 1
                result = text_indicators.assess(event["content"])

                if (result.level in ("suspicious", "likely")):
                    scores[min(result.score, SCORES[-1])] += 1

        for window in WINDOWS:
            ctx.window_seconds = window
            chosen = list(catalog.BY_ID) if window == hunts.HuntContext.window_seconds else list(SEQUENCE_HUNTS)
            failures: list = []
            findings = hunts.run_hunts(loaded, configs, ctx, chosen, failures=failures)
            failed.update(hunt_id for (hunt_id, _) in failures)
            sequences[window].update(finding.hunt_id for finding in findings if finding.hunt_id in SEQUENCE_HUNTS)

            if (len(chosen) > len(SEQUENCE_HUNTS)):
                for finding in findings:
                    found.setdefault(finding.hunt_id, collections.Counter())[finding.severity] += 1

    return {
        "note": "Counts only: nothing here is a name, a path, a host, a command or a text of the telemetry.",
        "read": {
            **{
                key: read[key]
                for key in ("events", "sessions", "texts", "configurations", "untimed", "skipped", "not_hunted")
            },
            "days": len(days)
        },
        "calls_per_minute": _spread(calls, ctx.calls_per_minute),
        "distinct_files": _spread(files, ctx.distinct_files),
        "window_seconds": {
            "default": hunts.HuntContext.window_seconds,
            "findings": {
                str(window): {
                    hunt_id: counts[hunt_id]
                    for hunt_id in SEQUENCE_HUNTS
                }
                for (window, counts) in sequences.items()
            }
        },
        "injection_threshold": {
            "default": ctx.injection_threshold,
            "texts": read["texts"],
            "reported_at": {
                # What a threshold of that score reports: every text scored there or above.
                str(score):
                    sum(count for (held, count) in scores.items() if held >= score)
                for score in SCORES
            }
        },
        "findings": {
            hunt_id: {
                severity: found[hunt_id][severity]
                for severity in catalog.SEVERITIES if found[hunt_id][severity]
            }
            for hunt_id in sorted(found)
        },
        "failed_hunts": sorted(failed)
    }
