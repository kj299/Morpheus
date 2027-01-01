#!/usr/bin/env python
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
Turns `gpu_conformance.sh`'s streamed pytest output into the JSON artifact that run reports.

A module rather than a heredoc inside the shell script, because this parser has now been wrong twice and a
parser nobody can test is a parser that will be wrong a third time. The first version read `-q` output and
reported `"counts": {}, "failures": []` for a run that had crashed. The second read verbose output with a regex
that stopped at the first space, so every parametrized test whose identifier contains one -- a saved search
called `R-D-L5-004 - Multi-factor fatigue`, an entity key case called `[   ]` -- ran, passed, and was not
counted. Fifteen of them. The artifact said `"verdict": "passed"` while silently dropping tests, which is the
same failure the whole script exists to prevent, wearing its third hat.

The third time was the terminal width. pytest prints the outcome on the line after the identifier when the
identifier does not fit, and the marked tier's identifiers all carry a `[gpu_mode]` suffix -- so on a narrow
terminal every single line wrapped, nothing matched, and a tier of 379 passing tests parsed as zero. The runner
now pins `COLUMNS`, and this reads a wrapped outcome as well, because pinning an environment variable is a thing
that can be overridden and the parser should not depend on it.

**The counts are reconciled against what was collected.** That is the general repair rather than a better regex:
a counter that can quietly drop a test is untrustworthy however carefully its pattern is written, so the number
it produces is checked against the number pytest said it would run, and a mismatch is a failed verdict with the
difference named. A regex can be wrong again -- it has been, three times now -- and each time the reconciliation
is what said so out loud.
"""

import datetime
import json
import os
import re
import subprocess
import sys
import typing

OUTCOMES = ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS")

SUMMARY_TOTALS = re.compile(r"^=+ (?P<body>\d+ \w+(?:, \d+ \w+)*)(?: in [\d.]+s.*|=*)$")
"""pytest's own final tally, which is the authority whenever the run got far enough to write one.

Reading the streamed lines and adding them up is what a run that *died* needs, and it is what this did
exclusively for three revisions. It is the wrong default. A test that spawns a subprocess puts the subprocess's
own pytest output into the log, so names repeat and the addition counts tests that never existed while real ones
go unattributed -- on the run that exposed this, two phantoms and three orphans cancelled to an off-by-one.
pytest already knows the answer and prints it. Ask it, and fall back to counting only when there is no answer to
ask for."""

TALLY = re.compile(r"(?P<count>\d+) (?P<outcome>passed|failed|error|errors|skipped|xfailed|xpassed|deselected)")

MAX_NAMED = 20
"""Unaccounted tests named in the artifact before it stops listing them.

A run that lost one test needs the name; a run that lost four hundred needs the number and a look at the log,
not four hundred lines of JSON. The count is never truncated -- only the list is."""

TEST_LINE = re.compile(r"^(?P<name>\S+::.*?)\s+(?P<outcome>" + "|".join(OUTCOMES) + r")\b")
"""One streamed verbose line.

`.*?` rather than `\\S+` after the `::`, because a parametrized identifier can contain spaces and the whole point
of reading the streamed lines is that they survive a process that dies before writing a summary. The outcome word
is what terminates the name, and it is anchored on a word boundary so a test whose parameter happens to contain
the text of an outcome does not truncate its own name.
"""

STARTED_LINE = re.compile(r"^\S+::")
"""A line that begins with a test identifier.

pytest's end-of-run summary writes `FAILED tests/x::test_y`, outcome first, which this deliberately does not
match: those are a second report of tests already counted, and counting them twice would break the
reconciliation in the direction that hides a drop.
"""

END_OF_PROGRESS = re.compile(r"^=+ (?:FAILURES|ERRORS|warnings summary|short test summary info) =+$")
"""The first of pytest's end-of-run sections, after which no line is a test starting.

The warnings summary lists the tests that warned by bare identifier, one per line, with no outcome after it --
exactly the shape of a test that started and never finished. Read as progress, the last test to warn became the
test the run "died in", on a run that had finished and printed its tally: the 2026-10-03 artifact named a passing
transport test as the place a clean run stopped. Progress ends where these sections begin.
"""

WRAPPED_OUTCOME = re.compile(r"^(?P<outcome>" + "|".join(OUTCOMES) + r")\b(?P<rest>.*)$")
"""An outcome standing alone on its own line, which is where pytest puts it when the identifier did not fit.

Only consumed when a name is waiting for one and the rest of the line names no test, which is what separates it
from the end-of-run summary's `FAILED tests/x::test_y`. Counting a summary line would inflate the total in the
direction that hides a drop, so the discriminator matters more than the convenience.
"""


def summarize(text: str, collected: typing.Optional[int] = None, collected_names: typing.Optional[list] = None) -> dict:
    """
    Read the streamed per-test lines rather than the summary, so an aborted run still says what happened.

    A summary is written once, at the end. A run that dies partway through has no end.

    Parameters
    ----------
    text : str
        The captured pytest output.
    collected : int, optional
        How many tests pytest said it would run. When given, the parsed total is checked against it and any
        difference is reported as `unaccounted`, which fails the verdict.
    collected_names : list, optional
        What pytest said it would run, by name. A count says a run does not add up; the names say which test it
        does not add up by, which is the difference between a verdict and an investigation. Reported as
        `unaccounted_names`, capped so a wholesale loss does not write a thousand-line artifact.

    Returns
    -------
    dict
        `counts` per outcome, `failures`, `died_in`, and the reconciliation.
    """
    counts: dict = {}
    failures = set()
    reported = set()
    died_in = None

    def record(name: str, outcome: str) -> None:
        counts[outcome.lower()] = counts.get(outcome.lower(), 0) + 1
        reported.add(name)

        if (outcome in ("FAILED", "ERROR")):
            failures.add(name)

    for line in text.splitlines():
        if (END_OF_PROGRESS.match(line.strip())):
            break

        if (not STARTED_LINE.match(line)):
            wrapped = WRAPPED_OUTCOME.match(line)

            # An outcome alone on a line belongs to the identifier above it, which pytest put on its own line
            # because it did not fit the terminal. `died_in` is that identifier: it is set for a name with no
            # outcome yet, which is precisely the state a wrapped line resolves. `::` in the rest of the line
            # means this is the end-of-run summary re-reporting a test, not a wrap.
            if (wrapped is not None and died_in is not None and "::" not in wrapped.group("rest")):
                record(died_in, wrapped.group("outcome"))
                died_in = None

            continue

        match = TEST_LINE.match(line)

        if (match is None):
            # A test line with no outcome on it. Either the process died here, the outcome wrapped onto the next
            # line, or the parser cannot read it -- and they are told apart by what follows: an outcome resolves
            # the wrap, and anything reporting an outcome afterwards means the run continued past this point.
            died_in = line.strip()
            continue

        record(match.group("name"), match.group("outcome"))
        died_in = None

    result = {"counts": counts, "failures": sorted(failures), "died_in": died_in}

    # pytest's own tally wins where it exists. `deselected` is dropped: those tests were never going to run, and
    # the collected count this reconciles against already excludes them.
    for line in reversed(text.splitlines()):
        totals = SUMMARY_TOTALS.match(line.strip())

        if (totals is None):
            continue

        tallied = {match.group("outcome"): int(match.group("count")) for match in TALLY.finditer(totals.group("body"))}
        tallied.pop("deselected", None)

        if (tallied):
            counts = {("error" if outcome == "errors" else outcome): value for (outcome, value) in tallied.items()}
            result["counts"] = counts
            result["counted_from"] = "pytest's summary"

        break

    expected = len(collected_names) if collected_names is not None else collected

    if (expected is not None):
        result["collected"] = expected
        result["unaccounted"] = expected - sum(counts.values())

        # Names only where they are evidence. They come from the streamed lines, which repeat and orphan
        # themselves when a test spawns a subprocess -- so once the tally reconciles, a name-level mismatch is
        # this parser's noise rather than a missing test, and printing it would send someone looking for a gap
        # that is not there. When the numbers genuinely do not add up, the names are where to start.
        if (result["unaccounted"] != 0 and collected_names is not None):
            missing = [name for name in collected_names if name not in reported]
            result["unaccounted_names"] = missing[:MAX_NAMED] + ([f"... and {len(missing) - MAX_NAMED} more"]
                                                                 if len(missing) > MAX_NAMED else [])

    return result


def describe(status: int) -> str:
    """A shell exit code, in words. 134 is SIGABRT, which is what a device stage crashing looks like from here."""
    if (status == 0):
        return "exited cleanly"

    if (status > 128):
        return f"killed by signal {status - 128}" + (" (SIGABRT: a crash, not a test failure)" if status == 134 else "")

    return f"exited {status}"


def read_collected(path: str) -> typing.Optional[list]:
    """The names pytest said it would run, from a `--collect-only` capture. `None` when there is no such file."""
    try:
        with open(path, encoding="utf-8") as handle:
            return [line.strip() for line in handle if "::" in line]
    except OSError:
        return None


def tier(log: str,
         status: int,
         collected: typing.Optional[int] = None,
         collected_path: typing.Optional[str] = None) -> dict:
    """One tier's section of the artifact, read from its log."""
    try:
        with open(log, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return {"outcome": describe(status), "note": f"no log at {log}"}

    names = read_collected(collected_path) if collected_path else None

    return {"outcome": describe(status), **summarize(text, collected, names), "log": log}


def is_clean(section: dict) -> bool:
    """
    Whether a tier reported a result worth calling a pass.

    Five separate things, because each has been the whole story at least once: there is a log to read at all,
    it reported some tests, the process exited zero, nothing it reported was a failure, and every test it
    collected is accounted for. A run that exits zero having lost fifteen tests is not a pass, and neither is one
    whose log went missing -- an absent section has no failures in it, which is not the same as having none.
    """
    if ("note" in section or not section.get("counts")):
        return False

    return (section.get("outcome") == "exited cleanly" and not section.get("failures")
            and section.get("died_in") is None and section.get("unaccounted", 0) == 0)


WORK_VARIABLE = "GPU_CONFORMANCE_WORK"
"""The environment variable naming the directory `gpu_conformance.sh` wrote this run's logs to."""


def work_file(name: str) -> str:
    """
    Where one of a run's files is: in the directory `gpu_conformance.sh` made for the run and exported as
    `GPU_CONFORMANCE_WORK`. The runner wrote them to `/tmp` under fixed names once, where any user of the machine
    could put a file of the same name first and have it read as the run's own. `/tmp` is still where a report run
    by hand, with the variable unset, looks.
    """
    return os.path.join(os.environ.get(WORK_VARIABLE) or "/tmp", name)


CPP_SKIPPED = "skipped"
CPP_LOG = "gpu_conformance_cpp.log"


def cpp_tier(source: str) -> dict:
    """
    The C++ tier's section: what `cpp_tests.py` wrote, or why there is nothing to read.

    `source` is the result file `fork_cpp.sh --result` wrote, or `CPP_SKIPPED` when the run was told to leave the
    tier out. A file that is not there is a build that failed before any test ran, and is reported as that.
    """
    if (source == CPP_SKIPPED):
        return {"skipped": "SKIP_CPP_TESTS=1: the C++ tests were not built or run"}

    try:
        with open(source, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {"note": f"no result at {source}: the build failed before the tests ran; see {work_file(CPP_LOG)}"}


def cpp_is_clean(section: dict) -> bool:
    """Whether the C++ tier holds the verdict up: it passed, or the run said outright that it was left out."""
    if ("skipped" in section):
        return True

    counts = section.get("counts") or {}

    return (section.get("exit_status") == 0 and counts.get("passed", 0) > 0 and counts.get("failed", 0) == 0
            and not section.get("failures") and not section.get("unaccounted"))


def _head_commit() -> typing.Optional[str]:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)

    return result.stdout.strip() if result.returncode == 0 else None


def main() -> int:
    if (len(sys.argv) != 10):
        print(
            f"usage: {sys.argv[0]} ARTIFACT DEVICE MARKED_SELECTED MARKED_STATUS UNMARKED_SELECTED "
            f"UNMARKED_STATUS RUN_WIDER WIDER_STATUS CPP_RESULT",
            file=sys.stderr)
        return 2

    (path,
     device,
     marked_selected,
     marked_status,
     unmarked_selected,
     unmarked_status,
     run_wider,
     wider_status,
     cpp_result) = sys.argv[1:10]

    marked = tier(work_file("gpu_conformance_marked.log"),
                  int(marked_status),
                  int(marked_selected),
                  work_file("gpu_conformance_marked_collected.txt"))
    unmarked = tier(work_file("gpu_conformance_unmarked.log"),
                    int(unmarked_status),
                    int(unmarked_selected),
                    work_file("gpu_conformance_unmarked_collected.txt"))

    cpp = cpp_tier(cpp_result)

    report = {
        "verdict":
            "passed" if (is_clean(marked) and is_clean(unmarked) and cpp_is_clean(cpp)) else "failed",
        "at":
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device":
            device,
        # What the verdict describes: `gpu_verdict.py` counts the commits after it that change the GPU path.
        "commit":
            _head_commit(),
        "gpu_mode":
            marked,
        "unmarked_gpu_coverage":
            unmarked,  # The kept C++ core's own tests, built from this checkout and run on the device.
        "cpp_tests":
            cpp,
        # Context, not verdict. Upstream stages reading upstream fixtures; a failure here is a report to make
        # upstream, not a reason to hold this fork.
        "wider_upstream_suite":
            (tier(work_file("gpu_conformance_wider.log"), int(wider_status)) if run_wider == "1" else {
                "skipped": "test fixtures are unfetched Git LFS pointers"
            }),
    }

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    print(json.dumps(report, indent=2))

    return 0 if report["verdict"] == "passed" else 1


if (__name__ == "__main__"):
    sys.exit(main())
