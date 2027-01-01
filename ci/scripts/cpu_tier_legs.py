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
Which leg of the fork's CI runs which test file of the CPU tiers.

The CPU tiers were one pytest run of every file `ci/scripts/gpu_conformance.sh` names in `TARGETS` and `UNMARKED`,
and took 25 minutes of a 27 minute job. `.github/workflows/fork-cpu.yaml` now runs them as `LEGS` jobs beside each
other, and this module decides which file goes to which. It is the one place that reads the list and the one place
that splits it, so a leg cannot be given a list nobody checked:

- The list is the two arrays of `gpu_conformance.sh`, read whole. A line in them that is not a test file is an
  error, and so is a file named twice.
- Every file goes to exactly one leg. A file is placed by the seconds recorded for it in
  `ci/artifacts/cpu_tier_seconds.json`: the slowest first, each into the leg that holds the least so far. The same
  list and the same record give the same legs on every machine.
- A file with no recorded time still runs. It is placed after the recorded ones, counted as an average file, so
  adding a test file moves no measured file to another leg and nobody has to edit a list for it. `files` names the
  unrecorded files in a warning.
- A recorded name that is no longer in the list (a renamed or removed file) changes nothing about what runs: the
  file under its new name is an unrecorded file. It is reported by `plan`, and
  `tests/morpheus/determinism/test_cpu_tier_legs.py` fails on it, because a record that describes files which do
  not exist is how a balance goes wrong with nobody told.

    cpu_tier_legs.py files [LEG]         the test files of one leg, one per line; of every leg without LEG
    cpu_tier_legs.py plan                each leg's files and recorded seconds, and what the record does not cover
    cpu_tier_legs.py report JUNIT.xml    what a run measured for each file, for the job's log and summary
    cpu_tier_legs.py record REPORT...    rewrite the record from JUnit reports or from job logs holding `report`'s
                                         lines, keeping what the reports do not cover
"""

import argparse
import json
import os
import re
import sys
import typing
import xml.etree.ElementTree

LEGS = 8
"""How many jobs the tiers are split across. The workflow's matrix lists exactly 1 to this; a test holds it to."""

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RUNNER = os.path.join("ci", "scripts", "gpu_conformance.sh")
RECORD = os.path.join("ci", "artifacts", "cpu_tier_seconds.json")
ARRAYS = ("TARGETS", "UNMARKED")
MEASURED = "cpu-tier-seconds"
"""What starts each line `report` prints for a file, so `record` can find the lines in a job's log."""

MEASURED_LINE = re.compile(rf"{MEASURED}\t(?P<file>tests/\S+\.py)\t(?P<seconds>\d+(?:\.\d+)?)\s*$")


class SplitError(Exception):
    """The list or the record cannot be read as what this module needs."""


def tier_files(root: str = REPO_ROOT) -> list[str]:
    """Every test file the tiers name, in the order `gpu_conformance.sh` names them."""
    with open(os.path.join(root, RUNNER), encoding="utf-8") as handle:
        text = handle.read()

    files = []

    for name in ARRAYS:
        match = re.search(rf"^{name}=\((.*?)^\)", text, re.MULTILINE | re.DOTALL)

        if (match is None):
            raise SplitError(f"{name} is not an array in {RUNNER} any more")

        for line in match.group(1).splitlines():
            entry = line.strip()

            if (not entry or entry.startswith("#")):
                continue

            if (re.fullmatch(r"tests/[\w./-]+\.py", entry) is None):
                raise SplitError(f"{name} in {RUNNER} holds {entry!r}, which is not one test file")

            files.append(entry)

    if (not files):
        raise SplitError(f"{RUNNER} names no test file")

    twice = sorted({entry for entry in files if files.count(entry) > 1})

    if (twice):
        raise SplitError(f"{RUNNER} names these files twice: {', '.join(twice)}")

    return files


def recorded_seconds(root: str = REPO_ROOT) -> dict[str, float]:
    """The seconds recorded for each file, by name."""
    path = os.path.join(root, RECORD)

    try:
        with open(path, encoding="utf-8") as handle:
            seconds = json.load(handle)["seconds"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SplitError(f"{RECORD} cannot be read as a record of seconds: {type(error).__name__}") from error

    if (not isinstance(seconds, dict)):
        raise SplitError(f"{RECORD}: `seconds` is not a table of files")

    for (name, value) in seconds.items():
        # A boolean is a number to Python, and is not a time.
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf")):
            raise SplitError(f"{RECORD}: the seconds of {name} are {value!r}")

    return {name: float(value) for (name, value) in seconds.items()}


def split(files: list[str], seconds: dict[str, float], legs: int = LEGS) -> list[list[str]]:
    """The files of each leg: every file in exactly one, each leg in the list's own order."""
    if (legs < 1):
        raise SplitError(f"{legs} legs")

    recorded = [name for name in files if name in seconds]
    unrecorded = [name for name in files if name not in seconds]
    # An unrecorded file counts as an average one. With nothing recorded every file counts the same.
    average = sum(seconds[name] for name in recorded) / len(recorded) if recorded else 1.0
    weight = {name: seconds.get(name, average) for name in files}

    # The recorded files first, slowest first, then the unrecorded by name: a new file is placed last and moves
    # nothing that was placed before it.
    order = sorted(recorded, key=lambda name: (-weight[name], name)) + sorted(unrecorded)
    load = [0.0] * legs
    leg_of = {}

    for name in order:
        lightest = min(range(legs), key=lambda leg: (load[leg], leg))
        leg_of[name] = lightest
        load[lightest] += weight[name]

    return [[name for name in files if leg_of[name] == leg] for leg in range(legs)]


def unrecorded_files(files: list[str], seconds: dict[str, float]) -> list[str]:
    """Listed files with no recorded time: they run, placed as average files."""
    return sorted(name for name in files if name not in seconds)


def stale_records(files: list[str], seconds: dict[str, float]) -> list[str]:
    """Recorded names the list no longer holds: files renamed or removed since they were measured."""
    return sorted(name for name in seconds if name not in files)


def leg_files(leg: int, root: str = REPO_ROOT) -> list[str]:
    """The files of leg `leg`, counted from 1."""
    if (not 1 <= leg <= LEGS):
        raise SplitError(f"there is no leg {leg}: the legs are 1 to {LEGS}")

    files = split(tier_files(root), recorded_seconds(root))[leg - 1]

    if (not files):
        raise SplitError(f"leg {leg} of {LEGS} holds no file: there are fewer files than legs")

    return files


def measured_seconds(files: list[str], report: str) -> tuple[dict[str, float], dict[str, int]]:
    """What a report holds for each listed file: its tests' seconds, and how many tests it has there.

    `report` is a JUnit report as pytest writes it, or text holding the lines `render_report` prints, which is what
    a job's log is. A test's time is its setup, call and teardown; a file's is the sum over its tests.
    """
    seconds = {}
    tests = {}

    if (report.lstrip().startswith("<")):
        modules = {name[:-len(".py")].replace("/", "."): name for name in files}

        try:
            cases = list(xml.etree.ElementTree.fromstring(report).iter("testcase"))
        except xml.etree.ElementTree.ParseError as error:
            raise SplitError(f"not a JUnit report: {error}") from error

        for case in cases:
            # pytest names a test's class as its file's path in dots, with the test's own class after it.
            parts = (case.get("classname") or "").split(".")
            name = next((modules[".".join(parts[:end])]
                         for end in range(len(parts), 0, -1) if ".".join(parts[:end]) in modules),
                        None)

            if (name is not None):
                seconds[name] = seconds.get(name, 0.0) + float(case.get("time") or 0.0)
                tests[name] = tests.get(name, 0) + 1
    else:
        for line in report.splitlines():
            match = MEASURED_LINE.search(line)

            if (match is not None and match["file"] in files):
                seconds[match["file"]] = float(match["seconds"])
                tests[match["file"]] = tests.get(match["file"], 0) + 1

    return ({name: round(value, 2) for (name, value) in seconds.items()}, tests)


def render_report(files: list[str], recorded: dict[str, float], report: str) -> tuple[list[str], str]:
    """The lines for a job's log, one per measured file, and a paragraph for its summary."""
    (seconds, tests) = measured_seconds(files, report)
    lines = [f"{MEASURED}\t{name}\t{seconds[name]:.2f}" for name in files if name in seconds]
    before = sum(recorded.get(name, 0.0) for name in seconds)
    summary = (f"{len(seconds)} test files, {sum(tests.values())} tests: {sum(seconds.values()):.0f} seconds "
               f"in the tests themselves, {before:.0f} recorded for the same files in `{RECORD}`.\n")

    return (lines, summary)


def render_plan(files: list[str], seconds: dict[str, float]) -> str:
    """Each leg's files and recorded seconds, and what the record does not cover."""
    legs = split(files, seconds)
    lines = [f"{len(files)} test files in {LEGS} legs"]

    for (number, names) in enumerate(legs, start=1):
        known = sum(seconds[name] for name in names if name in seconds)
        unknown = sum(1 for name in names if name not in seconds)
        lines.append(f"leg {number}: {len(names)} files, {known:.0f} recorded seconds" +
                     (f", {unknown} files with none" if unknown else ""))

    for (title, names) in (("no recorded time (they run, placed as average files)", unrecorded_files(files, seconds)),
                           ("recorded and no longer in the list", stale_records(files, seconds))):
        if (names):
            lines.append(f"{title}:")
            lines += [f"  {name}" for name in names]

    return "\n".join(lines) + "\n"


def write_record(root: str, seconds: dict[str, float], measured: str):
    """Write the record: the files by name, so a change to it reads as the lines that changed."""
    content = {"measured": measured, "seconds": dict(sorted(seconds.items()))}

    with open(os.path.join(root, RECORD), "w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _files(arguments: argparse.Namespace) -> int:
    files = tier_files(arguments.root)
    seconds = recorded_seconds(arguments.root)
    chosen = files if arguments.leg is None else leg_files(arguments.leg, arguments.root)
    unrecorded = [name for name in unrecorded_files(files, seconds) if name in chosen]

    if (unrecorded):
        print(
            f"::warning title=CPU tiers::{len(unrecorded)} test files have no recorded time and are placed as "
            f"average files: {', '.join(unrecorded)}. See `{os.path.basename(__file__)} record`.",
            file=sys.stderr)

    print("\n".join(chosen))

    return 0


def _plan(arguments: argparse.Namespace) -> int:
    print(render_plan(tier_files(arguments.root), recorded_seconds(arguments.root)), end="")

    return 0


def _report(arguments: argparse.Namespace) -> int:
    if (not os.path.exists(arguments.report)):
        # pytest stopped before it wrote one, and its own step has said so. There is nothing to report.
        print(f"::notice title=CPU tiers::no report at {arguments.report}: pytest did not finish")

        return 0

    with open(arguments.report, encoding="utf-8") as handle:
        (lines, summary) = render_report(tier_files(arguments.root), recorded_seconds(arguments.root), handle.read())

    print("\n".join(lines))
    print(summary, end="")

    if (os.environ.get("GITHUB_STEP_SUMMARY")):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(f"### {arguments.title}\n\n{summary}\n")

    return 0


def _record(arguments: argparse.Namespace) -> int:
    files = tier_files(arguments.root)

    try:
        before = recorded_seconds(arguments.root)
    except SplitError:
        before = {}

    after = {name: value for (name, value) in before.items() if name in files}

    for path in arguments.reports:
        with open(path, encoding="utf-8", errors="replace") as handle:
            after.update(measured_seconds(files, handle.read())[0])

    write_record(arguments.root, after, arguments.measured)
    print(f"{len(after)} of {len(files)} files recorded in {RECORD}")
    print(render_plan(files, after), end="")

    return 0


def main(argv: typing.Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--root", default=REPO_ROOT, help="The repository's root.")
    commands = parser.add_subparsers(dest="command", required=True)

    files = commands.add_parser("files", help="The test files of one leg, or of every leg.")
    files.add_argument("leg", nargs="?", type=int, help=f"The leg, 1 to {LEGS}.")
    files.set_defaults(run=_files)

    commands.add_parser("plan", help="Each leg's files and recorded seconds.").set_defaults(run=_plan)

    report = commands.add_parser("report", help="What a run measured for each file.")
    report.add_argument("report", help="The JUnit report pytest wrote.")
    report.add_argument("--title", default="CPU tiers", help="The heading in the job's summary.")
    report.set_defaults(run=_report)

    record = commands.add_parser("record", help="Rewrite the record from what runs measured.")
    record.add_argument("reports", nargs="+", help="JUnit reports, or job logs holding the lines `report` prints.")
    record.add_argument("--measured", required=True, help="Where and when the times were measured, in a sentence.")
    record.set_defaults(run=_record)

    arguments = parser.parse_args(argv)

    try:
        return arguments.run(arguments)
    except SplitError as error:
        print(f"::error title=CPU tiers::{error}", file=sys.stderr)

        return 1


if (__name__ == "__main__"):
    sys.exit(main())
