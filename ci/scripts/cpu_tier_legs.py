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
Which leg of the fork's CI runs which test file of the CPU tiers, and which part of a file that is split.

The CPU tiers were one pytest run of every file `ci/scripts/gpu_conformance.sh` names in `TARGETS` and `UNMARKED`,
and took 25 minutes of a 27 minute job. `.github/workflows/fork-cpu.yaml` now runs them as `LEGS` jobs beside each
other, and this module decides what goes to which. It is the one place that reads the list and the one place
that splits it, so a leg cannot be given a list nobody checked:

- The list is the two arrays of `gpu_conformance.sh`, read whole. A line in them that is not a test file is an
  error, and so is a file named twice.
- What a leg is given is a file, or one part of a file `SPLIT` names. Every file that is not split goes to exactly
  one leg, and every part of a split file to exactly one leg, no two parts of a file to the same one. A unit is
  placed by the seconds recorded for it in `ci/artifacts/cpu_tier_seconds.json`: the slowest first, each into the
  leg that holds the least so far. The same list, table and record give the same legs on every machine.
- A part is written `FILE:K/N:TEST`, which is also what pytest is told (`--tier-part`, read by the plugin
  `ci/scripts/cpu_env/tier_parts.py`) and the name its seconds are recorded under. The tests `SPLIT` names are
  parts by themselves, in the order named, and every other test of the file is in one of the parts after them, by
  a digest of its function's name: a test is in exactly one part by its name alone, so a test added to the file
  runs with nobody editing a list. A file taken out of `SPLIT` is given to one leg whole, with no option.
- A file with no recorded time still runs. It is placed after the recorded ones, counted as an average file, so
  adding a test file moves no measured unit to another leg and nobody has to edit a list for it. `files` and
  `arguments` name the unrecorded files in a warning. A part with no seconds of its own is counted as its share of
  the file's seconds, by what `SPLIT` says of the file; `plan` names those parts.
- A recorded name that is no longer a unit (a renamed or removed file, a part of a split that has changed) changes
  nothing about what runs: the file under its new name is an unrecorded file. It is reported by `plan`, and
  `tests/morpheus/determinism/test_cpu_tier_legs.py` fails on it, and on a file `SPLIT` names that the list does
  not, because a record or a table that describes files which do not exist is how a balance goes wrong with nobody
  told.

    cpu_tier_legs.py files [LEG]         the test files of one leg, one per line; of every leg without LEG
    cpu_tier_legs.py arguments LEG       what a leg's pytest is given: its files, and an option for each part
    cpu_tier_legs.py plan                each leg's units and recorded seconds, and what the record does not cover
    cpu_tier_legs.py report JUNIT.xml    what a run measured for each file, for the job's log and summary; with
                                         --leg, for each unit of that leg
    cpu_tier_legs.py record REPORT...    rewrite the record from JUnit reports or from job logs holding `report`'s
                                         lines, keeping what the reports do not cover; a split
                                         file's seconds are taken from those lines only
"""

import argparse
import json
import os
import re
import sys
import typing
import xml.etree.ElementTree

LEGS = 9
"""How many jobs the tiers are split across. The workflow's matrix lists exactly 1 to this; a test holds it to."""

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RUNNER = os.path.join("ci", "scripts", "gpu_conformance.sh")
RECORD = os.path.join("ci", "artifacts", "cpu_tier_seconds.json")
ARRAYS = ("TARGETS", "UNMARKED")
PART_OPTION = "--tier-part"
"""The option of `ci/scripts/cpu_env/tier_parts.py` that names the part of a file a run is to keep."""

MEASURED = "cpu-tier-seconds"
"""What starts each line `report` prints for a file or a part, so `record` can find the lines in a job's log."""

MEASURED_LINE = re.compile(rf"{MEASURED}\t(?P<unit>tests/[\w./-]+\.py(?::[0-9]+/[0-9]+(?::[\w:,]+)?)?)"
                           r"\t(?P<seconds>\d+(?:\.\d+)?)\s*$")


class Split(typing.NamedTuple):
    """How the tests of one file are shared between legs."""

    alone: tuple
    """Test functions that are each a part by themselves, as (name, share): the name as Python spells it, with
    `Class::` before a method's, and the share of the file's seconds the test took when it was measured."""

    rest: int
    """How many parts the file's other tests are shared between, by a digest of each test's name. At least one."""

    again: float
    """The share of the file's seconds that every part pays again: what a process builds once for all its tests."""


SPLIT = {
    "tests/morpheus/determinism/test_campaign_harness.py":
        Split(alone=(("test_batch_split_sweep", 0.82), ), rest=1, again=0.012),
}
"""
The files that are split, and how. A file is split when it is the slowest thing a leg can be given and its seconds
are not all one test's; nothing else gains, because a part that holds the one slow test is the file again.

Measured on 2027-01-01 with `--durations=0 -vv`, a file a run, in the CPU environment. On GitHub's runners
`test_campaign_harness.py` took 298 to 363 seconds in a leg by itself and was the longest unit of the tiers. Of
the 746 seconds it took where it was measured test by test, 613 were `test_batch_split_sweep` (two more composed
runs, one of them with a batch for every row), 9 were the composed run that every check reads, which a process
builds once, and 124 were the other 80 tests. So the sweep is a part by itself and the rest of the file is the
other: about 83% and 18% of the file. Run as those two parts on the same machine, they took 485 and 102 seconds.
Sharing the tests out by a digest alone, in two to six parts, would leave the sweep's part 84 to 92% of the file,
by what happened to fall beside it.

The next files are not split, by the same measurement: `test_application_harness.py` is its sweep for 785 of 818
seconds, `test_network_harness.py` for 336 of 371, `test_estate_harness.py` for 426 of 463 and
`test_telemetry_harness.py` for 299 of 331, so a part that holds the sweep is 90 to 96% of each file, and each of
them fits in a leg as it is. What shortens them is a shorter sweep, which a pull request has run since 2027-01-02
(`fine_batches` in `tests/morpheus/determinism/golden.py`). The figures above are of the full sweep, which runs on the
base. **Record the seconds from a pull request's run**: the legs are balanced for the run somebody waits for.
"""


class SplitError(Exception):
    """The list, the table or the record cannot be read as what this module needs."""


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
    """The seconds recorded for each file and each part, by name."""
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


def unit_file(unit: str) -> str:
    """The file of a unit: the unit itself, or the file a part is a part of."""
    return unit.split(":", 1)[0]


def is_part(unit: str) -> bool:
    """Whether a unit is a part of a file and not a file."""
    return ":" in unit


def part_units(name: str, how: Split) -> list[str]:
    """The parts of a split file, as each is named to pytest and in the record: `FILE:K/N:TEST,TEST`."""
    parts = len(how.alone) + how.rest
    tests = ",".join(test for (test, _) in how.alone)

    return [f"{name}:{part}/{parts}" + (f":{tests}" if tests else "") for part in range(1, parts + 1)]


def part_shares(how: Split) -> list[float]:
    """The share of its file's seconds each part is counted as while it has no seconds of its own.

    A test that is a part by itself is its measured share; the other tests' share is divided evenly between their
    parts; and every part pays again what a process builds once.
    """
    rest = max(0.0, 1.0 - how.again - sum(share for (_, share) in how.alone)) / how.rest

    return [share + how.again for (_, share) in how.alone] + [rest + how.again] * how.rest


def live_splits(files: list[str], splits: typing.Optional[dict] = None, legs: int = LEGS) -> dict[str, Split]:
    """The entries of the table for files the list holds, each checked. The table is `SPLIT` unless one is given."""
    live = {}

    for (name, how) in (SPLIT if splits is None else splits).items():
        tests = [test for (test, _) in how.alone]
        shares = [share for (_, share) in how.alone]

        if (how.rest < 1 or len(tests) + how.rest < 2):
            # With no part for the tests that are not named, a test added to the file would run in no leg.
            raise SplitError(f"{name} is split into {len(tests)} named tests and {how.rest} parts for the rest: "
                             "there must be a part for the rest, and two parts at least")

        if (len(set(tests)) != len(tests)
                or [test for test in tests if re.fullmatch(r"[A-Za-z_]\w*(::[A-Za-z_]\w*)*", test) is None]):
            raise SplitError(f"{name} is split by {tests}, which are not test functions named once each")

        if (not (all(0 < share < 1 for share in shares) and 0 <= how.again < 1 and sum(shares) + how.again < 1)):
            raise SplitError(f"{name}: the shares {shares} and {how.again} are not shares of one file")

        if (name in files):
            if (len(tests) + how.rest > legs):
                raise SplitError(f"{name} is split into more parts than the {legs} legs")

            live[name] = how

    return live


def stale_splits(files: list[str], splits: typing.Optional[dict] = None) -> list[str]:
    """Files the table splits that the list no longer holds: nothing of them runs, and nothing is split."""
    return sorted(name for name in (SPLIT if splits is None else splits) if name not in files)


def tier_units(files: list[str], splits: typing.Optional[dict] = None, legs: int = LEGS) -> list[str]:
    """What the legs are given, in the list's order: each file, or each part of a file that is split."""
    live = live_splits(files, splits, legs)
    units = []

    for name in files:
        units += part_units(name, live[name]) if name in live else [name]

    return units


def unit_seconds(files: list[str],
                 seconds: dict[str, float],
                 splits: typing.Optional[dict] = None,
                 legs: int = LEGS) -> tuple[dict[str, float], list[str]]:
    """The seconds each unit is counted as, and the units the record says nothing of.

    A file is its recorded seconds. A part is its own recorded seconds, and until it has any, its share of its
    file's. A file with none, and a part of one, is counted as an average file and named in the second value.
    """
    live = live_splits(files, splits, legs)
    recorded = [name for name in files if name in seconds]
    # An unrecorded file counts as an average one. With nothing recorded every file counts the same.
    average = sum(seconds[name] for name in recorded) / len(recorded) if recorded else 1.0
    counted = {}
    unknown = []

    for name in files:
        if (name not in live):
            counted[name] = seconds.get(name, average)
            unknown += [name] if name not in seconds else []

            continue

        for (unit, share) in zip(part_units(name, live[name]), part_shares(live[name])):
            counted[unit] = seconds.get(unit, share * seconds.get(name, average))
            unknown += [unit] if unit not in seconds and name not in seconds else []

    return (counted, unknown)


def split(files: list[str],
          seconds: dict[str, float],
          legs: int = LEGS,
          splits: typing.Optional[dict] = None) -> list[list[str]]:
    """The units of each leg: every file or part in exactly one, each leg in the list's own order."""
    if (legs < 1):
        raise SplitError(f"{legs} legs")

    (weight, unknown) = unit_seconds(files, seconds, splits, legs)

    # The recorded units first, slowest first, then the unrecorded by name: a new file is placed last and moves
    # nothing that was placed before it.
    order = sorted((unit for unit in weight if unit not in unknown), key=lambda unit: (-weight[unit], unit))
    order += sorted(unknown)
    load = [0.0] * legs
    leg_of = {}

    for unit in order:
        # Two parts of a file in one leg would be the file less a part, for the price of two runs.
        taken = {leg for (other, leg) in leg_of.items() if unit_file(other) == unit_file(unit)}
        lightest = min((leg for leg in range(legs) if leg not in taken), key=lambda leg: (load[leg], leg))
        leg_of[unit] = lightest
        load[lightest] += weight[unit]

    return [[unit for unit in weight if leg_of[unit] == leg] for leg in range(legs)]


def unrecorded_files(files: list[str], seconds: dict[str, float]) -> list[str]:
    """Listed files with no recorded time: they run, placed as average files."""
    return sorted(name for name in files if name not in seconds)


def unmeasured_parts(files: list[str], seconds: dict[str, float], splits: typing.Optional[dict] = None) -> list[str]:
    """Parts with no recorded time of their own: they run, counted as their share of the file's seconds."""
    return [unit for unit in tier_units(files, splits) if is_part(unit) and unit not in seconds]


def stale_records(files: list[str], seconds: dict[str, float], splits: typing.Optional[dict] = None) -> list[str]:
    """Recorded names that are no longer a listed file or a part of one: renamed, removed or split another way."""
    current = set(files) | set(tier_units(files, splits))

    return sorted(name for name in seconds if name not in current)


def leg_units(leg: int, root: str = REPO_ROOT) -> list[str]:
    """The files and parts of leg `leg`, counted from 1."""
    if (not 1 <= leg <= LEGS):
        raise SplitError(f"there is no leg {leg}: the legs are 1 to {LEGS}")

    units = split(tier_files(root), recorded_seconds(root))[leg - 1]

    if (not units):
        raise SplitError(f"leg {leg} of {LEGS} holds no file: there are fewer files than legs")

    return units


def leg_files(leg: int, root: str = REPO_ROOT) -> list[str]:
    """The files of leg `leg`: those it runs whole and those it runs a part of."""
    return [unit_file(unit) for unit in leg_units(leg, root)]


def leg_arguments(leg: int, root: str = REPO_ROOT) -> list[str]:
    """What the pytest of leg `leg` is given: its files, then the option that names each part it is to keep."""
    units = leg_units(leg, root)

    return [unit_file(unit) for unit in units] + [f"{PART_OPTION}={unit}" for unit in units if is_part(unit)]


def measured_seconds(files: list[str], report: str, units: typing.Iterable[str] = ()) -> tuple[dict, dict]:
    """What a report holds for each listed file or part: its tests' seconds, and how many tests it has there.

    `report` is a JUnit report as pytest writes it, or text holding the lines `render_report` prints, which is what
    a job's log is. A test's time is its setup, call and teardown; a file's is the sum over its tests. A JUnit
    report does not say which part of a file it ran: `units` are the units of the leg it is of, and a file one of
    them is a part of is reported as that part. With none, every file is reported as the file.
    """
    seconds = {}
    tests = {}

    if (report.lstrip().startswith("<")):
        modules = {name[:-len(".py")].replace("/", "."): name for name in files}
        parts = {unit_file(unit): unit for unit in units if is_part(unit)}

        try:
            cases = list(xml.etree.ElementTree.fromstring(report).iter("testcase"))
        except xml.etree.ElementTree.ParseError as error:
            raise SplitError(f"not a JUnit report: {error}") from error

        for case in cases:
            # pytest names a test's class as its file's path in dots, with the test's own class after it.
            words = (case.get("classname") or "").split(".")
            name = next((modules[".".join(words[:end])]
                         for end in range(len(words), 0, -1) if ".".join(words[:end]) in modules),
                        None)

            if (name is not None):
                name = parts.get(name, name)
                seconds[name] = seconds.get(name, 0.0) + float(case.get("time") or 0.0)
                tests[name] = tests.get(name, 0) + 1
    else:
        for line in report.splitlines():
            match = MEASURED_LINE.search(line)

            if (match is not None and unit_file(match["unit"]) in files):
                seconds[match["unit"]] = float(match["seconds"])
                tests[match["unit"]] = tests.get(match["unit"], 0) + 1

    return ({name: round(value, 2) for (name, value) in seconds.items()}, tests)


def render_report(files: list[str], recorded: dict[str, float], report: str,
                  units: typing.Iterable[str] = ()) -> tuple[list[str], str]:
    """The lines for a job's log, one per measured file or part, and a paragraph for its summary."""
    (seconds, tests) = measured_seconds(files, report, units)
    lines = [f"{MEASURED}\t{name}\t{value:.2f}" for (name, value) in seconds.items()]
    lines.sort(key=lambda line: files.index(unit_file(line.split("\t")[1])))
    before = sum(recorded.get(name, 0.0) for name in seconds)
    parts = sum(1 for name in seconds if is_part(name))
    summary = (f"{len(seconds)} test files, {sum(tests.values())} tests: {sum(seconds.values()):.0f} seconds "
               f"in the tests themselves, {before:.0f} recorded for the same files in `{RECORD}`." +
               (f" {parts} of the files ran in part.\n" if parts else "\n"))

    return (lines, summary)


def render_plan(files: list[str], seconds: dict[str, float], splits: typing.Optional[dict] = None) -> str:
    """Each leg's units and recorded seconds, and what the record does not cover."""
    legs = split(files, seconds, LEGS, splits)
    (weight, unknown) = unit_seconds(files, seconds, splits)
    live = live_splits(files, splits)
    lines = [
        f"{len(files)} test files in {LEGS} legs" +
        (f", {len(live)} of them in {sum(len(part_units(name, how)) for (name, how) in live.items())} parts"
         if live else "")
    ]

    for (number, units) in enumerate(legs, start=1):
        known = sum(weight[unit] for unit in units if unit not in unknown)
        none = sum(1 for unit in units if unit in unknown)
        lines.append(f"leg {number}: {len(units)} files, {known:.0f} recorded seconds" +
                     (f", {none} files with none" if none else ""))
        lines += [f"  {unit}: {weight[unit]:.0f} seconds" for unit in units if is_part(unit)]

    for (title, names) in (("no recorded time (they run, placed as average files)", unrecorded_files(files, seconds)),
                           ("parts with no recorded time of their own (they run, counted as their share of the file)",
                            unmeasured_parts(files, seconds, splits)), ("recorded and no longer in the list",
                                                                        stale_records(files, seconds, splits)),
                           ("split and no longer in the list", stale_splits(files, splits))):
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


def _warn_of_unrecorded(files: list[str], seconds: dict[str, float], chosen: list[str]):
    unrecorded = [name for name in unrecorded_files(files, seconds) if name in chosen]

    if (unrecorded):
        print(
            f"::warning title=CPU tiers::{len(unrecorded)} test files have no recorded time and are placed as "
            f"average files: {', '.join(unrecorded)}. See `{os.path.basename(__file__)} record`.",
            file=sys.stderr)


def _files(arguments: argparse.Namespace) -> int:
    files = tier_files(arguments.root)
    chosen = files if arguments.leg is None else leg_files(arguments.leg, arguments.root)

    _warn_of_unrecorded(files, recorded_seconds(arguments.root), chosen)
    print("\n".join(chosen))

    return 0


def _arguments(arguments: argparse.Namespace) -> int:
    chosen = leg_arguments(arguments.leg, arguments.root)
    parts = [word for word in chosen if word.startswith(PART_OPTION)]

    _warn_of_unrecorded(tier_files(arguments.root), recorded_seconds(arguments.root), chosen)
    # For the job's log, beside the list: which of the leg's files it runs a part of.
    print(f"leg {arguments.leg}: {len(chosen) - len(parts)} test files" +
          (f", in part: {' '.join(parts)}" if parts else ", each of them whole"),
          file=sys.stderr)
    print("\n".join(chosen))

    return 0


def _plan(arguments: argparse.Namespace) -> int:
    print(render_plan(tier_files(arguments.root), recorded_seconds(arguments.root)), end="")

    return 0


def _report(arguments: argparse.Namespace) -> int:
    # Before the report is looked for: a leg that does not exist has no units to report.
    units = leg_units(arguments.leg, arguments.root) if arguments.leg is not None else []

    if (not os.path.exists(arguments.report)):
        if (arguments.tests == "success"):
            # pytest writes the report before it ends, so what passed was not pytest.
            print(f"::error title=CPU tiers::no report at {arguments.report}, and the step that runs the tests passed")

            return 1

        # pytest stopped before it wrote one, and its own step has said so. There is nothing to report.
        print(f"::notice title=CPU tiers::no report at {arguments.report}: pytest did not finish")

        return 0

    files = tier_files(arguments.root)
    seconds = recorded_seconds(arguments.root)
    (weight, unknown) = unit_seconds(files, seconds)
    # What the balance counted each unit as: a part with no seconds of its own as its share of its file's.
    counted = {**seconds, **{unit: value for (unit, value) in weight.items() if unit not in unknown}}

    with open(arguments.report, encoding="utf-8") as handle:
        (lines, summary) = render_report(files, counted, handle.read(), units)

    print("\n".join(lines))
    print(summary, end="")

    if (os.environ.get("GITHUB_STEP_SUMMARY")):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(f"### {arguments.title}\n\n{summary}\n")

    return 0


def _record(arguments: argparse.Namespace) -> int:
    files = tier_files(arguments.root)
    current = set(files) | set(tier_units(files))

    try:
        before = recorded_seconds(arguments.root)
    except SplitError:
        before = {}

    after = {name: value for (name, value) in before.items() if name in current}
    measured = {}

    for path in arguments.reports:
        with open(path, encoding="utf-8", errors="replace") as handle:
            report = handle.read()

        seconds = measured_seconds(files, report)[0]

        if (report.lstrip().startswith("<")):
            # A JUnit report does not say which part of a file it ran, so a part's seconds would be kept as the
            # whole file's. The lines `report --leg` prints do say.
            for name in sorted(set(seconds) & set(live_splits(files))):
                del seconds[name]
                print(f"{path}: {name} is split, and a JUnit report does not say which part it ran: not recorded. "
                      "Give the log of the leg, or what `report --leg` prints.")

        measured.update(seconds)

    after.update({name: value for (name, value) in measured.items() if name in current})

    for (name, how) in live_splits(files).items():
        parts = part_units(name, how)

        if (all(unit in measured for unit in parts)):
            # The file's own seconds, for the day it is run whole again or split another way: what its parts
            # took, less what each part after the first paid again.
            after[name] = round(sum(measured[unit] for unit in parts) / (1 + (len(parts) - 1) * how.again), 2)

    write_record(arguments.root, after, arguments.measured)
    print(f"{len([name for name in after if name in files])} of {len(files)} files recorded in {RECORD}")
    print(render_plan(files, after), end="")

    return 0


def main(argv: typing.Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--root", default=REPO_ROOT, help="The repository's root.")
    commands = parser.add_subparsers(dest="command", required=True)

    files = commands.add_parser("files", help="The test files of one leg, or of every leg.")
    files.add_argument("leg", nargs="?", type=int, help=f"The leg, 1 to {LEGS}.")
    files.set_defaults(run=_files)

    given = commands.add_parser("arguments", help="What a leg's pytest is given: its files and its parts.")
    given.add_argument("leg", type=int, help=f"The leg, 1 to {LEGS}.")
    given.set_defaults(run=_arguments)

    commands.add_parser("plan", help="Each leg's files and recorded seconds.").set_defaults(run=_plan)

    report = commands.add_parser("report", help="What a run measured for each file.")
    report.add_argument("report", help="The JUnit report pytest wrote.")
    report.add_argument("--title", default="CPU tiers", help="The heading in the job's summary.")
    report.add_argument("--leg", type=int, help="The leg the report is of, so a file it ran in part is reported so.")
    report.add_argument("--tests",
                        help="How the step that ran the tests ended: with `success`, a missing report fails.")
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
