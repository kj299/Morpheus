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
The CPU tiers run as legs beside each other, and nothing is lost by it.

The fork's CI ran every test file of the tiers in one pytest run. `.github/workflows/fork-cpu.yaml` now runs them as
legs of a matrix, `ci/scripts/cpu_tier_legs.py` decides which file goes to which, and a job named "CPU tiers" stands
for all of them. A split is a new way to drop a test with nobody told: a file in no leg, a leg the matrix does not
list, a leg that failed under a check that passed. A file whose one test took longer than a leg should is given to
the legs in parts, which is one more: a test in no part. These hold the three to each other:

- the list the legs are made from is the one the single run read, and every file of it is in exactly one leg, by the
  script and by what each leg's step hands pytest;
- a file the script's table splits goes to the legs part by part, every part to one leg, and every test of it is in
  exactly one part, by what pytest collects for each part with the options the leg's step gives it;
- the matrix lists exactly the legs the script makes, and each leg runs pytest with the options the single run had,
  told what to run by nothing else, and ends as its pytest ended;
- the check named "CPU tiers" needs every leg and fails unless each succeeded, whatever else a leg's result was, and
  no job it needs may be skipped or may fail and count as passed;
- what ran once runs once still, the download of the model among it;
- the record of seconds the legs are balanced by names no file that is gone, and a file it does not name still runs.
"""

import importlib.util
import itertools
import json
import os
import random
import re
import stat
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MODULE_PATH = os.path.join(REPO_ROOT, "ci", "scripts", "cpu_tier_legs.py")
WORKFLOW = os.path.join(REPO_ROOT, ".github", "workflows", "fork-cpu.yaml")
LEGS_JOB = "cpu-tier-legs"
FETCH_JOB = "model-inventory"
GATE_NAME = "CPU tiers"
"""The name the single job had. A branch rule may name it, so one job keeps it, and only one."""

SINGLE_RUN_LIST = ("sed -n '/^TARGETS=(/,/^)/p;/^UNMARKED=(/,/^)/p' ci/scripts/gpu_conformance.sh "
                   "| grep -E '^\\s+tests/' | tr -d ' '")
"""How the single run read its list, as its step wrote it."""

SINGLE_RUN_OPTIONS = ["-p", "gpuless", "-m", "not gpu_mode", "--run_slow", "-q", "-p", "no:cacheprovider"]
"""What the single run passed pytest after the files. Without `--run_slow` the cross-restart checks are skipped."""

PARTS_PLUGIN = ["-p", "tier_parts"]
"""What a leg passes after those: the plugin that keeps the part of a file the leg is given, and counts."""

PLUGIN_FOLDER = os.path.join(REPO_ROOT, "ci", "scripts", "cpu_env")

RESULTS = ("success", "failure", "cancelled", "skipped", "")
"""Every result GitHub gives a needed job, and none at all."""


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


cpu_tier_legs = _load("cpu_tier_legs", MODULE_PATH)
tier_parts = _load("tier_parts", os.path.join(PLUGIN_FOLDER, "tier_parts.py"))
LEG_NUMBERS = list(range(1, cpu_tier_legs.LEGS + 1))
SPLIT_FILES = sorted(cpu_tier_legs.SPLIT)


def _workflow() -> dict:
    with open(WORKFLOW, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _step(job: dict, command: str) -> dict:
    """The one step of a job whose script holds `command`."""
    found = [step for step in job["steps"] if command in step.get("run", "")]

    assert len(found) == 1, f"{len(found)} steps run {command}"

    return found[0]


def _needs(job: dict) -> list:
    """The jobs a job waits for. GitHub takes one name or a list of them."""
    needs = job.get("needs", [])

    return [needs] if isinstance(needs, str) else list(needs)


def _run_step(step: dict, folder, stand_ins: dict, **environment: str) -> tuple:
    """
    A step's script run as GitHub runs one that names no shell, stopping at the first command that fails, with
    stand-ins for the commands named. Each stand-in writes down what it is asked, a line a call, before its own
    script. Returns what the run did and what was asked.
    """
    (folder / "bin").mkdir(exist_ok=True)
    asked = folder / "asked"
    asked.unlink(missing_ok=True)

    for (name, script) in stand_ins.items():
        stand_in = folder / "bin" / name
        stand_in.write_text(f'#!/bin/bash\necho "$*" >> "{asked}"\n{script}\n', encoding="utf-8")
        stand_in.chmod(stand_in.stat().st_mode | stat.S_IXUSR)

    done = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_WORKSPACE": REPO_ROOT,
            **environment
        })

    return (done, asked.read_text(encoding="utf-8").splitlines() if asked.exists() else [])


def _repository(tmp_path, files: list, seconds=None, arrays=None):
    """A root holding only what the script reads: the runner's two arrays and, given seconds, the record."""
    runner = tmp_path / cpu_tier_legs.RUNNER
    runner.parent.mkdir(parents=True, exist_ok=True)
    half = len(files) // 2
    arrays = arrays or {"TARGETS": files[:half], "UNMARKED": files[half:]}
    runner.write_text("".join(f"# a comment\n{name}=(\n" + "".join(f"    {entry}\n" for entry in entries) + ")\n"
                              for (name, entries) in arrays.items()),
                      encoding="utf-8")

    if (seconds is not None):
        record = tmp_path / cpu_tier_legs.RECORD
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"measured": "in a test", "seconds": seconds}), encoding="utf-8")

    return str(tmp_path)


def _names(count: int) -> list:
    return [f"tests/morpheus/stages/test_{index:03d}.py" for index in range(count)]


# ---- the list ----


def test_the_list_is_the_one_the_single_run_read():
    read = subprocess.run(["bash", "-c", SINGLE_RUN_LIST], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    files = cpu_tier_legs.tier_files()

    assert files == read.stdout.split()
    assert len(files) > 150 and len(set(files)) == len(files)


def test_a_line_that_is_not_a_test_file_is_an_error_and_not_a_line_left_out(tmp_path):
    # The single run's `grep` passed over any line that did not start with tests/: a file named with a typing error
    # was a file that did not run.
    for entry in ("test/morpheus/test_a.py", "tests/morpheus/stages", "tests/a.py tests/b.py", "tests/a.py # note"):
        root = _repository(tmp_path, [], arrays={"TARGETS": ["tests/x/test_a.py"], "UNMARKED": [entry]})

        with pytest.raises(cpu_tier_legs.SplitError, match="not one test file"):
            cpu_tier_legs.tier_files(root)


def test_a_file_named_twice_or_an_array_gone_is_an_error(tmp_path):
    with pytest.raises(cpu_tier_legs.SplitError, match="twice: tests/x/test_a.py"):
        cpu_tier_legs.tier_files(
            _repository(tmp_path, [], arrays={
                "TARGETS": ["tests/x/test_a.py"], "UNMARKED": ["tests/x/test_a.py"]
            }))

    with pytest.raises(cpu_tier_legs.SplitError, match="UNMARKED is not an array"):
        cpu_tier_legs.tier_files(_repository(tmp_path, [], arrays={"TARGETS": ["tests/x/test_a.py"]}))

    with pytest.raises(cpu_tier_legs.SplitError, match="names no test file"):
        cpu_tier_legs.tier_files(_repository(tmp_path, [], arrays={"TARGETS": [], "UNMARKED": []}))


# ---- the split ----


def _whole_and_parts(files: list) -> tuple:
    """The files the table leaves whole, and for each file it splits, its parts."""
    live = cpu_tier_legs.live_splits(files)

    return ([name for name in files if name not in live], {
        name: cpu_tier_legs.part_units(name, how)
        for (name, how) in live.items()
    })


def test_every_file_is_in_exactly_one_leg_and_every_part_of_a_split_file():
    files = cpu_tier_legs.tier_files()
    legs = cpu_tier_legs.split(files, cpu_tier_legs.recorded_seconds())
    (whole, parts) = _whole_and_parts(files)
    given = list(itertools.chain.from_iterable(legs))

    assert len(legs) == cpu_tier_legs.LEGS
    assert all(legs), "a leg holds no file"
    # Each file that is not split once, and each part of each file that is, once: nothing else, nothing twice.
    assert sorted(given) == sorted(whole + list(itertools.chain.from_iterable(parts.values())))
    assert len(set(given)) == len(given)
    assert {cpu_tier_legs.unit_file(unit) for unit in given} == set(files)

    for (name, units) in parts.items():
        # Parts 1 to N, N of them, and no two in one leg.
        assert [unit.split(":")[1] for unit in units] == [f"{part}/{len(units)}" for part in range(1, len(units) + 1)]
        assert len({number for (number, leg) in enumerate(legs) for unit in units if unit in leg}) == len(units), name


def test_the_legs_the_command_prints_are_the_whole_list_each_file_once(capsys):
    files = cpu_tier_legs.tier_files()
    (whole, parts) = _whole_and_parts(files)
    printed = []
    given = []

    for leg in LEG_NUMBERS:
        assert cpu_tier_legs.main(["files", str(leg)]) == 0
        printed.append(capsys.readouterr().out.split())
        assert cpu_tier_legs.main(["arguments", str(leg)]) == 0
        said = capsys.readouterr()
        given.append(said.out.split())
        # What pytest is given is the leg's files, then an option for each file the leg runs a part of; and the
        # log is told which those are.
        assert [word for word in given[-1] if not word.startswith("--")] == printed[-1]
        assert given[-1][len(printed[-1]):] == [word for word in given[-1] if word.startswith("--tier-part=")]
        assert said.err.startswith(f"leg {leg}: {len(printed[-1])} test files")
        assert all(word in said.err for word in given[-1][len(printed[-1]):])

    # A file that is not split is in one leg; a file in N parts is in N legs, once in each.
    assert sorted(itertools.chain.from_iterable(printed)) == sorted(whole +
                                                                    [name for name in parts for _ in parts[name]])
    assert all(len(set(names)) == len(names) for names in printed)
    # Every part is named to one leg, and a file that is not split is named with no option.
    options = [word for words in given for word in words if word.startswith("--")]

    assert sorted(options) == sorted(f"--tier-part={unit}" for units in parts.values() for unit in units)
    assert cpu_tier_legs.main(["files"]) == 0
    assert capsys.readouterr().out.split() == files


@pytest.mark.parametrize("seed", range(20))
def test_any_list_and_any_record_split_into_legs_that_hold_each_file_once(seed: int):
    chance = random.Random(seed)
    files = _names(chance.randint(1, 60))
    seconds = {name: round(chance.uniform(0, 300), 2) for name in files if chance.random() < 0.7}
    seconds.update({f"tests/gone/test_{index}.py": 50.0 for index in range(chance.randint(0, 3))})
    count = chance.randint(1, 8)
    legs = cpu_tier_legs.split(files, seconds, count)

    assert len(legs) == count
    assert sorted(itertools.chain.from_iterable(legs)) == sorted(files)
    # Each leg keeps the list's order, so two files of a leg run in the order the single run ran them.
    assert all(leg == [name for name in files if name in leg] for leg in legs)
    # The same list and record give the same legs however the record happens to be ordered.
    shuffled = list(seconds.items())
    chance.shuffle(shuffled)
    assert cpu_tier_legs.split(files, dict(shuffled), count) == legs


def test_the_slowest_files_go_first_each_to_the_leg_that_holds_the_least():
    seconds = {"tests/a.py": 10.0, "tests/b.py": 9.0, "tests/c.py": 5.0, "tests/d.py": 4.0, "tests/e.py": 3.0}

    # a to the first leg; b to the second; c to the third; d to the third (5 is the least); e to the second, and
    # not to the third, which d has made the equal of the second, because the second comes first.
    assert cpu_tier_legs.split(list(seconds), seconds, 3) == [["tests/a.py"], ["tests/b.py", "tests/e.py"],
                                                              ["tests/c.py", "tests/d.py"]]


@pytest.mark.parametrize("seed", range(10))
def test_no_leg_is_heavier_than_an_even_share_and_one_file(seed: int):
    chance = random.Random(seed)
    seconds = {name: round(chance.expovariate(1 / 20), 2) for name in _names(120)}
    legs = cpu_tier_legs.split(list(seconds), seconds, 6)
    loads = [sum(seconds[name] for name in leg) for leg in legs]

    assert max(loads) <= sum(loads) / 6 + max(seconds.values())


def test_a_file_with_no_recorded_time_still_runs_and_moves_no_measured_file():
    files = cpu_tier_legs.tier_files()
    seconds = cpu_tier_legs.recorded_seconds()
    before = cpu_tier_legs.split(files, seconds)
    new = ["tests/morpheus/stages/test_a_new_stage.py", "tests/morpheus/utils/test_a_new_helper.py"]
    after = cpu_tier_legs.split(files[:40] + new + files[40:], seconds)

    assert sorted(itertools.chain.from_iterable(after)) == sorted(cpu_tier_legs.tier_units(files + new))
    # Nobody edited a list for them, and every file with a recorded time, and every part of one, is in the leg it
    # was in.
    unknown = cpu_tier_legs.unit_seconds(files + new, seconds)[1]

    assert set(new) <= set(unknown)
    assert [[unit for unit in leg if unit not in unknown]
            for leg in after] == [[unit for unit in leg if unit not in unknown] for leg in before]
    assert set(new) <= set(cpu_tier_legs.unrecorded_files(files + new, seconds))


def test_a_renamed_file_runs_under_its_new_name_and_the_old_name_is_reported():
    files = cpu_tier_legs.tier_files()
    seconds = cpu_tier_legs.recorded_seconds()
    (old, new) = (files[3], files[3].replace("test_", "test_renamed_"))
    renamed = [new if name == old else name for name in files]
    legs = cpu_tier_legs.split(renamed, seconds)

    assert old not in cpu_tier_legs.SPLIT
    assert sorted(itertools.chain.from_iterable(legs)) == sorted(cpu_tier_legs.tier_units(renamed))
    assert cpu_tier_legs.stale_records(renamed, seconds) == [old]
    assert new in cpu_tier_legs.unrecorded_files(renamed, seconds)
    assert old in cpu_tier_legs.render_plan(renamed, seconds).split("no longer in the list:")[1]


def test_the_record_names_no_file_that_is_gone():
    stale = cpu_tier_legs.stale_records(cpu_tier_legs.tier_files(), cpu_tier_legs.recorded_seconds())

    assert stale == [], (f"{cpu_tier_legs.RECORD} holds seconds for {stale}, which the tiers no longer name. A renamed "
                         "file runs as an unrecorded one, so the legs are balanced by times that describe nothing: "
                         "give each entry its file's new name, or remove it.")


def test_the_record_covers_the_files_that_take_the_time():
    # A file with no recorded time is placed as an average file. That is right for a new file and wrong for the
    # record going missing, which would leave every leg's size to chance and say nothing.
    files = cpu_tier_legs.tier_files()
    seconds = cpu_tier_legs.recorded_seconds()

    assert len(cpu_tier_legs.unrecorded_files(files, seconds)) <= len(files) // 10
    assert sum(seconds.values()) > 600


@pytest.mark.parametrize("seconds",
                         [{
                             "tests/a.py": -1
                         }, {
                             "tests/a.py": "12"
                         }, {
                             "tests/a.py": True
                         }, {
                             "tests/a.py": float("inf")
                         }, {
                             "tests/a.py": None
                         }, ["tests/a.py"]])
def test_a_record_that_does_not_hold_seconds_is_refused(tmp_path, seconds):
    root = _repository(tmp_path, ["tests/a.py", "tests/b.py"], seconds=seconds)

    with pytest.raises(cpu_tier_legs.SplitError):
        cpu_tier_legs.recorded_seconds(root)


@pytest.mark.parametrize("command", ["files", "arguments"])
@pytest.mark.parametrize("leg", ["0", str(cpu_tier_legs.LEGS + 1), "-1"])
def test_a_leg_that_does_not_exist_prints_no_file_and_fails(capsys, command: str, leg: str):
    assert cpu_tier_legs.main([command, leg]) == 1

    said = capsys.readouterr()

    assert said.out == "" and "there is no leg" in said.err


@pytest.mark.parametrize("command", ["files", "arguments"])
def test_with_no_record_to_read_a_leg_prints_no_file_and_fails(tmp_path, capsys, command: str):
    # A leg handed an empty list would run nothing and pass; it has to stop where the list is made.
    root = _repository(tmp_path, _names(12))

    assert cpu_tier_legs.main(["--root", root, command, "1"]) == 1

    said = capsys.readouterr()

    assert said.out == "" and "::error" in said.err


@pytest.mark.parametrize("command", ["files", "arguments"])
def test_fewer_files_than_legs_is_an_error_and_not_an_empty_leg(tmp_path, capsys, command: str):
    root = _repository(tmp_path, _names(cpu_tier_legs.LEGS - 1), seconds={})

    assert cpu_tier_legs.main(["--root", root, command, str(cpu_tier_legs.LEGS)]) == 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("command", ["files", "arguments"])
def test_an_unrecorded_file_is_named_in_a_warning_and_printed_with_its_leg(tmp_path, capsys, command: str):
    files = _names(12)
    root = _repository(tmp_path, files, seconds={name: 10.0 for name in files[:11]})
    printed = []

    for leg in LEG_NUMBERS:
        assert cpu_tier_legs.main(["--root", root, command, str(leg)]) == 0
        said = capsys.readouterr()
        printed += said.out.split()
        assert ("::warning" in said.err) == (files[11] in said.out.split())

    assert sorted(printed) == files


# ---- the files that are split ----

A_FILE = "tests/morpheus/stages/test_003.py"
A_SPLIT = {A_FILE: cpu_tier_legs.Split(alone=(("test_slow", 0.6), ("TestThing::test_slower", 0.2)), rest=2, again=0.1)}
"""One file in four parts: two tests by themselves, the rest in two, with a tenth of it paid again by every part."""


def test_a_split_file_is_given_to_the_legs_part_by_part_and_no_two_parts_to_one_leg():
    files = _names(12)
    units = cpu_tier_legs.part_units(A_FILE, A_SPLIT[A_FILE])

    assert units == [f"{A_FILE}:{part}/4:test_slow,TestThing::test_slower" for part in (1, 2, 3, 4)]
    assert cpu_tier_legs.tier_units(files, A_SPLIT) == files[:3] + units + files[4:]

    for count in (4, 5, 8):
        # Even when the file is all the time there is, and one leg would be the lightest for every part of it.
        for seconds in ({A_FILE: 1000.0, files[0]: 1.0}, {name: 10.0 for name in files}, {}):
            legs = cpu_tier_legs.split(files, seconds, count, A_SPLIT)

            assert sorted(itertools.chain.from_iterable(legs)) == sorted(files[:3] + units + files[4:])
            assert sorted(len([unit for unit in leg if unit in units]) for leg in legs)[-4:] == [1, 1, 1, 1]
            # Each leg keeps the list's order, with the parts where their file stands.
            for leg in legs:
                held = [cpu_tier_legs.unit_file(unit) for unit in leg]

                assert held == [name for name in files if name in held]


def test_with_the_split_turned_off_the_file_is_given_to_one_leg_whole():
    files = cpu_tier_legs.tier_files()
    seconds = cpu_tier_legs.recorded_seconds()

    for name in SPLIT_FILES:
        others = {other: how for (other, how) in cpu_tier_legs.SPLIT.items() if other != name}
        legs = cpu_tier_legs.split(files, seconds, cpu_tier_legs.LEGS, others)
        given = list(itertools.chain.from_iterable(legs))

        # Once, as the file, which is what pytest runs every test of; and nothing else has moved out of the list.
        assert given.count(name) == 1 and not [unit for unit in given if unit.startswith(f"{name}:")]
        assert {cpu_tier_legs.unit_file(unit) for unit in given} == set(files) and len(set(given)) == len(given)

    assert sorted(itertools.chain.from_iterable(cpu_tier_legs.split(files, seconds, 8, {}))) == sorted(files)


def test_the_table_splits_no_file_that_is_gone():
    files = cpu_tier_legs.tier_files()

    assert SPLIT_FILES, "no file is split: the tests of the parts hold nothing"
    assert cpu_tier_legs.stale_splits(files) == [], (
        "SPLIT in ci/scripts/cpu_tier_legs.py splits files the tiers no longer name. Nothing of them runs, so "
        "nothing is lost, and the file under its new name runs whole: give each entry its file's new name, or "
        "remove it.")
    assert all(os.path.isfile(os.path.join(REPO_ROOT, name)) for name in SPLIT_FILES)


def test_a_split_of_a_file_that_is_gone_changes_nothing_and_is_reported():
    files = _names(12)
    gone = {"tests/morpheus/stages/test_gone.py": A_SPLIT[A_FILE]}
    seconds = {name: 10.0 for name in files}

    assert cpu_tier_legs.stale_splits(files, gone) == ["tests/morpheus/stages/test_gone.py"]
    assert cpu_tier_legs.split(files, seconds, 4, gone) == cpu_tier_legs.split(files, seconds, 4, {})
    assert "test_gone.py" in cpu_tier_legs.render_plan(files, seconds,
                                                       gone).split("split and no longer in the list:")[1]


@pytest.mark.parametrize(
    "how, said",
    [
        # No part for the tests nobody named: a test added to the file would be in no part.
        (cpu_tier_legs.Split(alone=(("test_a", 0.5), ("test_b", 0.2)), rest=0, again=0.0), "a part for the rest"),
        # One part is the file.
        (cpu_tier_legs.Split(alone=(), rest=1, again=0.0), "two parts at least"),
        (cpu_tier_legs.Split(alone=(("test_a", 0.3), ("test_a", 0.3)), rest=1, again=0.0), "named once each"),
        (cpu_tier_legs.Split(alone=(("test a", 0.3), ), rest=1, again=0.0), "not test functions"),
        (cpu_tier_legs.Split(alone=(("test_a,test_b", 0.3), ), rest=1, again=0.0), "not test functions"),
        (cpu_tier_legs.Split(alone=(("test_a", 0.7), ("test_b", 0.3)), rest=1, again=0.0), "not shares of one file"),
        (cpu_tier_legs.Split(alone=(("test_a", 0.5), ), rest=1, again=0.5), "not shares of one file"),
        (cpu_tier_legs.Split(alone=(("test_a", 0.0), ), rest=1, again=0.0), "not shares of one file"),
        (cpu_tier_legs.Split(alone=(), rest=5, again=0.0), "more parts than the 4 legs"),
    ])
def test_a_table_that_cannot_be_a_split_is_refused(how, said: str):
    with pytest.raises(cpu_tier_legs.SplitError, match=said):
        cpu_tier_legs.split(_names(12), {}, 4, {A_FILE: how})


def test_a_part_with_no_seconds_of_its_own_is_counted_as_its_share_of_the_file():
    files = _names(12)
    units = cpu_tier_legs.part_units(A_FILE, A_SPLIT[A_FILE])
    seconds = {name: 10.0 for name in files}
    seconds[A_FILE] = 200.0
    (counted, unknown) = cpu_tier_legs.unit_seconds(files, seconds, A_SPLIT)

    # The two tests by themselves are 60% and 20% of the file, the rest 10% shared between two parts, and the
    # tenth that a process builds once is paid by each of the four.
    assert [counted[unit] for unit in units] == pytest.approx([140.0, 60.0, 30.0, 30.0])
    assert unknown == [] and cpu_tier_legs.unmeasured_parts(files, seconds, A_SPLIT) == units
    assert units[0] in cpu_tier_legs.render_plan(files, seconds, A_SPLIT).split("no recorded time of their own")[1]

    # A part that has been measured is what it measured, and the others are still their shares.
    seconds[units[0]] = 90.0
    (counted, _) = cpu_tier_legs.unit_seconds(files, seconds, A_SPLIT)

    assert [counted[unit] for unit in units] == pytest.approx([90.0, 60.0, 30.0, 30.0])
    assert cpu_tier_legs.unmeasured_parts(files, seconds, A_SPLIT) == units[1:]

    # With nothing recorded for the file either, its parts are the shares of an average file and are named.
    del seconds[A_FILE], seconds[units[0]]
    (counted, unknown) = cpu_tier_legs.unit_seconds(files, seconds, A_SPLIT)

    assert [counted[unit] for unit in units] == pytest.approx([7.0, 3.0, 1.5, 1.5]) and unknown == units


def test_seconds_recorded_for_a_part_that_is_no_longer_one_are_reported():
    files = _names(12)
    units = cpu_tier_legs.part_units(A_FILE, A_SPLIT[A_FILE])
    seconds = {A_FILE: 200.0, units[1]: 50.0, f"{A_FILE}:1/2": 120.0, f"{A_FILE}:1/4:test_other": 120.0}

    # The part of this split is current; the part of a split into two, or by another test, describes nothing.
    assert cpu_tier_legs.stale_records(files, seconds, A_SPLIT) == [f"{A_FILE}:1/2", f"{A_FILE}:1/4:test_other"]
    assert cpu_tier_legs.stale_records(files, seconds, {}) == sorted(name for name in seconds if name != A_FILE)


# ---- the record ----

JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" tests="4">
<testcase classname="tests.morpheus.stages.test_000" name="test_a" time="1.25" />
<testcase classname="tests.morpheus.stages.test_000.TestThing" name="test_b[cpu_mode]" time="2.5" />
<testcase classname="tests.morpheus.stages.test_001" name="test_c" time="0.004"><skipped /></testcase>
<testcase classname="tests.morpheus.elsewhere.test_000" name="test_d" time="99" />
</testsuite></testsuites>"""


def test_a_report_gives_each_listed_file_the_seconds_of_its_tests():
    (seconds, tests) = cpu_tier_legs.measured_seconds(_names(3), JUNIT)

    assert seconds == {"tests/morpheus/stages/test_000.py": 3.75, "tests/morpheus/stages/test_001.py": 0.0}
    assert tests == {"tests/morpheus/stages/test_000.py": 2, "tests/morpheus/stages/test_001.py": 1}

    with pytest.raises(cpu_tier_legs.SplitError, match="not a JUnit report"):
        cpu_tier_legs.measured_seconds(_names(3), "<testsuites><testsuite>")


def test_what_a_leg_reports_is_what_the_record_reads_back_from_its_log(tmp_path, capsys, monkeypatch):
    files = _names(4)
    root = _repository(tmp_path, files, seconds={files[2]: 7.0, files[3]: 8.0, "tests/gone/test_x.py": 9.0})
    report = tmp_path / "leg.xml"
    report.write_text(JUNIT, encoding="utf-8")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    assert cpu_tier_legs.main(["--root", root, "report", str(report), "--title", "CPU tier leg 2"]) == 0

    said = capsys.readouterr().out

    assert "cpu-tier-seconds\ttests/morpheus/stages/test_000.py\t3.75\n" in said
    assert summary.read_text(encoding="utf-8").startswith("### CPU tier leg 2\n\n2 test files, 3 tests: 4 seconds")

    # A job's log, as the API returns it: each line after the time it was written.
    log = tmp_path / "job.log"
    log.write_text("".join(f"2027-01-01T05:38:1{index}.0000000Z {line}\n"
                           for (index, line) in enumerate(said.split("\n"))),
                   encoding="utf-8")

    assert cpu_tier_legs.main(["--root", root, "record", str(log), "--measured", "leg 2 of a run"]) == 0

    with open(os.path.join(root, cpu_tier_legs.RECORD), encoding="utf-8") as handle:
        record = json.load(handle)

    # What the log measured is taken, what it does not cover is kept, and the file that is gone is dropped.
    assert record == {
        "measured": "leg 2 of a run", "seconds": {
            files[0]: 3.75, files[1]: 0.0, files[3]: 8.0, files[2]: 7.0
        }
    }
    assert list(record["seconds"]) == sorted(record["seconds"])


def _junit(cases: list) -> str:
    """A JUnit report of (file, test, seconds) as pytest writes one."""
    return ('<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">' +
            "".join(f'<testcase classname="{name[:-3].replace("/", ".")}" name="{test}" time="{seconds}" />'
                    for (name, test, seconds) in cases) + "</testsuite></testsuites>")


@pytest.fixture(name="split_root")
def split_root_fixture(tmp_path) -> tuple:
    """A root whose list holds a file the table splits, its parts, and for each part the leg that is given it."""
    name = SPLIT_FILES[0]
    files = _names(11) + [name]
    root = _repository(tmp_path, files, seconds={**{other: 10.0 for other in files}, name: 300.0})
    units = cpu_tier_legs.part_units(name, cpu_tier_legs.SPLIT[name])
    legs = cpu_tier_legs.split(files, cpu_tier_legs.recorded_seconds(root))

    return (root,
            name,
            units, [next(number for (number, leg) in enumerate(legs, start=1) if unit in leg) for unit in units])


def test_a_leg_reports_a_file_it_ran_in_part_as_that_part(split_root, tmp_path, capsys):
    (root, name, units, legs) = split_root
    report = tmp_path / "leg.xml"
    report.write_text(_junit([(name, "test_a", 40.5), (name, "test_b[cpu_mode]", 1.25), (_names(1)[0], "test_c", 2)]),
                      encoding="utf-8")

    for (unit, leg) in zip(units, legs):
        assert cpu_tier_legs.main(["--root", root, "report", str(report), "--leg", str(leg)]) == 0

        said = capsys.readouterr().out

        # Under the part's name, which is what the record keeps its seconds by; and not under the file's, which
        # would record a part's seconds as the whole file's.
        assert f"cpu-tier-seconds\t{unit}\t41.75\n" in said and f"\t{name}\t" not in said
        assert f"cpu-tier-seconds\t{_names(1)[0]}\t2.00\n" in said
        assert "1 of the files ran in part." in said

    # With no leg named, as for a run of every file, a file is the file.
    assert cpu_tier_legs.main(["--root", root, "report", str(report)]) == 0
    assert f"cpu-tier-seconds\t{name}\t41.75\n" in capsys.readouterr().out

    assert cpu_tier_legs.main(["--root", root, "report", str(report), "--leg", str(cpu_tier_legs.LEGS + 1)]) == 1


def test_the_record_keeps_each_part_s_seconds_and_works_the_file_s_out_of_all_of_them(split_root, tmp_path, capsys):
    (root, name, units, _) = split_root
    how = cpu_tier_legs.SPLIT[name]
    logs = []

    for (index, unit) in enumerate(units):
        logs.append(tmp_path / f"leg-{index}.log")
        logs[-1].write_text(
            f"2027-01-01T05:38:10.0000000Z cpu-tier-seconds\t{unit}\t{100.0 + index:.2f}\n"
            f"2027-01-01T05:38:10.0000000Z cpu-tier-seconds\t{name}:1/9\t55.00\n",
            encoding="utf-8")

    def record(*paths) -> dict:
        assert cpu_tier_legs.main(["--root", root, "record", *map(str, paths), "--measured", "in a test"]) == 0

        with open(os.path.join(root, cpu_tier_legs.RECORD), encoding="utf-8") as handle:
            return json.load(handle)["seconds"]

    # One part's log: the part is recorded, the file's own seconds stay, and a part of another split is not taken.
    seconds = record(logs[0])

    assert seconds[units[0]] == 100.0 and seconds[name] == 300.0
    assert not [other for other in seconds if other.startswith(f"{name}:") and other != units[0]]
    assert units[0] not in capsys.readouterr().out.split("no recorded time of their own")[1]

    # Every part's log: each is recorded, and the file is what they add up to, less what each part after the first
    # paid again. That is the file's time for the day it runs whole.
    seconds = record(*logs)
    total = sum(100.0 + index for index in range(len(units)))

    assert [seconds[unit] for unit in units] == [100.0 + index for index in range(len(units))]
    assert seconds[name] == round(total / (1 + (len(units) - 1) * how.again), 2)
    assert seconds[name] < total
    assert "no recorded time of their own" not in capsys.readouterr().out
    assert cpu_tier_legs.stale_records(cpu_tier_legs.tier_files(root), seconds) == []


def test_the_record_takes_no_split_file_s_seconds_from_a_report_that_does_not_say_the_part(
        split_root, tmp_path, capsys):
    (root, name, _, _) = split_root
    report = tmp_path / "leg.xml"
    report.write_text(_junit([(name, "test_a", 40.5), (_names(1)[0], "test_c", 2)]), encoding="utf-8")

    assert cpu_tier_legs.main(["--root", root, "record", str(report), "--measured", "in a test"]) == 0

    # A part's 40.5 seconds would stand as the whole file's 300, and the balance would be made by them.
    assert cpu_tier_legs.recorded_seconds(root)[name] == 300.0
    assert cpu_tier_legs.recorded_seconds(root)[_names(1)[0]] == 2.0
    assert f"{name} is split" in capsys.readouterr().out


def test_with_no_report_the_report_step_says_so_and_passes(tmp_path, capsys):
    assert cpu_tier_legs.main(["report", str(tmp_path / "none.xml")]) == 0
    assert "::notice" in capsys.readouterr().out
    assert cpu_tier_legs.main(["report", str(tmp_path / "none.xml"), "--leg", "1", "--tests", "failure"]) == 0
    assert "::notice" in capsys.readouterr().out


def test_tests_that_passed_and_left_no_report_fail_the_leg(tmp_path, capsys):
    # REGRESSION: a file named pytest.py at the root was what `python -m pytest` ran. It ended with 0, and this step
    # said that pytest had not finished and passed.
    assert cpu_tier_legs.main(["report", str(tmp_path / "none.xml"), "--leg", "1", "--tests", "success"]) == 1
    assert "::error" in capsys.readouterr().out


# ---- the workflow's legs ----


def test_the_matrix_lists_exactly_the_legs_the_split_makes():
    job = _workflow()["jobs"][LEGS_JOB]

    # Nothing but the list: an `include` or `exclude` beside it would add or drop a leg the list does not show.
    assert job["strategy"]["matrix"] == {"leg": LEG_NUMBERS}
    assert _step(job, "cpu_tier_legs.py arguments")["env"]["LEG"] == "${{ matrix.leg }}"


def test_no_leg_is_skipped_stopped_early_or_allowed_to_fail():
    job = _workflow()["jobs"][LEGS_JOB]

    assert "if" not in job and "continue-on-error" not in job
    assert job["strategy"]["fail-fast"] is False
    assert not [step["name"] for step in job["steps"] if "continue-on-error" in step]
    # The steps a leg's tests depend on run without a condition; only the report after the tests has one.
    assert [step["name"] for step in job["steps"] if "if" in step] == ["Report the seconds each file took"]
    assert job["steps"].index(_step(job, "cpu_tier_legs.py report")) > job["steps"].index(_step(job, "-m pytest"))


def test_nothing_but_its_step_tells_a_leg_s_pytest_what_to_run():
    # pytest reads options from its environment too. PYTEST_ADDOPTS set for the workflow or for the job, or written
    # to the job's environment by a step, would deselect tests, or run none with `--collect-only`, in every leg,
    # under a command line that reads as it should.
    workflow = _workflow()
    job = workflow["jobs"][LEGS_JOB]

    assert "env" not in workflow and "env" not in job
    assert "defaults" not in workflow and "defaults" not in job
    # The sweep's variable changes how finely one check cuts a corpus and selects no test. Only a pull request may
    # ask for the short one: the full sweep runs nowhere else in CI than on the base, after a merge.
    assert [step["env"] for step in job["steps"] if "env" in step] == [{
        "LEG": "${{ matrix.leg }}",
        "MORPHEUS_BATCH_SWEEP": "${{ github.event_name == 'pull_request' && 'short' || 'full' }}"
    },
                                                                       {
                                                                           "LEG": "${{ matrix.leg }}",
                                                                           "TESTS": "${{ steps.tests.outcome }}"
                                                                       }]
    assert _step(job, "-m pytest")["id"] == "tests"
    assert not [step["name"] for step in job["steps"] if re.search(r"PYTEST_|GITHUB_ENV|BASH_ENV", step.get("run", ""))]


@pytest.fixture(name="leg_step", scope="module")
def leg_step_fixture(tmp_path_factory):
    """Runs the step of the legs' job that runs pytest, with a `python` that writes down what it is asked to run."""
    folder = tmp_path_factory.mktemp("leg")
    stand_in = folder / "bin" / "python"
    stand_in.parent.mkdir()
    # The list is made by the real script; pytest is only written down, and ends as PYTEST_STATUS says. LIST_FAILS
    # makes the list fail.
    stand_in.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "-m" ] || [ "$2" = "-m" ]; then printf \'%s\\n\' "$@" > "${ASKED}"; '
        'echo "${PYTHONPATH}" > "${RUNNER_TEMP}/path"; exit "${PYTEST_STATUS:-0}"; fi\n'
        'if [ -n "${LIST_FAILS}" ]; then echo "::error::no list" >&2; exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8")
    stand_in.chmod(stand_in.stat().st_mode | stat.S_IXUSR)
    step = _step(_workflow()["jobs"][LEGS_JOB], "-m pytest")

    def run(leg: str, **environment: str):
        asked = folder / "asked"
        asked.unlink(missing_ok=True)
        done = subprocess.run(
            ["bash", "-e", "-c", step["run"]],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{stand_in.parent}{os.pathsep}{os.environ['PATH']}",
                "LEG": leg,
                "ASKED": str(asked),
                "GITHUB_WORKSPACE": REPO_ROOT,
                "RUNNER_TEMP": str(folder),
                **environment
            })

        return (done, asked.read_text(encoding="utf-8").splitlines() if asked.exists() else None)

    # The shell the step names stops at the first command that fails, which `run` above relies on, and has no
    # pipefail, as `run` has none: a pipe after pytest would end the step as the pipe's last command ended.
    assert step["shell"] == "bash -el {0}"

    return run


def test_the_legs_steps_hand_pytest_the_whole_list_each_file_once_and_each_part_once(leg_step):
    handed = []

    for leg in LEG_NUMBERS:
        (done, asked) = leg_step(str(leg))

        assert done.returncode == 0, done.stderr
        assert asked[:3] == ["-P", "-m", "pytest"]

        files = [word for word in asked[3:] if word.startswith("tests/")]
        parts = [word.split("=", maxsplit=1)[1] for word in asked[3:] if word.startswith("--tier-part")]

        assert files == cpu_tier_legs.leg_files(leg)
        # A part is named with its file beside it: the option keeps some of what pytest collects, and collects
        # nothing itself.
        assert {cpu_tier_legs.unit_file(unit) for unit in parts} <= set(files)
        assert len({cpu_tier_legs.unit_file(unit) for unit in parts}) == len(parts)
        handed += parts + [name for name in files if name not in {cpu_tier_legs.unit_file(unit) for unit in parts}]

    # What the steps hand pytest between them is what the script splits: each whole file once, each part once.
    assert sorted(handed) == sorted(cpu_tier_legs.tier_units(cpu_tier_legs.tier_files()))
    assert {cpu_tier_legs.unit_file(unit) for unit in handed} == set(cpu_tier_legs.tier_files())


@pytest.mark.parametrize("leg", LEG_NUMBERS)
def test_a_leg_runs_pytest_as_the_single_run_did(leg_step, leg: int):
    (_, asked) = leg_step(str(leg))
    given = cpu_tier_legs.leg_arguments(leg)

    # What the script gives the leg, word for word, then the single run's options in its order, the plugin that
    # reads the parts, and a report of what each file took. Nothing else: the one thing that selects tests is a
    # part the script named.
    assert asked[3:3 + len(given)] == given
    assert asked[3 + len(given):-1] == SINGLE_RUN_OPTIONS + PARTS_PLUGIN
    assert asked[-1].split("=")[0] == "--junitxml"
    assert [word for word in asked if word.startswith("--tier-part")] == [word for word in given if word[:1] == "-"]


@pytest.mark.parametrize("status", [0, 1])
def test_the_report_of_a_leg_s_seconds_names_the_leg(tmp_path, status: int):
    # Without its leg the report would record a part's seconds as its whole file's.
    step = _step(_workflow()["jobs"][LEGS_JOB], "cpu_tier_legs.py report")
    (done, asked) = _run_step(step,
                              tmp_path, {"python": 'exit "${STATUS}"'},
                              STATUS=str(status),
                              LEG="3",
                              TESTS="failure",
                              RUNNER_TEMP="/somewhere")

    assert step["shell"] == "bash -el {0}"
    assert asked == [
        "-P ci/scripts/cpu_tier_legs.py report /somewhere/cpu-tier-leg.xml --leg 3 --title CPU tier leg 3 "
        "--tests failure"
    ]
    assert done.returncode == status


@pytest.mark.parametrize("status", [1, 2, 5])
def test_a_leg_ends_as_its_pytest_ended(leg_step, status: int):
    # 1 is a failed test, 2 a run that was interrupted, 5 a run that collected no test. The check named for the
    # tiers reads each leg's result, so a leg that passes whatever pytest said (`|| true` after it, a pipe into
    # `tee`, a command after it under `set +e`) is a check that passes with tests failing.
    (done, asked) = leg_step("1", PYTEST_STATUS=str(status))

    assert asked[:3] == ["-P", "-m", "pytest"]
    assert done.returncode == status, (done.stdout, done.stderr)


def test_a_leg_s_pytest_imports_nothing_from_the_repository_but_the_two_plugins(leg_step, tmp_path):
    (_, asked) = leg_step("1", RUNNER_TEMP=str(tmp_path), PYTHONPATH="")

    # What is on the import path ahead of the standard library: one folder, which holds the two and nothing else.
    folder = (tmp_path / "path").read_text(encoding="utf-8").strip()

    assert asked[0] == "-P" and folder == str(tmp_path / "pytest-plugins")
    assert sorted(os.listdir(folder)) == ["gpuless.py", "tier_parts.py"]

    for name in os.listdir(folder):
        with open(os.path.join(folder, name), "rb") as put, open(os.path.join(PLUGIN_FOLDER, name), "rb") as kept:
            assert put.read() == kept.read()


@pytest.mark.parametrize("leg", ["1", "0", str(cpu_tier_legs.LEGS + 1), ""])
def test_a_leg_whose_list_cannot_be_made_fails_before_pytest_runs(leg_step, leg: str):
    (done, asked) = leg_step(leg, **({"LIST_FAILS": "1"} if leg == "1" else {}))

    assert done.returncode != 0
    assert asked is None, "pytest was started with no list to run"


# ---- the parts of a split file ----

COUNTS = re.compile(r"^tier-parts: (\d+) tests deselected by a marker or a keyword, (\d+) left to another part", re.M)
"""The line the plugin ends a run with: what a marker deselected, and what was left to the other parts."""


def _pytest(arguments: list, folder, **environment: str) -> subprocess.CompletedProcess:
    """pytest as a leg starts it, in a process of its own, with the plugins' folder on its path."""
    return subprocess.run(
        [sys.executable, "-P", "-m", "pytest", *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, [PLUGIN_FOLDER, os.environ.get("PYTHONPATH")])),
            **environment
        })


def _collected(done: subprocess.CompletedProcess) -> tuple:
    """Of a run with `--collect-only -q`: the tests it kept, what a marker deselected and what it left to a part."""
    counts = COUNTS.search(done.stdout)

    # 5 is pytest's word for a collection that kept no test, which is an answer here and not a failure.
    assert done.returncode in (0, 5) and counts is not None, (done.stdout, done.stderr)

    tests = [line for line in done.stdout.splitlines() if "::" in line and not line.startswith("tier-parts:")]

    return (tests, int(counts[1]), int(counts[2]))


def _function(test: str) -> str:
    """A collected test's function, below its file and without its parameters."""
    return test.split("::", maxsplit=1)[1].split("[", maxsplit=1)[0]


@pytest.fixture(name="split_files_collected", scope="module")
def split_files_collected_fixture(leg_step) -> dict:
    """
    For each file the table splits: what pytest collects of it whole, and what it collects for each part, with the
    options of the step of the leg that part is given to. Nothing runs; a collection takes a second or two.
    """
    files = cpu_tier_legs.tier_files()
    legs = cpu_tier_legs.split(files, cpu_tier_legs.recorded_seconds())
    collected = {}

    for (name, how) in cpu_tier_legs.live_splits(files).items():
        collected[name] = {}

        for unit in [None] + cpu_tier_legs.part_units(name, how):
            leg = next(number for (number, units) in enumerate(legs, start=1)
                       if (unit or cpu_tier_legs.part_units(name, how)[0]) in units)
            (_, asked) = leg_step(str(leg))
            given = cpu_tier_legs.leg_arguments(leg)
            option = f"--tier-part={unit}"

            # The leg's own step names the part, beside the file; the whole file is the same command without it.
            assert unit is None or (name in asked and option in asked)

            options = [word for word in asked[3 + len(given):] if not word.startswith("--junitxml")]
            collected[name][unit] = _collected(
                _pytest([name] + ([option] if unit else []) + options + ["--collect-only"], REPO_ROOT))

    return collected


def test_every_test_of_a_split_file_is_in_exactly_one_part(split_files_collected: dict):
    assert sorted(split_files_collected) == SPLIT_FILES

    for (name, collected) in split_files_collected.items():
        (whole, _, left) = collected[None]
        parts = [tests for (unit, (tests, _, _)) in collected.items() if unit is not None]
        everywhere = list(itertools.chain.from_iterable(parts))

        assert left == 0 and len(whole) > len(parts)
        # A part with no test is a leg that runs nothing of the file, and a split that shortened nothing.
        assert all(parts), f"a part of {name} holds no test"
        # Every test the whole file runs is in a part, none is in two, and a part runs nothing else.
        assert len(set(everywhere)) == len(everywhere), f"a test of {name} is in two parts"
        assert sorted(everywhere) == sorted(whole), f"the parts of {name} are not its tests"
        # Within a part the tests keep the order the file runs them in.
        assert all(tests == [test for test in whole if test in tests] for tests in parts)


def test_a_test_the_table_names_is_a_part_by_itself(split_files_collected: dict):
    for (name, collected) in split_files_collected.items():
        alone = [test for (test, _) in cpu_tier_legs.SPLIT[name].alone]
        parts = [tests for (unit, (tests, _, _)) in collected.items() if unit is not None]

        for (test, tests) in zip(alone, parts):
            # Its part holds it and nothing else; a name the file no longer holds is a part that is empty, above.
            assert {_function(collected_test) for collected_test in tests} == {test}, name

        assert not {_function(test) for tests in parts[len(alone):] for test in tests} & set(alone)


def test_what_a_marker_deselects_and_what_is_left_to_another_part_are_counted_apart(split_files_collected: dict):
    for (name, collected) in split_files_collected.items():
        (whole, by_marker, _) = collected[None]
        parts = [counts for (unit, counts) in collected.items() if unit is not None]
        every = len(whole) + by_marker

        assert by_marker > 0, f"{name} has no test a marker deselects, and this shows nothing"
        # Over the parts, what the markers deselect is what they deselect of the whole file: a test of another part
        # is left to that part whatever its markers say, and is not counted here as well.
        assert sum(deselected for (_, deselected, _) in parts) == by_marker, name
        # And each part leaves to the others every collected test that is not its own.
        assert sum(left for (_, _, left) in parts) == every * (len(parts) - 1), name
        assert all(len(tests) + deselected + left == every for (tests, deselected, left) in parts), name


SAMPLE = """
import os

import pytest


@pytest.mark.parametrize("value", [os.getpid(), os.urandom(8).hex()], ids=str)
def check_ids_that_differ(value):
    pass


def check_a():
    assert not os.environ.get("TEST_A_FAILS")


@pytest.mark.slowish
@pytest.mark.parametrize("number", range(3))
def check_b(number):
    pass


class TestThing:

    def check_a(self):
        pass

    @pytest.mark.parametrize("number", [1, 2])
    def check_m(self, number):
        pass


class TestOther:

    def check_a(self):
        pass
""".replace("def check_", "def test_") + "".join(f"\n\ndef test_more_{index}():\n    pass\n" for index in range(12))
"""A file of 22 tests of 18 functions: one whose parameters' ids differ between two processes, one whose three
tests a marker deselects, the same name in two classes and outside them, and one that fails when told to. Its tests
are written `check_` here and `test_` in the file: `test_readme_inventory.py` counts this fork's tests by their
definitions, and a sample's are not among them."""

SAMPLE_OPTIONS = ["-p", "tier_parts", "-p", "no:cacheprovider", "-q", "-m", "not slowish"]


def _sample_run(arguments: list, folder, **environment: str) -> subprocess.CompletedProcess:
    """pytest on the sample, with this plugin and none of the plugins the environment would load by itself: they
    are most of a second of every start, and the sample needs none."""
    return _pytest(arguments + SAMPLE_OPTIONS, folder, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", **environment)


@pytest.fixture(name="sample", scope="module")
def sample_fixture(tmp_path_factory):
    """A folder holding the sample file, in a folder of its own with no configuration of pytest above it."""
    folder = tmp_path_factory.mktemp("parts") / "sub"
    folder.mkdir()
    (folder / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    (folder / "test_other.py").write_text("def test_elsewhere():\n    pass\n", encoding="utf-8")

    return folder


def _functions(done: subprocess.CompletedProcess) -> dict:
    """How many tests a `--collect-only` run kept of each function."""
    kept = {}

    for test in _collected(done)[0]:
        kept[_function(test)] = kept.get(_function(test), 0) + 1

    return kept


@pytest.mark.parametrize("split", ["2", "3", "2:test_a", "4:TestThing::test_m,test_a", "3:test_no_such"])
def test_the_parts_of_a_file_hold_each_of_its_tests_once_whatever_its_parameters_are(sample, split: str):
    count = int(split.split(":", maxsplit=1)[0])
    alone = split.split(":", maxsplit=1)[1].split(",") if ":" in split else []
    whole = _functions(_sample_run(["test_sample.py", "--collect-only"], sample))
    parts = [
        _functions(
            _sample_run([
                "test_sample.py",
                "--collect-only",
                f"--tier-part=test_sample.py:{part}/{count}" + split[len(str(count)):]
            ],
                        sample)) for part in range(1, count + 1)
    ]

    assert len(whole) == 17 and sum(whole.values()) == 19, "the sample is not what this test counts on"
    # No function is in two parts, every function is in one, and with every one of its parameters: the two ids
    # that no two processes agree on are both in the part of their function.
    assert sum(len(part) for part in parts) == len(whole)
    assert {name: kept for part in parts for (name, kept) in part.items()} == whole

    for (index, name) in enumerate(alone):
        # A named test is the part of its place among the names, alone; a name the file does not hold is a part
        # that holds nothing, and no test goes missing for it.
        assert list(parts[index]) == ([name] if name in whole else [])


def test_a_test_s_part_is_the_same_in_another_process_and_from_another_folder(sample):
    here = [
        _functions(_sample_run(["test_sample.py", "--collect-only", f"--tier-part=test_sample.py:{part}/3"], sample))
        for part in (1, 2, 3)
    ]

    assert all(here), "a part of the sample holds no test, and this compares nothing"

    for seed in ("1", "2"):
        # Python's own hash of a string changes with this; a part decided by it would change from leg to leg.
        assert [
            _functions(
                _sample_run(["test_sample.py", "--collect-only", f"--tier-part=test_sample.py:{part}/3"],
                            sample,
                            PYTHONHASHSEED=seed)) for part in (1, 2, 3)
        ] == here

    # From the folder above the file is named by another path, and its tests are the same parts.
    assert [
        _functions(
            _sample_run(["sub/test_sample.py", "--collect-only", f"--tier-part=sub/test_sample.py:{part}/3"],
                        sample.parent)) for part in (1, 2, 3)
    ] == here


def _verdict_of(part: int) -> int:
    """For the test below: 1 for the part that is `test_b`'s, 2 for the part `test_a` falls in, 3 for the other."""
    if (part == 1):
        return 1

    return 2 if tier_parts.part_of("test_a", 3, ("test_b", )) == part else 3


def test_a_run_of_a_part_runs_that_part_and_says_what_it_left(sample):
    whole = _sample_run(["test_sample.py"], sample)

    assert whole.returncode == 0 and "19 passed, 3 deselected" in whole.stdout
    assert COUNTS.search(whole.stdout).groups() == ("3", "0")

    (passed, by_marker, left) = (0, 0, 0)

    for part in (1, 2, 3):
        done = _sample_run(["test_sample.py", f"--tier-part=test_sample.py:{part}/3:test_b"], sample, TEST_A_FAILS="1")
        ran = re.search(r"(\d+) passed", done.stdout)
        counts = COUNTS.search(done.stdout)

        # The part of `test_b` holds three tests, all of which the marker deselects: a run that ran nothing fails.
        # The part of `test_a` fails with it, and the third passes, which it could not had it run `test_a` as well.
        assert done.returncode == {1: 5, 2: 1, 3: 0}[_verdict_of(part)], done.stdout
        assert f"test_sample.py:{part}/3:test_b: " in done.stdout
        passed += int(ran[1]) if ran else 0
        by_marker += int(counts[1])
        left += int(counts[2])

    # The three runs between them ran every test but the one that failed, deselected by marker what one run does,
    # and left each of the 22 tests to the two other parts.
    assert (passed, by_marker, left) == (18, 3, 44)


@pytest.mark.parametrize("seed", range(10))
def test_any_test_is_in_one_part_of_any_number_whatever_tests_are_named(seed: int):
    chance = random.Random(seed)
    names = [f"test_{index}" for index in range(40)] + [f"TestThing::test_{index}" for index in range(10)]
    parts = chance.randint(2, 9)
    alone = tuple(chance.sample(names, chance.randint(0, parts - 1)))
    placed = {name: tier_parts.part_of(name, parts, alone) for name in names}

    assert all(1 <= part <= parts for part in placed.values())
    # A named test is the part of its place, by itself; every other is in one of the parts after the named ones.
    assert [placed[name] for name in alone] == list(range(1, len(alone) + 1))
    assert all(placed[name] > len(alone) for name in names if name not in alone)
    # A test added to the file, or taken out of it, moves no other.
    assert {
        name: tier_parts.part_of(name, parts, alone)
        for name in names[5:] + ["test_new"] if name in placed
    } == {
        name: placed[name]
        for name in names[5:]
    }


def test_the_digest_is_the_one_the_parts_were_measured_with():
    # SHA-256 of the name, its first eight bytes as a number: the same in every process and on every machine.
    # These are written down so that a change to it shows as a change, and not as a part that moved between two
    # runs of the same commit.
    assert [tier_parts.part_of(name, 3) for name in ("test_a", "test_b", "TestThing::test_a")] == [3, 2, 1]
    assert [tier_parts.part_of(name, 7) for name in ("test_a", "test_b", "TestThing::test_a")] == [6, 4, 5]


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["test_sample.py", "--tier-part=test_sample.py"], "not FILE:K/N"),
        (["test_sample.py", "--tier-part=test_sample.py:1/2:"], "not FILE:K/N"),
        (["test_sample.py", "--tier-part=test_sample.py:0/2"], "there is no part 0 of 2"),
        (["test_sample.py", "--tier-part=test_sample.py:3/2"], "there is no part 3 of 2"),
        (["test_sample.py", "--tier-part=test_gone.py:1/2"], "there is no file test_gone.py"),
        # Every part a named test's: a test that is not named would run in no part.
        (["test_sample.py", "--tier-part=test_sample.py:1/1:test_a"], "need more parts than 1"),
        (["test_sample.py", "--tier-part=test_sample.py:1/2:test_a,TestThing::test_a"], "need more parts than 2"),
        (["test_sample.py", "--tier-part=test_sample.py:1/3:test_a,test_a"], "named once each"),
        (["test_sample.py", "--tier-part=test_sample.py:1/2", "--tier-part=test_sample.py:2/2"], "is named already"),
        # The part of a file pytest was not given: nothing of it would run, under an option that says a part did.
        (["test_other.py", "--tier-part=test_sample.py:1/2"], "no test was collected from the file"),
    ])
def test_a_part_that_cannot_be_one_stops_the_run_before_any_test(sample, arguments: list, said: str):
    done = _sample_run(arguments, sample)

    assert done.returncode == 4, (done.stdout, done.stderr)
    assert said in done.stderr and "passed" not in done.stdout


def test_a_file_with_no_part_named_runs_whole_beside_one_that_has(sample):
    done = _sample_run(["test_sample.py", "test_other.py", "--tier-part=test_sample.py:1/2:test_a"], sample)

    # `test_a` of the one file and the one test of the other.
    assert done.returncode == 0 and "2 passed, 21 deselected" in done.stdout, done.stdout
    assert COUNTS.search(done.stdout).groups() == ("0", "21")


# ---- the check that stands for the legs ----


def test_one_job_keeps_the_name_of_the_single_job_and_waits_for_every_leg():
    jobs = _workflow()["jobs"]
    named = [key for (key, job) in jobs.items() if job.get("name") == GATE_NAME]

    assert named == ["cpu-tiers"]
    # A matrix job's legs are named after the job, so no other name may start as this one does.
    assert not [job["name"] for (key, job) in jobs.items() if key != "cpu-tiers" and job["name"].startswith(GATE_NAME)]

    gate = jobs["cpu-tiers"]
    tier_jobs = {key for (key, job) in jobs.items() if "linux-64-cpu.lock" in json.dumps(job)}

    # Every job that installs the test environment is part of the tiers, and so is every job one of them waits
    # for. The check needs each of them by name: it reads a result only of a job it names.
    while (not tier_jobs >= {needed for key in tier_jobs for needed in _needs(jobs[key])}):
        tier_jobs |= {needed for key in tier_jobs for needed in _needs(jobs[key])}

    assert {LEGS_JOB, FETCH_JOB} <= tier_jobs and sorted(_needs(gate)) == sorted(tier_jobs)
    # Always: with `needs` alone the job is skipped when a leg fails, and a skipped check satisfies a branch rule.
    assert gate["if"] == "always()"
    assert "continue-on-error" not in gate and not [step for step in gate["steps"] if "continue-on-error" in step]


def test_no_job_the_check_needs_is_skipped_or_allowed_to_fail():
    # GitHub reports a job that failed under `continue-on-error` as a success to the job that needs it, and a step
    # that failed under it does not fail its job: either is a way for the check to pass over a failure. A job with a
    # condition can be skipped, which the check would refuse on every run the condition leaves out.
    jobs = _workflow()["jobs"]
    conditional = {LEGS_JOB: ["Report the seconds each file took"]}

    for key in _needs(jobs["cpu-tiers"]):
        job = jobs[key]

        assert "if" not in job and "continue-on-error" not in job, key
        assert not [step["name"] for step in job["steps"] if "continue-on-error" in step], key
        assert [step["name"] for step in job["steps"] if "if" in step] == conditional.get(key, []), key


def _gate_step() -> dict:
    return _step(_workflow()["jobs"]["cpu-tiers"], "exit 1")


def test_the_check_reads_the_result_of_every_job_it_needs():
    gate = _workflow()["jobs"]["cpu-tiers"]
    step = _gate_step()

    assert sorted(step["env"].values()) == sorted(f"${{{{ needs.{job}.result }}}}" for job in gate["needs"])
    # It runs whatever the steps before it did, and it is the job's last word.
    assert step["if"] == "always()" and gate["steps"][-1] == step
    # The test below runs the script as GitHub runs a step that names no shell. A shell of its own, here or as a
    # default, could be a program that ignores the script and succeeds.
    assert set(step) == {"name", "if", "env", "run"}
    assert "defaults" not in gate and "defaults" not in _workflow()


def test_the_check_passes_only_when_every_needed_job_succeeded():
    step = _gate_step()
    names = sorted(step["env"])
    passed = []

    for results in itertools.product(RESULTS, repeat=len(names)):
        # As GitHub runs a step that names no shell.
        done = subprocess.run(["bash", "-e", "-c", step["run"]],
                              capture_output=True,
                              text=True,
                              check=False,
                              env={
                                  "PATH": os.environ["PATH"], **dict(zip(names, results))
                              })

        if (done.returncode == 0):
            passed.append(results)
        else:
            assert "::error" in done.stdout

    assert passed == [("success", ) * len(names)]


# ---- what ran once ----


@pytest.mark.parametrize("script", ["ci/scripts/gpu_verdict.py", "ci/scripts/stage_throughput.py"])
def test_what_the_single_job_ran_once_runs_once(script: str):
    jobs = _workflow()["jobs"]
    runs = [(key, step) for (key, job) in jobs.items() for step in job["steps"] if script in step.get("run", "")]

    assert len(runs) == 1
    ((key, step), ) = runs
    assert "strategy" not in jobs[key], f"{script} runs once in every leg"
    # Part of the tiers still: the check named for them is the job, or needs the job.
    assert key == "cpu-tiers" or key in jobs["cpu-tiers"]["needs"]
    # The single job ran it unconditionally, or whatever the tests did.
    assert step.get("if") in (None, "always()", "success() || failure()")


@pytest.mark.parametrize("status", [0, 1, 3])
def test_the_throughput_job_ends_as_the_measurement_ended(tmp_path, status: int):
    # The measurement warns about a slow stage and fails only when it cannot measure, as with the model still an
    # LFS pointer. The single job failed then, and the check named for the tiers reads this job's result.
    step = _step(_workflow()["jobs"]["stage-throughput"], "ci/scripts/stage_throughput.py")

    assert step["shell"] == "bash -el {0}"

    (done, asked) = _run_step(step, tmp_path, {"python": 'exit "${STATUS}"'}, STATUS=str(status))

    # As the single job ran it.
    assert asked == ["-P ci/scripts/stage_throughput.py --repeats 3"]
    assert done.returncode == status, (done.stdout, done.stderr)


# ---- the model ----


def _model_steps() -> dict:
    """For each job that fetches the model inventory's LFS files, the step that does."""
    jobs = _workflow()["jobs"]

    return {key: _step(job, "git lfs pull") for (key, job) in jobs.items() if "git lfs pull" in json.dumps(job)}


def test_one_job_downloads_the_model_and_every_job_that_reads_it_waits_for_that_one():
    # The single job downloaded the model when the cache did not hold it. Jobs started beside each other on such a
    # run all find the cache empty and all download: ten times the LFS bandwidth, which the cache is there to
    # spare. So one job has nothing to wait for, and every other job that fetches waits for that one.
    jobs = _workflow()["jobs"]
    fetches = _model_steps()

    assert [key for key in fetches if not _needs(jobs[key])] == [FETCH_JOB]
    assert not [key for key in fetches if key != FETCH_JOB and _needs(jobs[key]) != [FETCH_JOB]]
    assert {LEGS_JOB, "stage-throughput"} <= set(fetches)

    for (key, fetch) in fetches.items():
        steps = jobs[key]["steps"]
        (cache, ) = [step for step in steps if step.get("uses", "").startswith("actions/cache@")]

        # One cache, restored before the fetch that would otherwise download, and one command in every job.
        assert cache["with"] == {
            "path": ".git/lfs/objects", "key": "model-inventory-lfs-${{ hashFiles('models/inventory/**') }}"
        }, key
        assert steps.index(cache) < steps.index(fetch), key
        assert fetch["run"] == fetches[FETCH_JOB]["run"] and "shell" not in fetch and "if" not in fetch, key


LFS_FILES = ("d12f31d6dc * models/inventory/sid-minibert/model.onnx\n"
             "18c7101f3f {} models/inventory/sid-minibert/validation.csv")
"""What `git lfs ls-files` prints: `*` marks a file that is the file, `-` one that is still a pointer."""

GIT_STAND_IN = """case "$1 $2" in
    "lfs pull") exit "${PULL_STATUS:-0}" ;;
    "lfs ls-files") printf '%s\\n' "${LISTED}" ;;
esac"""


def test_the_model_s_step_fails_on_a_file_left_a_pointer_and_on_a_pull_that_failed(tmp_path):
    step = _model_steps()[FETCH_JOB]
    (done, asked) = _run_step(step, tmp_path, {"git": GIT_STAND_IN}, LISTED=LFS_FILES.format("*"))

    assert done.returncode == 0, done.stderr
    # The repository's .lfsconfig excludes everything, and an exclusion wins: without the empty --exclude the pull
    # fetches nothing and says nothing.
    assert "lfs pull --exclude= --include=models/inventory/**" in asked

    (done, asked) = _run_step(step, tmp_path, {"git": GIT_STAND_IN}, LISTED=LFS_FILES.format("-"))

    assert done.returncode != 0 and asked[-1].startswith("lfs ls-files")

    (done, asked) = _run_step(step, tmp_path, {"git": GIT_STAND_IN}, LISTED=LFS_FILES.format("*"), PULL_STATUS="1")

    assert done.returncode != 0 and asked[-1].startswith("lfs pull")


def test_the_jobs_that_read_the_history_check_all_of_it_out():
    # The GPU verdict counts commits, and tests read the tags and upstream's commits: the single job had it all.
    jobs = _workflow()["jobs"]

    for key in ("cpu-tiers", LEGS_JOB):
        (checkout, ) = [step for step in jobs[key]["steps"] if step.get("uses", "").startswith("actions/checkout@")]

        assert checkout["with"]["fetch-depth"] == 0, key


def test_every_job_checks_out_the_tree_its_run_was_started_for():
    # With a `ref:` or a `repository:` a job tests another tree than the pull request's, and passes for it.
    jobs = _workflow()["jobs"]

    for (key, job) in jobs.items():
        (checkout, ) = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]

        assert set(checkout) == {"name", "uses", "with"}, key
        assert set(checkout["with"]) <= {"fetch-depth", "persist-credentials", "submodules"}, key
        assert checkout["with"]["persist-credentials"] is False, key

    # For this event the checkout takes the base branch and not the pull request's merge.
    assert "pull_request_target" not in _workflow()[True]
