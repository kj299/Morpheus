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
list, a leg that failed under a check that passed. These hold the three to each other:

- the list the legs are made from is the one the single run read, and every file of it is in exactly one leg, by the
  script and by what each leg's step hands pytest;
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

RESULTS = ("success", "failure", "cancelled", "skipped", "")
"""Every result GitHub gives a needed job, and none at all."""


def _load():
    spec = importlib.util.spec_from_file_location("cpu_tier_legs", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


cpu_tier_legs = _load()
LEG_NUMBERS = list(range(1, cpu_tier_legs.LEGS + 1))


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


def test_every_file_is_in_exactly_one_leg():
    files = cpu_tier_legs.tier_files()
    legs = cpu_tier_legs.split(files, cpu_tier_legs.recorded_seconds())

    assert len(legs) == cpu_tier_legs.LEGS
    assert all(legs), "a leg holds no file"
    assert sorted(itertools.chain.from_iterable(legs)) == sorted(files)
    assert sum(len(leg) for leg in legs) == len(files)


def test_the_legs_the_command_prints_are_the_whole_list_each_file_once(capsys):
    printed = []

    for leg in LEG_NUMBERS:
        assert cpu_tier_legs.main(["files", str(leg)]) == 0
        printed.append(capsys.readouterr().out.split())

    files = cpu_tier_legs.tier_files()

    assert sorted(itertools.chain.from_iterable(printed)) == sorted(files)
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

    assert sorted(itertools.chain.from_iterable(after)) == sorted(files + new)
    # Nobody edited a list for them, and every file with a recorded time is in the leg it was in.
    assert [[name for name in leg if name in seconds] for leg in after] == [[name for name in leg if name in seconds]
                                                                            for leg in before]
    assert set(new) <= set(cpu_tier_legs.unrecorded_files(files + new, seconds))


def test_a_renamed_file_runs_under_its_new_name_and_the_old_name_is_reported():
    files = cpu_tier_legs.tier_files()
    seconds = cpu_tier_legs.recorded_seconds()
    (old, new) = (files[3], files[3].replace("test_", "test_renamed_"))
    renamed = [new if name == old else name for name in files]
    legs = cpu_tier_legs.split(renamed, seconds)

    assert sorted(itertools.chain.from_iterable(legs)) == sorted(renamed)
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


@pytest.mark.parametrize("arguments", [["files", "0"], ["files", str(cpu_tier_legs.LEGS + 1)], ["files", "-1"]])
def test_a_leg_that_does_not_exist_prints_no_file_and_fails(capsys, arguments: list):
    assert cpu_tier_legs.main(arguments) == 1

    said = capsys.readouterr()

    assert said.out == "" and "there is no leg" in said.err


def test_with_no_record_to_read_a_leg_prints_no_file_and_fails(tmp_path, capsys):
    # A leg handed an empty list would run nothing and pass; it has to stop where the list is made.
    root = _repository(tmp_path, _names(12))

    assert cpu_tier_legs.main(["--root", root, "files", "1"]) == 1

    said = capsys.readouterr()

    assert said.out == "" and "::error" in said.err


def test_fewer_files_than_legs_is_an_error_and_not_an_empty_leg(tmp_path, capsys):
    root = _repository(tmp_path, _names(cpu_tier_legs.LEGS - 1), seconds={})

    assert cpu_tier_legs.main(["--root", root, "files", str(cpu_tier_legs.LEGS)]) == 1
    assert capsys.readouterr().out == ""


def test_an_unrecorded_file_is_named_in_a_warning_and_printed_with_its_leg(tmp_path, capsys):
    files = _names(12)
    root = _repository(tmp_path, files, seconds={name: 10.0 for name in files[:11]})
    printed = []

    for leg in LEG_NUMBERS:
        assert cpu_tier_legs.main(["--root", root, "files", str(leg)]) == 0
        said = capsys.readouterr()
        printed += said.out.split()
        assert ("::warning" in said.err) == (files[11] in said.out.split())

    assert sorted(printed) == files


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


def test_with_no_report_the_report_step_says_so_and_passes(tmp_path, capsys):
    assert cpu_tier_legs.main(["report", str(tmp_path / "none.xml")]) == 0
    assert "::notice" in capsys.readouterr().out


# ---- the workflow's legs ----


def test_the_matrix_lists_exactly_the_legs_the_split_makes():
    job = _workflow()["jobs"][LEGS_JOB]

    # Nothing but the list: an `include` or `exclude` beside it would add or drop a leg the list does not show.
    assert job["strategy"]["matrix"] == {"leg": LEG_NUMBERS}
    assert _step(job, "cpu_tier_legs.py files")["env"] == {"LEG": "${{ matrix.leg }}"}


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
    assert [step["env"] for step in job["steps"] if "env" in step] == [{"LEG": "${{ matrix.leg }}"}] * 2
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
        'if [ "$1" = "-m" ]; then printf \'%s\\n\' "$@" > "${ASKED}"; exit "${PYTEST_STATUS:-0}"; fi\n'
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


def test_the_legs_steps_hand_pytest_the_whole_list_each_file_once(leg_step):
    handed = []

    for leg in LEG_NUMBERS:
        (done, asked) = leg_step(str(leg))

        assert done.returncode == 0, done.stderr
        assert asked[:2] == ["-m", "pytest"]

        files = [word for word in asked[2:] if word.startswith("tests/")]

        assert files == cpu_tier_legs.leg_files(leg)
        handed += files

    assert sorted(handed) == sorted(cpu_tier_legs.tier_files())


@pytest.mark.parametrize("leg", LEG_NUMBERS)
def test_a_leg_runs_pytest_as_the_single_run_did(leg_step, leg: int):
    (_, asked) = leg_step(str(leg))
    options = [word for word in asked[2:] if not word.startswith("tests/")]

    # The single run's options, in its order, and a report of what each file took; nothing that selects tests.
    assert options[:len(SINGLE_RUN_OPTIONS)] == SINGLE_RUN_OPTIONS
    assert [option.split("=")[0] for option in options[len(SINGLE_RUN_OPTIONS):]] == ["--junitxml"]


@pytest.mark.parametrize("status", [1, 2, 5])
def test_a_leg_ends_as_its_pytest_ended(leg_step, status: int):
    # 1 is a failed test, 2 a run that was interrupted, 5 a run that collected no test. The check named for the
    # tiers reads each leg's result, so a leg that passes whatever pytest said (`|| true` after it, a pipe into
    # `tee`, a command after it under `set +e`) is a check that passes with tests failing.
    (done, asked) = leg_step("1", PYTEST_STATUS=str(status))

    assert asked[:2] == ["-m", "pytest"]
    assert done.returncode == status, (done.stdout, done.stderr)


@pytest.mark.parametrize("leg", ["1", "0", str(cpu_tier_legs.LEGS + 1), ""])
def test_a_leg_whose_list_cannot_be_made_fails_before_pytest_runs(leg_step, leg: str):
    (done, asked) = leg_step(leg, **({"LIST_FAILS": "1"} if leg == "1" else {}))

    assert done.returncode != 0
    assert asked is None, "pytest was started with no list to run"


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
    assert asked == ["ci/scripts/stage_throughput.py --repeats 3"]
    assert done.returncode == status, (done.stdout, done.stderr)


# ---- the model ----


def _model_steps() -> dict:
    """For each job that fetches the model inventory's LFS files, the step that does."""
    jobs = _workflow()["jobs"]

    return {key: _step(job, "git lfs pull") for (key, job) in jobs.items() if "git lfs pull" in json.dumps(job)}


def test_one_job_downloads_the_model_and_every_job_that_reads_it_waits_for_that_one():
    # The single job downloaded the model when the cache did not hold it. Jobs started beside each other on such a
    # run all find the cache empty and all download: nine times the LFS bandwidth, which the cache is there to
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
