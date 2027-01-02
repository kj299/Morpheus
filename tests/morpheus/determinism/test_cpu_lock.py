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
Each of the fork's CI environments has one definition (guide 13, plan items 10, 11 and 14).

`dependencies.yaml` and the CPU lock each named the test environment's packages and channels, and disagreed. A file
key of `dependencies.yaml` is now each environment's definition -- `cpu-test` for the test tiers, `cpu-docs` for the
documentation job, `cpu-build` for the C++ job -- and `ci/scripts/cpu_env/make_lock.py` generates the request file
from it and solves the request into the lock. These hold the three to each other, for every environment, without
solving anything: the request is what the definition says, the lock records the request it was solved from, the lock
holds every package the request names at the version it pins, from the channels it lists, the packages only pip
carries are pinned beside it, and CI installs that lock. They also hold what CI installs to digests: every conda package
and every pip package to its SHA-256, and the program that installs them to its own.
"""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SCRIPTS = os.path.join(REPO_ROOT, "ci", "scripts", "cpu_env")
WORKFLOWS = os.path.join(REPO_ROOT, ".github", "workflows")
WORKFLOW = os.path.join(WORKFLOWS, "fork-cpu.yaml")
PACKAGE_URL = re.compile(r"^https://conda\.anaconda\.org/(?P<channel>.+)/(?:linux-64|noarch)/"
                         r"(?P<name>.+)-(?P<version>[^-]+)-(?P<build>[^-]+)\.(?:conda|tar\.bz2)#sha256:[0-9a-f]{64}$")
"""A line of a lock. The digest was an MD5 until 2027-01-02, and two files can be made with one MD5."""

FETCH_MICROMAMBA = "ci/scripts/cpu_env/fetch_micromamba.sh"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


make_lock = _load("make_lock")
check_advisories = _load("check_advisories")
KEYS = sorted(make_lock.ENVIRONMENTS)
CONDA_KEYS = ["all", "cpu-build", "cpu-docs", "cpu-test", "dev", "runtime"]
"""Every file key of `dependencies.yaml` that writes a request: the three that are locked, and the three a GPU machine
installs by solving."""

GPU_MATRIX = "cuda-128_arch-x86_64"


def _yaml(*path: str) -> dict:
    with open(os.path.join(REPO_ROOT, *path), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


EVERY_WORKFLOW = sorted(os.listdir(WORKFLOWS))
"""Every file there, because one that comes back with a merge from upstream, or a new one, is a workflow too."""


def _workflow(name: str) -> dict:
    with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _lock_lines(key: str) -> list[str]:
    with open(os.path.join(REPO_ROOT, make_lock.ENVIRONMENTS[key]), encoding="utf-8") as handle:
        return handle.read().splitlines()


def _locked(key: str) -> dict:
    """Every package in a lock: name to its version and channel."""
    found = {}

    for line in _lock_lines(key):
        if (line.startswith("https://")):
            match = PACKAGE_URL.match(line)

            assert match is not None, f"not a package URL with the SHA-256 of its file: {line}"
            found[match["name"]] = (match["version"], match["channel"])

    return found


def _request_path(key: str) -> str:
    return make_lock.request_path(key) if key in KEYS else os.path.join(
        "conda", "environments", f"{key}_{GPU_MATRIX}.yaml")


def _requested(key: str) -> tuple[list[str], list[str]]:
    """A definition's packages: every list its file key includes for its own output, as conda packages and as pip's."""
    definition = _yaml("dependencies.yaml")
    output = definition["files"][key]["output"]
    (conda, pip) = ([], [])

    # A file key's matrix has one value per axis here, so a `specific` entry applies when its matrix asks for
    # nothing else: the build key's CUDA version selects the toolkit's packages.
    matrix = {axis: str(values[0]) for (axis, values) in definition["files"][key].get("matrix", {}).items()}

    for name in definition["files"][key]["includes"]:
        section = definition["dependencies"][name]
        entries = list(section.get("common", []))

        for specific in section.get("specific", []):
            entries += [{
                "output_types": specific["output_types"], "packages": chosen["packages"]
            } for chosen in specific["matrices"] if (chosen.get("matrix") or {}).items() <= matrix.items()]

        for entry in entries:
            for package in entry["packages"] if output in entry["output_types"] else []:
                if (isinstance(package, dict)):
                    pip.extend(package["pip"])
                else:
                    conda.append(package)

    return (conda, pip)


def _accepts(spec: str, version: str) -> bool:
    """
    Whether a conda or pip range, as `dependencies.yaml` and the recipe write them, takes a release. Releases are
    compared by their numbers, which is enough for the ones these tests name.
    """

    def numbers(text: str) -> tuple:
        found = [int(number) for number in re.findall(r"\d+", text)]

        while (found and found[-1] == 0):
            found.pop()

        return tuple(found)

    for clause in filter(None, (part.strip() for part in spec.split(","))):
        (operator, bound) = re.fullmatch(r"(>=|<=|==|!=|>|<|=|)\s*(\S+)", clause).groups()
        (asked, have) = (numbers(bound), numbers(version))
        # `=3.5` and `3.5.*` take every 3.5 release, and `==3.5` takes that one.
        series = version == bound or version.startswith(bound.removesuffix("*").rstrip(".") + ".")
        fits = {
            ">=": have >= asked,
            "<=": have <= asked,
            ">": have > asked,
            "<": have < asked,
            "==": have == asked,
            "!=": have != asked,
            "=": series,
            "": series,
        }[operator]

        if (not fits):
            return False

    return True


def _parts(requirement: str) -> tuple[str, str]:
    """A requirement's package name and its range."""
    (name, spec) = re.fullmatch(r"([A-Za-z0-9_.-]+)(.*)", requirement).groups()

    return (name, spec.strip())


@pytest.mark.parametrize("spec, taken, refused",
                         [(">=3.5.10,<3.6", ["3.5.10", "3.5.11"], ["3.5.9", "3.6.0", "3.6.5"]),
                          (">=1.1.1,!=1.2.0", ["1.1.1", "1.2.1"], ["1.1.0", "1.2.0"]),
                          ("=1.5", ["1.5", "1.5.2"], ["1.50.1", "1.4.9"]), ("==8.9.0", ["8.9.0"], ["8.9.1"]),
                          ("3.0.*", ["3.0.12"], ["3.1.0"]), (">=8, <8.2", ["8.1.8"], ["8.2.0", "7.9"]),
                          (">=2.33,<3", ["2.33.0", "2.34.2"], ["2.32.5", "3.0.0"]), ("", ["1.0"], [])])
def test_a_range_is_read_as_the_solver_reads_it(spec: str, taken: list, refused: list):
    assert [version for version in [*taken, *refused] if _accepts(spec, version)] == taken


def test_every_request_file_has_a_key():
    definition = _yaml("dependencies.yaml")

    assert sorted(key for (key, file) in definition["files"].items() if file["output"] == "conda") == CONDA_KEYS
    assert sorted(os.path.basename(_request_path(key))
                  for key in CONDA_KEYS) == sorted(os.listdir(os.path.join(REPO_ROOT, "conda", "environments")))


@pytest.mark.parametrize("key", CONDA_KEYS)
def test_the_request_is_what_the_definition_says(key: str):
    # Three of the six were held to nothing until 2027-01-02: a floor raised in dependencies.yaml and not regenerated
    # was read as done, and the development container went on installing the old one.
    definition = _yaml("dependencies.yaml")
    request = _yaml(_request_path(key))
    (conda, pip) = _requested(key)

    assert [package for package in request["dependencies"] if isinstance(package, str)] == sorted(set(conda))
    assert [package["pip"] for package in request["dependencies"]
            if isinstance(package, dict)] == ([sorted(set(pip))] if pip else [])
    assert request["channels"] == definition["channels"]


def test_the_requirements_file_is_what_the_definition_says():
    path = os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "requirements_morpheus_core_arch-x86_64.txt")

    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle.read().splitlines() if line and not line.startswith("#")]

    assert _yaml("dependencies.yaml")["files"]["morpheus_core"]["output"] == "requirements"
    assert lines == sorted(set(_requested("morpheus_core")[0]))


def test_no_list_of_the_definition_names_a_package_twice():
    # `runtime` had `numba=0.60` and `numba=0.60.0`. The two agreed, and one of them moved alone would not.
    twice = []

    for (name, group) in _yaml("dependencies.yaml")["dependencies"].items():
        blocks = [
            *group.get("common", []),
            *(chosen for specific in group.get("specific", []) for chosen in specific["matrices"])
        ]

        for block in blocks:
            names = [
                _parts(package)[0] for package in block["packages"]
                if isinstance(package, str) and not package.startswith("--")
            ]
            twice += [(name, package) for package in sorted(set(names)) if names.count(package) > 1]

    assert twice == []


@pytest.mark.parametrize("key", KEYS)
def test_the_lock_records_the_request_it_was_solved_from(key: str):
    stated = [line[len(make_lock.HASH_PREFIX):] for line in _lock_lines(key) if line.startswith(make_lock.HASH_PREFIX)]

    assert stated == [make_lock.request_digest(REPO_ROOT, key)
                      ], (f"the request changed without a new lock; run ci/scripts/cpu_env/make_lock.py {key}")


@pytest.mark.parametrize("key", KEYS)
def test_the_lock_holds_every_requested_package_at_its_pin(key: str):
    locked = _locked(key)

    assert len(locked) > 200

    for requirement in _requested(key)[0]:
        (name, spec) = _parts(requirement)

        assert name in locked, f"{requirement} is requested and not in the lock"
        assert _accepts(spec, locked[name][0]), (requirement, locked[name])


@pytest.mark.parametrize("key", KEYS)
def test_every_locked_package_comes_from_a_channel_the_definition_lists(key: str):
    channels = set(_yaml("dependencies.yaml")["channels"])

    assert {channel for (_, channel) in _locked(key).values()} <= channels


def test_every_place_that_names_channels_names_those_that_supply_something():
    # Three more were searched, huggingface ahead of RAPIDS's and NVIDIA's, and no package came from any of them. Who
    # controls a channel can publish `mrc` or `libcudf` there, and a solve would take it from the first that has it.
    with open(os.path.join(REPO_ROOT, "ci", "conda", "recipes", "run_conda_build.sh"), encoding="utf-8") as handle:
        channels = re.findall(r'^CONDA_ARGS_ARRAY\+=\("-c" ".*\}([\w/-]+)"\)$', handle.read(), re.MULTILINE)

    assert channels == ["conda-forge", "rapidsai", "nvidia", "nvidia/label/dev"]
    assert _yaml("dependencies.yaml")["channels"] == channels

    environments = sorted(os.listdir(os.path.join(REPO_ROOT, "conda", "environments")))

    assert len(environments) == 6
    assert [name for name in environments if _yaml("conda", "environments", name)["channels"] != channels] == []
    assert {channel for key in KEYS for (_, channel) in _locked(key).values()} == set(channels)

    # `--add` puts a channel in front of those before it.
    with open(os.path.join(REPO_ROOT, "docs", "source", "conda_packages.md"), encoding="utf-8") as handle:
        added = re.findall(r"^\s*conda config --env --add channels (\S+)", handle.read(), re.MULTILINE)

    assert added[::-1] == channels[:3]

    with open(os.path.join(REPO_ROOT, "docker", "Dockerfile"), encoding="utf-8") as handle:
        searched = re.findall(r"(?:--add channels| -c) ([a-z][\w/-]+)", handle.read())

    assert set(searched) == {"local", *channels}


@pytest.mark.parametrize("key", KEYS)
def test_what_only_pip_carries_is_pinned_beside_the_lock(key: str):
    requested = _requested(key)[1]
    path = os.path.join(REPO_ROOT, make_lock.ENVIRONMENTS[key] + make_lock.PIP_SUFFIX)

    if (not requested):
        assert not os.path.exists(path)
        return

    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()

    pinned = [re.fullmatch(r"([\w.-]+)==[0-9][0-9A-Za-z.]* --hash=sha256:[0-9a-f]{64}", line) for line in lines]

    assert all(pinned), lines
    assert {re.split(r"[<>=!]", spec)[0]
            for spec in requested} <= {match[1].lower().replace("_", "-")
                                       for match in pinned}


@pytest.mark.parametrize("key", KEYS)
def test_the_lock_says_it_is_generated_and_names_no_packages_of_its_own(key: str):
    comments = [line for line in _lock_lines(key) if line.startswith("#")]

    assert any("GENERATED by ci/scripts/cpu_env/make_lock.py" in line for line in comments)
    # The old header carried its own `micromamba create ... python=3.12 morpheus-core=25.06 ...`: a second definition.
    assert not any("micromamba create" in line or "morpheus-core=" in line for line in comments)


def test_ci_installs_every_lock_and_nothing_else():
    with open(WORKFLOW, encoding="utf-8") as handle:
        workflow = yaml.safe_load(handle)

    installed = [
        step["with"]["environment-file"] for job in workflow["jobs"].values() for step in job["steps"]
        if "environment-file" in step.get("with", {})
    ]

    # Each lock by at least one job, and no other file by any. More than one job installs the test environment: the
    # legs of the CPU tiers and the throughput measurement.
    assert sorted(set(installed)) == sorted(path.replace(os.sep, "/") for path in make_lock.ENVIRONMENTS.values())
    assert len(installed) == len([job for job in workflow["jobs"].values() if "environment-file" in json.dumps(job)])


def _steps() -> list[dict]:
    with open(WORKFLOW, encoding="utf-8") as handle:
        return [step for job in yaml.safe_load(handle)["jobs"].values() for step in job["steps"]]


def test_ci_gives_the_action_a_micromamba_it_has_checked_and_lets_it_download_none():
    # The action downloads the release its `micromamba-version` names and compares it with nothing, and that program
    # then installs the environment and checks every digest in the lock. The release's file can be replaced.
    target = "micromamba-checked/micromamba"
    found = 0

    with open(WORKFLOW, encoding="utf-8") as handle:
        jobs = yaml.safe_load(handle)["jobs"]

    for (key, job) in jobs.items():
        for (place, step) in enumerate(job["steps"]):
            if (not step.get("uses", "").startswith("mamba-org/setup-micromamba@")):
                continue

            found += 1
            given = {name: value for (name, value) in step["with"].items() if "micromamba" in name}

            assert given == {
                "micromamba-binary-path": "${{ runner.temp }}/" + target, "download-micromamba": False
            }, key
            # The step just before puts that file there. Nothing lets it fail or skips it.
            assert job["steps"][place - 1] == {
                "name": "Fetch micromamba and check it", "run": f'{FETCH_MICROMAMBA} "${{RUNNER_TEMP}}/{target}"'
            }, key

    assert found == len([step for step in _steps() if "environment-file" in step.get("with", {})]) > 0


def _fetch_micromamba(tmp_path, served: bytes, expected: bytes) -> tuple[subprocess.CompletedProcess, str]:
    """
    Run the script against a `curl` that answers with `served`, the digest in it being that of `expected`: what it
    did, and where it was told to put the program.
    """
    (tmp_path / "bin").mkdir()
    (tmp_path / "served").write_bytes(served)
    curl = tmp_path / "bin" / "curl"
    curl.write_text(
        "#!/bin/bash\n"
        f'printf "%s\\n" "$@" > "{tmp_path}/asked"\n'
        'while [[ "$1" != "--output" ]]; do shift; done\n'
        f'cp "{tmp_path}/served" "$2"\n',
        encoding="utf-8")
    curl.chmod(0o755)

    with open(os.path.join(REPO_ROOT, FETCH_MICROMAMBA), encoding="utf-8") as handle:
        (script, changed) = re.subn(r'(?m)^SHA256="[0-9a-f]{64}"$',
                                    f'SHA256="{hashlib.sha256(expected).hexdigest()}"',
                                    handle.read())

    assert changed == 1
    (tmp_path / "fetch.sh").write_text(script, encoding="utf-8")
    target = tmp_path / "put" / "micromamba"

    return (subprocess.run(["bash", str(tmp_path / "fetch.sh"), str(target)],
                           env={
                               **os.environ, "PATH": f'{tmp_path / "bin"}{os.pathsep}{os.environ["PATH"]}'
                           },
                           capture_output=True,
                           text=True,
                           check=False),
            str(target))


def test_a_micromamba_with_another_digest_is_refused_and_not_left_behind(tmp_path):
    (done, target) = _fetch_micromamba(tmp_path, served=b"something else", expected=b"the release")

    assert done.returncode == 1 and "FAILED: micromamba" in done.stderr
    assert hashlib.sha256(b"something else").hexdigest() in done.stderr
    assert os.listdir(os.path.dirname(target)) == []


def test_the_micromamba_it_names_is_put_in_place_and_can_be_run(tmp_path):
    (done, target) = _fetch_micromamba(tmp_path, served=b"the release", expected=b"the release")

    assert done.returncode == 0, done.stderr
    assert os.listdir(os.path.dirname(target)) == ["micromamba"] and os.access(target, os.X_OK)

    with open(target, "rb") as handle:
        assert handle.read() == b"the release"

    # One named release, over TLS and through redirects that stay on it, and a failure of the server is a failure.
    asked = (tmp_path / "asked").read_text(encoding="utf-8").splitlines()

    assert re.fullmatch(
        r"https://github\.com/mamba-org/micromamba-releases/releases/download/\d+\.\d+\.\d+-\d+/micromamba-linux-64",
        asked[-1])
    assert {"--fail", "--location"} <= set(asked) and asked[asked.index("--proto") + 1] == "=https"


def test_ci_and_the_page_on_contributing_install_the_pip_packages_by_digest():
    # Without these a digest in the file is one pip may not look at, and a package with no wheel would be built here,
    # which runs code of its own.
    command = ("python -P -m pip install --no-deps --require-hashes --only-binary :all: \\\n"
               "  -r ci/scripts/cpu_env/linux-64-docs.lock.pip.txt\n")

    assert [step["run"] for step in _steps() if "pip install" in step.get("run", "")] == [command]

    with open(os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "fork_contributing.md"),
              encoding="utf-8") as handle:
        page = handle.read()

    # At a person's own prompt `-P` is not asked for; the workflow is held to it.
    page = page.replace("python -m pip", "python -P -m pip")

    assert page.count("pip install") == page.count(command) == 1


PYTHON_CALL = re.compile(r"(?:^|[\s;|&(`])python3?(?= )(?P<flag> -P )?", re.MULTILINE)
"""A call of Python in a script, and whether its first option is the one that keeps folders off the import path."""


def test_no_check_lets_a_file_of_the_repository_stand_in_for_a_module():
    # REGRESSION: `python -m pytest` reads the folder it is started in first, and a script the folder it is in. A root
    # pytest.py, or a json.py beside a script, was then what ran, and every required check passed with it.
    texts = {
        f"{name}: {step.get('name')}": step["run"]
        for name in EVERY_WORKFLOW
        for job in _workflow(name)["jobs"].values()
        for step in job["steps"] if "run" in step
    }

    for name in ("fork_lint.sh", "fork_docs.sh", "fork_cpp.sh", "fork_before_push.sh"):
        with open(os.path.join(REPO_ROOT, "ci", "scripts", name), encoding="utf-8") as handle:
            texts[name] = "".join(line for line in handle if not line.lstrip().startswith("#"))

    calls = {name: [call["flag"] for call in PYTHON_CALL.finditer(text)] for (name, text) in texts.items()}

    assert sum(map(len, calls.values())) > 12
    assert {name: flags for (name, flags) in calls.items() if None in flags} == {}


def test_the_workflows_are_the_two_this_repository_wrote():
    assert EVERY_WORKFLOW == ["advisories.yaml", "fork-cpu.yaml"]


@pytest.mark.parametrize("name", EVERY_WORKFLOW)
def test_every_action_ci_runs_is_pinned_to_a_release_commit(name: str):
    # The repository refuses a workflow whose actions are not pinned to a full commit, so a tag here would stop CI
    # before its first step; and a tag can be moved upstream to code nobody here has seen.
    used = [step["uses"] for job in _workflow(name)["jobs"].values() for step in job["steps"] if "uses" in step]

    with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as handle:
        pinned = re.findall(r"^ +(?:- )?uses: ([\w.-]+/[\w.-]+@[0-9a-f]{40}) # v\d+(?:\.\d+)*$",
                            handle.read(),
                            re.MULTILINE)

    assert used and used == pinned


@pytest.mark.parametrize("name", EVERY_WORKFLOW)
def test_a_workflow_reads_the_repository_and_may_do_no_more(name: str):
    workflow = _workflow(name)
    # YAML reads the bare word `on` as true.
    triggers = workflow[True]

    # A file that says nothing gets what the repository's settings give it, which can be to write.
    assert workflow.get("permissions") == {"contents": "read"}
    assert not [key for (key, job) in workflow["jobs"].items() if "permissions" in job or "secrets" in job]
    # Neither of the two that run a stranger's pull request with the base's rights.
    assert set(triggers) <= {"push", "pull_request", "schedule", "workflow_dispatch"}

    with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as handle:
        # It needs no credential, so it names none.
        assert not re.search(r"\$\{\{[^}]*\b(?:secrets|github\.token)\b", handle.read())


@pytest.mark.parametrize("name", EVERY_WORKFLOW)
def test_no_job_keeps_the_checkout_s_token_or_runs_a_branch_s_name(name: str):
    # A checkout writes its token into .git/config unless told not to, where every later step and package can read it.
    # A branch's name put straight into a script is run as part of it; through the environment it is only a value.
    workflow = _workflow(name)
    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]

    assert len(checkouts) == len(workflow["jobs"])
    assert [step["with"].get("persist-credentials") for step in checkouts] == [False] * len(checkouts)
    assert not [step["run"] for step in steps if "${{" in step.get("run", "")]


@pytest.mark.parametrize("name", EVERY_WORKFLOW)
def test_every_job_stops_at_a_time_the_workflow_names(name: str):
    # A job that names no limit runs for six hours before GitHub stops it. A pytest run that hangs in one leg would
    # hold the check named for the tiers, and the pull request, that long.
    jobs = _workflow(name)["jobs"]

    def minutes(limit) -> bool:
        # A whole number, which `true` is to Python and is not here, and no more than an hour.
        return isinstance(limit, int) and not isinstance(limit, bool) and 0 < limit <= 60

    assert not {
        key: job.get("timeout-minutes")
        for (key, job) in jobs.items() if not minutes(job.get("timeout-minutes"))
    }


def test_one_command_runs_every_check_of_the_docs_and_lint_job():
    # A change was pushed with the lint run and the prose check not, because they are two scripts and the page on
    # contributing named one under its checks. `fork_before_push.sh` is every script the job's steps run, in the
    # job's order, and the page names it.
    with open(WORKFLOW, encoding="utf-8") as handle:
        job = yaml.safe_load(handle)["jobs"]["docs-and-lint"]

    with open(os.path.join(REPO_ROOT, "ci", "scripts", "fork_before_push.sh"), encoding="utf-8") as handle:
        commands = [line for line in handle if not line.strip().startswith("#")]

    with open(os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "fork_contributing.md"),
              encoding="utf-8") as handle:
        page = handle.read()

    in_the_job = [
        name for step in job["steps"] for name in re.findall(r"ci/scripts/(fork_\w+\.sh)", step.get("run", ""))
    ]
    in_the_command = [name for line in commands for name in re.findall(r"^\"\$\{SCRIPT_DIR\}/(fork_\w+\.sh)\"", line)]

    assert in_the_job == ["fork_lint.sh", "fork_docs.sh"], "the job's checks changed: change fork_before_push.sh too"
    assert in_the_command == in_the_job
    # Neither is allowed to stop the other from running, as in the job, and either failing fails the command.
    assert all(re.search(rf'{re.escape(name)}".* \|\| FAILED\+=', "".join(commands)) for name in in_the_job)
    # The checks run with nothing taken out of them.
    assert not [line for line in commands if "SKIP_" in line]

    # The lint run by hand says it is one of two.
    with open(os.path.join(REPO_ROOT, "ci", "scripts", "fork_lint.sh"), encoding="utf-8") as handle:
        assert "fork_before_push.sh" in handle.read()

    before_push = page.split("## Checks to run before you push")[1].split("\n## ")[0]

    # The first command the section gives is the one that runs everything, and it says the prose is part of it.
    assert re.search(r"```bash\n(.*?)```", before_push, re.DOTALL).group(1).strip() == "ci/scripts/fork_before_push.sh"
    assert "prose" in before_push and "Vale" in before_push


def test_the_one_command_runs_the_second_check_when_the_first_fails(tmp_path):
    # With stand-ins for the two scripts: the first fails, the second still runs, and the command fails.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    ran = tmp_path / "ran"

    for (name, status) in (("fork_lint.sh", 1), ("fork_docs.sh", 0)):
        (scripts / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "{ran}"\nexit {status}\n', encoding="utf-8")
        (scripts / name).chmod(0o755)

    with open(os.path.join(REPO_ROOT, "ci", "scripts", "fork_before_push.sh"), encoding="utf-8") as handle:
        (scripts / "fork_before_push.sh").write_text(handle.read(), encoding="utf-8")

    done = subprocess.run(["bash", str(scripts / "fork_before_push.sh"), "origin/main"],
                          capture_output=True,
                          text=True,
                          check=False)

    assert ran.read_text(encoding="utf-8").splitlines() == ["fork_lint.sh origin/main", "fork_docs.sh "]
    assert done.returncode == 1 and "FAILED before the push: fork_lint.sh" in done.stdout

    (scripts / "fork_lint.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

    assert subprocess.run(["bash", str(scripts / "fork_before_push.sh")], capture_output=True,
                          check=False).returncode == 0


def test_the_prose_styles_are_committed_and_never_downloaded():
    # `vale sync` fetches the newest release of every style `.vale.ini` lists under Packages. A release could then fail
    # a change that had nothing to do with it, and a failed download did fail a run on main.
    with open(os.path.join(REPO_ROOT, ".vale.ini"), encoding="utf-8") as handle:
        config = handle.read()

    with open(os.path.join(REPO_ROOT, "ci", "scripts", "fork_docs.sh"), encoding="utf-8") as handle:
        commands = [line for line in handle if not line.strip().startswith("#")]

    with open(os.path.join(REPO_ROOT, "ci", "vale", "README.md"), encoding="utf-8") as handle:
        sources = handle.read()

    assert re.search(r"^\s*Packages\s*=", config, re.MULTILINE) is None
    assert not [line for line in commands if "vale sync" in line]

    styles = re.search(r"^BasedOnStyles = (.+)$", config, re.MULTILINE).group(1).split(", ")
    styles.remove("Vale")  # the one style built into Vale

    assert styles, "the prose is checked against no style but Vale's own"

    for style in styles:
        directory = f"ci/vale/styles/{style}"
        tracked = subprocess.run(["git", "ls-files", directory],
                                 cwd=REPO_ROOT,
                                 check=True,
                                 capture_output=True,
                                 text=True).stdout.splitlines()

        assert f"{directory}/LICENSE" in tracked, style
        assert any(path.endswith(".yml") for path in tracked), style
        assert re.search(rf"^\| `styles/{re.escape(style)}` \|.*\| v[\d.]+ \| `[0-9a-f]{{40}}` \|$",
                         sources,
                         re.MULTILINE), style


def test_every_place_that_ships_torch_ships_one_release_without_the_known_flaws():
    """The wheel and the index it comes from are stated in four generated files, and an environment can be stale."""
    stated = {}

    for path in ("conda/environments/all_cuda-128_arch-x86_64.yaml",
                 "conda/environments/dev_cuda-128_arch-x86_64.yaml",
                 "conda/environments/runtime_cuda-128_arch-x86_64.yaml",
                 "python/morpheus/morpheus/requirements_morpheus_core_arch-x86_64.txt",
                 "dependencies.yaml"):
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            text = handle.read()

        pins = re.findall(r"\btorch==(\d+)\.(\d+)\.(\d+)\+(cu\d+)", text)
        indexes = re.findall(r"--extra-index-url https://download\.pytorch\.org/whl/(cu\d+)", text)

        assert len(pins) == len(indexes) == 1, f"{path} states torch {len(pins)} times and its index {len(indexes)}"
        assert pins[0][3] == indexes[0], f"{path} takes a {pins[0][3]} wheel from the {indexes[0]} index"
        stated[path] = pins[0]

    assert len(set(stated.values())) == 1, stated
    # 2.13.0 is the first release that OSV listed no advisory against on 2026-12-31.
    assert all(tuple(map(int, pin[:3])) >= (2, 13, 0) for pin in stated.values()), stated


FLOORS = {
    "libbrotlicommon": ">=1.1.1,!=1.2.0",
    "libwebp": ">=1.6",
    "openssl": ">=3.5.10,<3.6",
    "pillow": ">=13",
    "starlette": ">=1.3.1",
    "scikit-learn": "=1.5",
}
"""The first release of each package without the flaws published against it, as far as the RAPIDS release lets it
move. A ceiling on any of them is how Pillow came to be held at a release with more than fifty. OpenSSL has one because
the series above it, 3.6, is out of support (https://openssl-library.org/source/, read on 2027-01-02) and sorts higher
than 3.5, which is fixed until April 2030: an open floor solves to the series nobody fixes."""


@pytest.mark.parametrize("key", ["all", "dev", "runtime"])
def test_no_environment_admits_a_release_with_a_known_flaw(key: str):
    packages = [package for package in _yaml(_request_path(key))["dependencies"] if isinstance(package, str)]

    for (package, floor) in FLOORS.items():
        assert [spec for (name, spec) in map(_parts, packages) if name == package] == [floor], (key, package)


FLAWED = {
    "c-ares": ["1.32.3", "1.34.6"],  # CVE-2026-33630, fixed in 1.34.7
    "libbrotlicommon": ["1.1.0", "1.2.0"],  # CVE-2026-111497, fixed in 1.1.1 and in 1.2.1
    "mlflow": ["2.18.0", "3.17.0"],  # GHSA-28fh-3wp4-rx6v, fixed in 3.18.0
    "pydantic": ["2.3.0"],  # CVE-2024-3772, fixed in 2.4.0
    "requests": ["2.32.3", "2.32.5"],  # GHSA-gc5v-m9x4-r6x2, fixed in 2.33.0
    "setuptools": ["75.0.0", "78.1.0"],  # CVE-2025-47273, fixed in 78.1.1
}
"""Releases with a flaw published against them, by OSV and NVD on 2027-01-02, which the ranges took."""


def test_no_range_takes_a_release_it_is_there_to_keep_out():
    # A floor was written as the release that fixes a flaw, and a later release that has it again passed it.
    definition = _yaml("dependencies.yaml")
    stated = [("dependencies.yaml", package) for group in definition["dependencies"].values()
              for block in group.get("common", []) for package in block["packages"] if isinstance(package, str)]

    with open(os.path.join(REPO_ROOT, "ci", "conda", "recipes", "morpheus-core", "meta.yaml"),
              encoding="utf-8") as handle:
        stated += [
            ("meta.yaml", package)
            for package in re.findall(r"^ {8}- (?:&\w+ )?([^\s{*][^#{\n]*?) *(?:#.*)?$", handle.read(), re.MULTILINE)
        ]

    found = {(file, name) for (file, package) in stated for name in [_parts(package)[0]] if name in FLAWED}
    taken = [(file, package, version) for (file, package) in stated for (name, spec) in [_parts(package)]
             for version in FLAWED.get(name, []) if _accepts(spec, version)]

    assert taken == []
    # Every package of the table was read from where it is named, so that a name spelled otherwise is not a pass.
    assert found == {("dependencies.yaml", name)
                     for name in FLAWED} | {("meta.yaml", name)
                                            for name in ("mlflow", "pydantic", "requests", "setuptools")}


LOCKED_FLOORS = {
    "krb5": ">=1.22.3",  # CVE-2026-40355 and CVE-2026-40356
    "libbrotlicommon": FLOORS["libbrotlicommon"],
    "libcurl": ">=8.23.0",  # CVE-2026-92392
    "libnghttp2": ">=1.68.1",  # CVE-2026-27135
    "openssl": FLOORS["openssl"],
}
"""Libraries nothing here names that came with a flaw to an environment of CI, with the release that fixes it. The pin
of c-ares at 1.32 held the C++ build's curl, Kerberos and nghttp2 a year back, and no list showed it."""


@pytest.mark.parametrize("key", KEYS)
def test_no_lock_holds_a_library_with_a_known_flaw(key: str):
    locked = _locked(key)

    assert {
        name: locked[name][0]
        for (name, floor) in LOCKED_FLOORS.items() if not _accepts(floor, locked[name][0])
    } == {}


def test_the_prose_checker_is_one_the_committed_style_works_with():
    # The development environment asked for Vale 3.7 and for the styles as two packages more, which nothing reads: the
    # style is committed, and its own file says from which release on it works.
    with open(os.path.join(REPO_ROOT, "ci", "vale", "styles", "write-good", "meta.json"), encoding="utf-8") as handle:
        asked = json.load(handle)["vale_version"]

    definition = _yaml("dependencies.yaml")
    named = {
        package
        for group in definition["dependencies"].values()
        for block in [
            *group.get("common", []), *(chosen for specific in group.get("specific", [])
                                        for chosen in specific["matrices"])
        ]
        for package in block["packages"] if isinstance(package, str) and package.startswith("vale")
    }

    assert named == {f"vale{asked}", "vale"}
    assert _accepts(asked, _locked("cpu-docs")["vale"][0])


def test_no_environment_brings_node_for_the_mock_rest_server(mock_rest_server: str):
    # A program from npm served three fixed answers to one test file. No environment here installed it, and the Node
    # it needed solved to a release whose Brotli flaw is known to be exploited (CVE-2026-111497).
    assert [key for key in CONDA_KEYS for package in _requested(key)[0] if _parts(package)[0] == "nodejs"] == []

    answers = {}
    # No proxy: a runner can have one set, and the server is on this machine.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    for name in ("data", "data-lines", "invalid"):
        with opener.open(f"{mock_rest_server}/api/v1/{name}", timeout=10) as response:
            answers[name] = (response.status, response.headers["Content-Type"], response.read())

    def committed(name: str) -> bytes:
        with open(os.path.join(REPO_ROOT, "tests", "tests_data", name), "rb") as handle:
            return handle.read()

    assert answers["data"] == (200, "application/json", committed("filter_probs.json"))
    assert answers["data-lines"] == (200, "text/plain;charset=UTF-8", committed("filter_probs.jsonlines"))
    assert (answers["invalid"][0], answers["invalid"][2].strip()) == (200, b'{"not_valid":"json')

    # Only what is a mock is answered, whatever path is asked for.
    for path in ("/api/v1/other", "/../conftest.py", "/api/v1/data/GET.mock"):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            opener.open(mock_rest_server + path, timeout=10)


def test_the_pip_pins_are_everything_pip_installed():
    inspected = json.dumps({
        "installed": [
            {
                "metadata": {
                    "name": "exhale", "version": "0.3.7"
                }, "installer": "pip"
            },
            {
                "metadata": {
                    "name": "nvidia_sphinx_theme", "version": "0.0.9"
                }, "installer": "pip"
            },
            # What a requested package brought with it: CI installs with --no-deps, so it has to be listed.
            {
                "metadata": {
                    "name": "pydata_sphinx_theme", "version": "0.24.0"
                }, "installer": "pip"
            },
            {
                "metadata": {
                    "name": "numpy", "version": "1.26.4"
                }, "installer": "conda"
            }
        ]
    })

    pins = make_lock.pip_pins(inspected, ["exhale", "nvidia-sphinx-theme"])

    assert make_lock.pip_requests("dependencies:\n- sphinx>=8.2\n- pip:\n  - exhale>=0.3.7\n"
                                  "  - nvidia-sphinx-theme>=0.0.7\nname: x\n") == ["exhale", "nvidia-sphinx-theme"]
    assert pins == ["exhale==0.3.7", "nvidia_sphinx_theme==0.0.9", "pydata_sphinx_theme==0.24.0"]

    with pytest.raises(ValueError, match="exhale"):
        make_lock.pip_pins(json.dumps({"installed": []}), ["exhale"])

    # Each with the digest pip gives for the file it would install, whichever way it spells the package's name.
    wheels = {
        "exhale": ("0.3.7", "a" * 64),
        "nvidia-sphinx-theme": ("0.0.9", "b" * 64),
        "pydata_sphinx_theme": ("0.24.0", "c" * 64)
    }
    report = {
        "install": [{
            "metadata": {
                "name": name, "version": version
            },
            "download_info": {
                "archive_info": {
                    "hashes": {
                        "sha256": digest
                    }
                }
            }
        } for (name, (version, digest)) in wheels.items()]
    }

    assert make_lock.render_pip(pins, json.dumps(report)).splitlines() == [
        f"exhale==0.3.7 --hash=sha256:{'a' * 64}",
        f"nvidia_sphinx_theme==0.0.9 --hash=sha256:{'b' * 64}",
        f"pydata_sphinx_theme==0.24.0 --hash=sha256:{'c' * 64}",
    ]

    # A package whose file pip gives no digest for is an error, not a line without one.
    with pytest.raises(KeyError, match="exhale"):
        make_lock.render_pip(pins, json.dumps({"install": report["install"][1:]}))


def test_a_lock_is_written_with_the_digest_the_channel_published_for_each_file(tmp_path):
    (zlib, tzdata) = ("https://conda.anaconda.org/conda-forge/linux-64/zlib-1.3.1-hb9d3cd8_2.conda",
                      "https://conda.anaconda.org/conda-forge/noarch/tzdata-2025b-h78e105d_0.conda")
    (tmp_path / "conda-meta").mkdir()

    for (name, url, digest) in (("zlib", zlib, "a" * 64), ("tzdata", tzdata, "b" * 64)):
        (tmp_path / "conda-meta" / f"{name}.json").write_text(json.dumps({
            "name": name, "url": url, "md5": "c" * 32, "sha256": digest
        }),
                                                              encoding="utf-8")

    digests = make_lock.package_digests(str(tmp_path))
    # As micromamba exports it, asked for no MD5; and a digest it gives all the same is not written beside ours.
    explicit = f"# This file may be used to create an environment\n# platform: linux-64\n@EXPLICIT\n{tzdata}\n{zlib}#{'c' * 32}\n"
    lock = make_lock.render(explicit, digests, "d" * 64)

    assert lock.splitlines()[-4:] == [
        "# platform: linux-64", "@EXPLICIT", f"{tzdata}#sha256:{'b' * 64}", f"{zlib}#sha256:{'a' * 64}"
    ]
    assert all(PACKAGE_URL.match(line) for line in lock.splitlines()[-2:])

    with pytest.raises(KeyError, match="zlib"):
        make_lock.render(explicit, {tzdata: "b" * 64}, "d" * 64)


def _record(name: str, version: str, age_days: float, now: float) -> dict:
    return {
        "name": name,
        "version": version,
        "url": f"https://conda.anaconda.org/conda-forge/noarch/{name}-{version}-0.conda",
        "timestamp": int(now - age_days * 86400)
    }


def test_a_new_lock_takes_no_package_built_in_the_last_days():
    # A solve takes the newest build the channel has. On 2027-01-02 that was four packages one and two days old, and a
    # release a stolen account publishes is most often withdrawn within days.
    now = 1798900000.0
    released = {
        "huey": [
            _record("huey", "3.6.1", 1, now), _record("huey", "3.6.0.1", 6.9, now), _record("huey", "3.6.0", 8, now)
        ],
        "zlib": [_record("zlib", "1.3.1", 900, now)],
    }
    asked = []

    def solve(refused: list[str]) -> list[dict]:
        asked.append(list(refused))

        return [
            next(record for record in records if f"{name}!={record['version']}" not in refused)
            for (name, records) in released.items()
        ]

    assert make_lock.without_the_newest(solve, set(), [], now) == ["huey!=3.6.1", "huey!=3.6.0.1"]
    assert asked == [[], ["huey!=3.6.1"], ["huey!=3.6.1", "huey!=3.6.0.1"]]

    # What a committed lock holds already, and what the command names, is taken at any age.
    assert make_lock.without_the_newest(solve, {released["huey"][0]["url"]}, [], now) == []
    assert make_lock.without_the_newest(solve, set(), ["huey"], now) == []

    # An index gives the time in milliseconds too, and a package with no time is not taken for an old one.
    milliseconds = {**released["huey"][0], "timestamp": released["huey"][0]["timestamp"] * 1000}

    assert make_lock.too_new([milliseconds], set(), [], now) == ["huey!=3.6.1"]

    with pytest.raises(KeyError, match="timestamp"):
        make_lock.too_new([{"name": "huey", "version": "3.6.1", "url": "https://a/b"}], set(), [], now)

    # A solve that finds another young build every time ends, and names it.
    with pytest.raises(ValueError, match=r"huey!=9\.\d.*--allow-new"):
        make_lock.without_the_newest(lambda refused: [_record("huey", f"9.{len(refused)}", 1, now)], set(), [], now)


def test_what_the_locks_hold_is_read_from_the_locks():
    urls = make_lock.locked_urls(REPO_ROOT)

    assert all(url.startswith("https://conda.anaconda.org/") and "#" not in url for url in urls)
    assert all({line.partition("#")[0]
                for line in _lock_lines(key) if line.startswith("https://")} <= urls for key in KEYS)


def test_the_lock_maker_solves_and_installs_without_what_is_too_new(tmp_path, monkeypatch):
    # The rule above is worth nothing where `main` does not ask for it. The programs it starts are stood in for.
    (now, commands, environments) = (make_lock.time.time(), [], [])

    for directory in (os.path.dirname(make_lock.LOCK), os.path.dirname(make_lock.REQUEST)):
        (tmp_path / directory).mkdir(parents=True)

    for path in make_lock.ENVIRONMENTS.values():
        (tmp_path / path).write_text("@EXPLICIT\n", encoding="utf-8")

    (tmp_path / make_lock.REQUEST).write_text("dependencies:\n- huey\n", encoding="utf-8")
    (young, old) = (_record("huey", "3.6.1", 1, now), _record("huey", "3.6.0", 30, now))

    def run(command, **_):
        commands.append([part for part in command if part not in ("micromamba", "generator")])
        environments.append(os.environ.get("PIP_UPLOADED_PRIOR_TO"))
        chosen = old if "huey!=3.6.1" in command else young
        output = ""

        if ("--dry-run" in command):
            output = json.dumps({"actions": {"LINK": [chosen]}})
        elif ("export" in command):
            output = f"# platform: linux-64\n@EXPLICIT\n{old['url']}\n"
        elif ("create" in command):
            meta = tmp_path / "prefix" / "conda-meta"
            meta.mkdir(parents=True)
            (meta / "huey.json").write_text(json.dumps({**chosen, "sha256": "a" * 64}), encoding="utf-8")

        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setenv("PIP_UPLOADED_PRIOR_TO", "")
    monkeypatch.setattr(make_lock.subprocess, "run", run)
    arguments = ["cpu-test", "--root", str(tmp_path), "--keep", str(tmp_path / "prefix"), "--micromamba", "micromamba"]

    assert make_lock.main([*arguments, "--generator", "generator"]) == 0
    assert (tmp_path / make_lock.LOCK).read_text(encoding="utf-8").endswith(f"{old['url']}#sha256:{'a' * 64}\n")
    assert [command[-1] for command in commands if "create" in command] == ["--json", "huey!=3.6.1", "huey!=3.6.1"]
    assert set(environments[1:]) == {"P7D"}


def test_render_keeps_the_explicit_list_and_drops_the_exporter_s_preamble():
    explicit = "# This file may be used to create an environment\n# platform: linux-64\n@EXPLICIT\nhttps://a/b\n"
    text = make_lock.render(explicit, {"https://a/b": "c"}, "0" * 64)

    assert text.endswith("# platform: linux-64\n@EXPLICIT\nhttps://a/b#sha256:c\n")
    assert f"{make_lock.HASH_PREFIX}{'0' * 64}\n" in text
    assert "This file may be used" not in text


# ---- the packages held at a release with a published flaw ----


def _held() -> dict:
    with open(check_advisories.HELD, encoding="utf-8") as handle:
        return json.load(handle)


def _osv(monkeypatch, flaws: dict, **changed) -> list:
    """Answer as OSV does, with the flaws given for each package: its identifiers, and the names each goes by."""
    asked = []

    def fetch(path: str, question=None) -> dict:
        if (question is None):
            identifier = path.removeprefix("vulns/")
            names = {one: names for flawed in flaws.values() for (one, names) in flawed.items()}[identifier]

            return {"id": identifier, "aliases": names, **changed}

        asked.extend(question["queries"])

        return {
            "results": [{
                "vulns": [{
                    "id": one
                } for one in flaws[query["package"]["name"]]]
            } if query["package"]["name"] in flaws else {} for query in question["queries"]]
        }

    monkeypatch.setattr(check_advisories, "fetch", fetch)

    return asked


def _as_held() -> dict:
    """What OSV returns today: each advisory under an identifier of its own, which names the one in the list."""
    return {
        entry["package"]: {
            f"GHSA-{entry['package']}-{index}": [name]
            for (index, name) in enumerate(entry["advisories"])
        }
        for entry in _held()["asked"]
    }


def test_every_locked_package_is_asked_about_by_name_and_version(monkeypatch, capsys):
    asked = _osv(monkeypatch, _as_held())

    assert check_advisories.main() == 0
    assert "nothing else" in capsys.readouterr().out

    names = {(query["package"]["name"], query["version"]) for query in asked}

    assert {query["package"]["ecosystem"] for query in asked} == {"PyPI"} and len(names) == len(asked)

    for key in KEYS:
        locked = {(check_advisories.PYPI_NAMES.get(match["name"], check_advisories.normal(match["name"])),
                   match["version"])
                  for match in map(PACKAGE_URL.match, _lock_lines(key)) if match}

        assert len(locked) > 150 and locked <= names, key

    # What pip installs for the documentation, and what the conda recipe and the GPU environments take from PyPI.
    assert {"pydata-sphinx-theme", "torch"} <= {name for (name, _) in names}


def test_a_package_is_asked_about_by_the_name_it_has_on_pypi():
    # conda-forge renames some. This reads the environment the tests run in: which package brought each distribution.
    (renamed, folder) = ({}, os.path.join(sys.prefix, "conda-meta"))
    locked = {match["name"] for key in KEYS for match in map(PACKAGE_URL.match, _lock_lines(key)) if match}

    for entry in os.listdir(folder):
        if (not entry.endswith(".json")):
            continue

        with open(os.path.join(folder, entry), encoding="utf-8") as handle:
            record = json.load(handle)

        for path in record["files"]:
            match = re.search(r"site-packages/([^/]+)-[^-/]+\.dist-info/METADATA$", path)

            if (match and record["name"] in locked and "_vendor" not in path):
                renamed[record["name"]] = check_advisories.normal(match[1])

    # Neither is on PyPI under the name it gives itself: `morpheus` there is another project.
    other = {"morpheus-core": "morpheus", "pynvjitlink": "pynvjitlink-cu12"}
    renamed = {name: known for (name, known) in renamed.items() if known != check_advisories.normal(name)}

    assert len(renamed) > 5
    assert renamed.items() <= (check_advisories.PYPI_NAMES | other).items()


def test_an_advisory_that_is_not_in_the_list_fails_the_run_and_is_named(monkeypatch, capsys):
    flaws = _as_held()
    flaws["numpy"] = {"GHSA-new": ["CVE-2027-0001"]}
    flaws["pillow"]["PYSEC-2027-1"] = []
    _osv(monkeypatch, flaws)

    assert check_advisories.main() == 1

    said = capsys.readouterr().out

    assert "numpy: CVE-2027-0001, GHSA-new is published and not in" in said
    assert "pillow: PYSEC-2027-1 is published and not in" in said


def test_a_held_advisory_that_is_no_longer_returned_fails_the_run(monkeypatch, capsys):
    flaws = _as_held()
    del flaws["lxml"]
    _osv(monkeypatch, flaws)

    assert check_advisories.main() == 1
    assert "lxml: CVE-2026-41066 is in held_advisories.json and OSV does not return it" in capsys.readouterr().out


def test_an_advisory_that_was_withdrawn_is_none(monkeypatch):
    _osv(monkeypatch, {"numpy": {"GHSA-new": []}}, withdrawn="2027-01-01T00:00:00Z")

    assert check_advisories.advisories([("numpy", "1.26.4")]) == {}


@pytest.mark.parametrize("answer",
                         [
                             urllib.error.URLError("no route"), {
                                 "results": []
                             }, {
                                 "code": 3
                             }, {
                                 "results": [{
                                     "next_page_token": "more"
                                 }]
                             }, {
                                 "results": [{
                                     "vulns": [{
                                         "id": "GHSA-1\n::error::x"
                                     }]
                                 }]
                             }
                         ],
                         ids=["no answer", "fewer results", "an error", "more pages", "a name with a line break"])
def test_a_run_that_could_not_ask_is_neither_a_pass_nor_a_finding(monkeypatch, capsys, answer):

    def fetch(path: str, question=None) -> dict:
        if (isinstance(answer, Exception)):
            raise answer

        return answer if question is not None else {"id": path}

    monkeypatch.setattr(check_advisories, "pins", lambda: {("numpy", "1.26.4")})
    monkeypatch.setattr(check_advisories, "fetch", fetch)

    assert check_advisories.main() == 2

    said = capsys.readouterr()

    assert said.out == "" and re.fullmatch(r"OSV could not be asked: \w+\n", said.err)


def test_the_held_list_says_of_each_what_holds_it_and_what_is_reached():
    held = _held()

    assert sorted(held) == ["asked", "read_by_hand"]

    for (part, keys) in (("asked", {"advisories"}), ("read_by_hand", {"version", "page", "read"})):
        names = [entry["package"] for entry in held[part]]

        assert names == sorted(set(names))

        for entry in held[part]:
            assert set(entry) == {"package", "held_by", "reached"} | keys
            assert len(entry["held_by"]) > 20 and re.match("Yes: |No: |On a |CVE-", entry["reached"])


def test_a_library_to_be_read_by_hand_is_read_again_when_a_lock_moves_it():
    # Nothing asks about these. Their page was read for the release written down, so another release needs another read.
    for entry in _held()["read_by_hand"]:
        locked = {
            match["version"]
            for key in KEYS
            for match in map(PACKAGE_URL.match, _lock_lines(key)) if match and match["name"] == entry["package"]
        }

        assert locked == {entry["version"]}, f"{entry['package']}: read {entry['page']} for what is locked now"


def test_the_locks_are_asked_about_every_week():
    workflow = _workflow("advisories.yaml")
    runs = [step["run"] for job in workflow["jobs"].values() for step in job["steps"] if "run" in step]

    assert runs == ["python3 -P ci/scripts/cpu_env/check_advisories.py"]
    assert [re.sub(r"^\d+ \d+", "M H", entry["cron"]) for entry in workflow[True]["schedule"]] == ["M H * * 2"]
    # Nothing that would let the job pass with the step failed, or not run.
    assert not [job for job in workflow["jobs"].values() if {"if", "continue-on-error"} & set(job)]
    assert not [
        step for job in workflow["jobs"].values() for step in job["steps"] if {"if", "continue-on-error"} & set(step)
    ]
