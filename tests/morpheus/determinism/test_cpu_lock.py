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
carries are pinned beside it, and CI installs that lock.
"""

import importlib.util
import json
import os
import re
import subprocess

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MODULE_PATH = os.path.join(REPO_ROOT, "ci", "scripts", "cpu_env", "make_lock.py")
WORKFLOW = os.path.join(REPO_ROOT, ".github", "workflows", "fork-cpu.yaml")
PACKAGE_URL = re.compile(r"^https://conda\.anaconda\.org/(?P<channel>.+)/(?:linux-64|noarch)/"
                         r"(?P<name>.+)-(?P<version>[^-]+)-(?P<build>[^-]+)\.(?:conda|tar\.bz2)#(?P<md5>[0-9a-f]{32})$")


def _load():
    spec = importlib.util.spec_from_file_location("make_lock", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


make_lock = _load()
KEYS = sorted(make_lock.ENVIRONMENTS)


def _yaml(*path: str) -> dict:
    with open(os.path.join(REPO_ROOT, *path), encoding="utf-8") as handle:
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

            assert match is not None, f"not a package URL with its checksum: {line}"
            found[match["name"]] = (match["version"], match["channel"])

    return found


def _requested(key: str) -> tuple[list[str], list[str]]:
    """A definition's packages: every list its file key includes, as conda packages and as pip's."""
    definition = _yaml("dependencies.yaml")
    (conda, pip) = ([], [])

    # A file key's matrix has one value per axis here, so a `specific` entry applies when its matrix asks for
    # nothing else: the build key's CUDA version selects the toolkit's packages.
    matrix = {axis: str(values[0]) for (axis, values) in definition["files"][key].get("matrix", {}).items()}

    for name in definition["files"][key]["includes"]:
        section = definition["dependencies"][name]
        entries = list(section.get("common", []))

        for specific in section.get("specific", []):
            assert specific["output_types"] == ["conda"], name
            entries += [{
                "output_types": specific["output_types"], "packages": chosen["packages"]
            } for chosen in specific["matrices"] if (chosen.get("matrix") or {}).items() <= matrix.items()]

        for entry in entries:
            assert entry["output_types"] == ["conda"], name

            for package in entry["packages"]:
                if (isinstance(package, dict)):
                    pip.extend(package["pip"])
                else:
                    conda.append(package)

    return (conda, pip)


@pytest.mark.parametrize("key", KEYS)
def test_the_request_is_what_the_definition_says(key: str):
    definition = _yaml("dependencies.yaml")
    request = _yaml(make_lock.request_path(key))
    (conda, pip) = _requested(key)

    assert definition["files"][key]["output"] == "conda"
    assert [package for package in request["dependencies"] if isinstance(package, str)] == sorted(set(conda))
    assert [package["pip"] for package in request["dependencies"]
            if isinstance(package, dict)] == ([sorted(pip)] if pip else [])
    assert request["channels"] == definition["channels"]


@pytest.mark.parametrize("key", KEYS)
def test_the_lock_records_the_request_it_was_solved_from(key: str):
    stated = [line[len(make_lock.HASH_PREFIX):] for line in _lock_lines(key) if line.startswith(make_lock.HASH_PREFIX)]

    assert stated == [make_lock.request_digest(REPO_ROOT, key)
                      ], (f"the request changed without a new lock; run ci/scripts/cpu_env/make_lock.py {key}")


@pytest.mark.parametrize("key", KEYS)
def test_the_lock_holds_every_requested_package_at_its_pin(key: str):
    locked = _locked(key)

    assert len(locked) > 200

    for spec in _requested(key)[0]:
        (name, pin) = re.match(r"^([A-Za-z0-9_.-]+?)(?:[<>=!].*)?$", spec).group(1), spec.partition("=")[2]

        assert name in locked, f"{spec} is requested and not in the lock"

        if (">" not in spec and "<" not in spec and pin):
            assert locked[name][0] == pin or locked[name][0].startswith(pin + "."), (spec, locked[name])


@pytest.mark.parametrize("key", KEYS)
def test_every_locked_package_comes_from_a_channel_the_definition_lists(key: str):
    channels = set(_yaml("dependencies.yaml")["channels"])

    assert {channel for (_, channel) in _locked(key).values()} <= channels


@pytest.mark.parametrize("key", KEYS)
def test_what_only_pip_carries_is_pinned_beside_the_lock(key: str):
    requested = _requested(key)[1]
    path = os.path.join(REPO_ROOT, make_lock.ENVIRONMENTS[key] + make_lock.PIP_SUFFIX)

    if (not requested):
        assert not os.path.exists(path)
        return

    with open(path, encoding="utf-8") as handle:
        pinned = dict(line.split("==") for line in handle.read().split())

    normal = {name.lower().replace("_", "-") for name in pinned}

    assert {re.split(r"[<>=!]", spec)[0] for spec in requested} <= normal
    assert all(re.fullmatch(r"[0-9][0-9A-Za-z.]*", version) for version in pinned.values()), pinned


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


def test_every_action_ci_runs_is_pinned_to_a_release_commit():
    # The repository refuses a workflow whose actions are not pinned to a full commit, so a tag here would stop CI
    # before its first step; and a tag can be moved upstream to code nobody here has seen.
    with open(WORKFLOW, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip().startswith("uses:")]

    assert lines, "the workflow runs no action"

    for line in lines:
        assert re.fullmatch(r"uses: [\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+(\.\d+)*", line), line


def test_no_job_keeps_the_checkout_s_token_or_runs_a_branch_s_name():
    # A checkout writes its token into .git/config unless told not to, where every later step and package can read it.
    # A branch's name put straight into a script is run as part of it; through the environment it is only a value.
    with open(WORKFLOW, encoding="utf-8") as handle:
        workflow = yaml.safe_load(handle)

    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]

    assert len(checkouts) == len(workflow["jobs"])
    assert [step["with"].get("persist-credentials") for step in checkouts] == [False] * len(checkouts)
    assert not [step["run"] for step in steps if "${{" in step.get("run", "")]


def test_every_job_stops_at_a_time_the_workflow_names():
    # A job that names no limit runs for six hours before GitHub stops it. A pytest run that hangs in one leg would
    # hold the check named for the tiers, and the pull request, that long.
    with open(WORKFLOW, encoding="utf-8") as handle:
        jobs = yaml.safe_load(handle)["jobs"]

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
    "libbrotlicommon": "1.1.1",
    "libwebp": "1.6",
    "pillow": "13",
    "starlette": "1.3.1",
    "scikit-learn": "1.5",
}
"""The first release of each package without the flaws published against it, as far as the RAPIDS release lets it
move. A ceiling on any of them is how Pillow came to be held at a release with more than fifty."""


@pytest.mark.parametrize("name", ["all", "dev", "runtime"])
def test_no_environment_admits_a_release_with_a_known_flaw(name: str):
    request = _yaml("conda", "environments", f"{name}_cuda-128_arch-x86_64.yaml")
    packages = [package for package in request["dependencies"] if isinstance(package, str)]

    for (package, floor) in FLOORS.items():
        specs = [spec for spec in packages if re.split(r"[=<>! ]", spec)[0] == package]
        operator = "=" if package == "scikit-learn" else ">="

        assert specs == [f"{package}{operator}{floor}"], (name, package)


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

    assert make_lock.pip_requests("dependencies:\n- sphinx>=8.2\n- pip:\n  - exhale>=0.3.7\n"
                                  "  - nvidia-sphinx-theme>=0.0.7\nname: x\n") == ["exhale", "nvidia-sphinx-theme"]
    assert make_lock.render_pip(inspected,
                                ["exhale", "nvidia-sphinx-theme"
                                 ]) == ("exhale==0.3.7\nnvidia_sphinx_theme==0.0.9\npydata_sphinx_theme==0.24.0\n")

    with pytest.raises(ValueError, match="exhale"):
        make_lock.render_pip(json.dumps({"installed": []}), ["exhale"])


def test_render_keeps_the_explicit_list_and_drops_the_exporter_s_preamble():
    explicit = "# This file may be used to create an environment\n# platform: linux-64\n@EXPLICIT\nhttps://a/b#c\n"
    text = make_lock.render(explicit, "0" * 64)

    assert text.endswith("# platform: linux-64\n@EXPLICIT\nhttps://a/b#c\n")
    assert f"{make_lock.HASH_PREFIX}{'0' * 64}\n" in text
    assert "This file may be used" not in text
