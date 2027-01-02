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

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MODULE_PATH = os.path.join(REPO_ROOT, "ci", "scripts", "cpu_env", "make_lock.py")
WORKFLOW = os.path.join(REPO_ROOT, ".github", "workflows", "fork-cpu.yaml")
PACKAGE_URL = re.compile(r"^https://conda\.anaconda\.org/(?P<channel>.+)/(?:linux-64|noarch)/"
                         r"(?P<name>.+)-(?P<version>[^-]+)-(?P<build>[^-]+)\.(?:conda|tar\.bz2)#sha256:[0-9a-f]{64}$")
"""A line of a lock. The digest was an MD5 until 2027-01-02, and two files can be made with one MD5."""

FETCH_MICROMAMBA = "ci/scripts/cpu_env/fetch_micromamba.sh"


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

            assert match is not None, f"not a package URL with the SHA-256 of its file: {line}"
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
    command = ("python -m pip install --no-deps --require-hashes --only-binary :all: \\\n"
               "  -r ci/scripts/cpu_env/linux-64-docs.lock.pip.txt\n")

    assert [step["run"] for step in _steps() if "pip install" in step.get("run", "")] == [command]

    with open(os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "fork_contributing.md"),
              encoding="utf-8") as handle:
        page = handle.read()

    assert page.count("pip install") == page.count(command) == 1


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


def test_render_keeps_the_explicit_list_and_drops_the_exporter_s_preamble():
    explicit = "# This file may be used to create an environment\n# platform: linux-64\n@EXPLICIT\nhttps://a/b\n"
    text = make_lock.render(explicit, {"https://a/b": "c"}, "0" * 64)

    assert text.endswith("# platform: linux-64\n@EXPLICIT\nhttps://a/b#sha256:c\n")
    assert f"{make_lock.HASH_PREFIX}{'0' * 64}\n" in text
    assert "This file may be used" not in text
