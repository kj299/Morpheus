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
The conda recipe, the Dockerfile and the container scripts agree with the tree they build.

An image build is the one path nothing in CI runs: it needs a Docker daemon, most of an hour and, for the tests,
a card. So it drifted. The recipe's run requirements said "this should be synced with `runtime` in
dependencies.yaml" and were not; the build script passed a build argument the Dockerfile did not declare; the
runtime image shipped the stages and not the models they score with; and the package's version came from a git tag
this fork does not have. These hold the parts that can be checked without building anything: the lists that must
match do, what the Dockerfile names exists, and the pins a build cannot do without are stated.

The pages and scripts a reader follows are held to the same: an image by its digest, a clone at a commit, no port on
every interface, no Docker socket in a container, and the releases they name are the ones the tree uses.

What they do not check is that the image builds. `ci/conda/recipes/run_conda_build.sh morpheus-core` and
`docker/build_container_release.sh` are the checks of that.
"""

import csv
import hashlib
import importlib.util
import io
import os
import pathlib
import re
import subprocess
import sys
import tomllib
import types
import urllib.request

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RECIPE_DIR = os.path.join("ci", "conda", "recipes", "morpheus-core")
RECIPE = os.path.join(RECIPE_DIR, "meta.yaml")
SMOKE_TEST = os.path.join(RECIPE_DIR, "morpheus_core_test.sh")
CONDA_BUILD = os.path.join("ci", "conda", "recipes", "run_conda_build.sh")
DOCKERFILE = os.path.join("docker", "Dockerfile")
ACTIVATE_SCRIPT = os.path.join("docker", "activate_libstdcxx.sh")
BUILD_SCRIPT = os.path.join("docker", "build_container.sh")
CONTRIBUTING = os.path.join("docs", "source", "developer_guide", "contributing.md")
PRE_COMMIT = ".pre-commit-config.yaml"
SPLUNK_COMPOSE = os.path.join("examples", "splunk_lineage_app", "validate", "docker-compose.yml")
AUDIT = os.path.join("ci", "artifacts", "repository_audit_manifest.csv")
VERSION_SCRIPT = os.path.join("ci", "scripts", "project_version.sh")
"""The files an image build reads, relative to the repository's root."""

PINNED_IMAGE = r"[\w./-]+:\d[\w.-]*@sha256:[0-9a-f]{64}"
"""A version, for a person to read, and the digest that docker goes by."""

REQUIREMENT_NAME = re.compile(r"^(?:&\w+\s+)?([A-Za-z0-9_.-]+)")


def _text(*parts: str) -> str:
    """A file of the repository, by its path from the root."""
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as handle:
        return handle.read()


def _recipe_section(name: str) -> list[str]:
    """
    One requirements list of the recipe, as its entries are written.

    Read by line rather than as YAML: the recipe is a Jinja template, and rendering it needs conda-build. An entry is
    a `- ` line under `<name>:`; an alias (`*mlflow`) is resolved to the entry that anchors it.
    """
    text = _text(RECIPE)
    anchors = dict(re.findall(r"^\s+- &(\w+) (.+?)\s*(?:#.*)?$", text, re.MULTILINE))
    match = re.search(rf"^      {name}:\n((?:        .*\n|\s*\n)+)", text, re.MULTILINE)

    assert match is not None, f"the recipe has no {name} requirements"

    entries = []

    for line in match.group(1).splitlines():
        line = line.strip()

        if (not line.startswith("- ")):
            continue

        entry = line[2:].split("#", 1)[0].strip()

        if (entry.startswith("*")):
            entry = anchors[entry[1:]]
        elif (entry.startswith("&")):
            entry = entry.split(" ", 1)[1]

        entries.append(entry)

    return entries


def _names(entries: list[str]) -> set:
    return {REQUIREMENT_NAME.match(entry).group(1) for entry in entries}


def _runtime_group() -> list[str]:
    """The conda packages of `runtime` in dependencies.yaml: what the runtime environment file installs."""
    with open(os.path.join(REPO_ROOT, "dependencies.yaml"), encoding="utf-8") as handle:
        runtime = yaml.safe_load(handle)["dependencies"]["runtime"]

    return [
        package for block in runtime["common"] if "conda" in block["output_types"] for package in block["packages"]
        if isinstance(package, str)
    ]


BROUGHT_BY_ANOTHER_GROUP = {"cuda-version", "python"}
"""Requirements the runtime environment takes from the groups it includes beside `runtime`: `cudatoolkit` and
`python`."""

INSTALLER_ONLY = {"pip"}
"""What the runtime group names to install the environment's pip packages with, which the package does not run on."""


def test_the_package_runs_on_what_the_runtime_environment_installs():
    # The recipe's own comment asked for this and nothing held it: the package still required the Triton client and
    # the RSS reader after their stages were removed, and did not require the two libraries the model stages score
    # with. A package added to one list and not the other fails here.
    recipe = _names(_recipe_section("run"))
    runtime = _names(_runtime_group())

    assert recipe - BROUGHT_BY_ANOTHER_GROUP == runtime - INSTALLER_ONLY, (
        f"only the recipe requires {sorted(recipe - BROUGHT_BY_ANOTHER_GROUP - runtime)}; "
        f"only the runtime group installs {sorted(runtime - INSTALLER_ONLY - recipe)}")


def test_the_two_pins_a_build_cannot_do_without_are_stated():
    # Both were found by a build that failed. The channel solves an open sysroot to one whose libc the compiler's
    # linker cannot read, and an open gflags to one libarrow does not link, so cudf does not import.
    assert "sysroot_linux-64 =2.28" in _recipe_section("build")

    for section in ("host", "run"):
        assert "gflags 2.2.*" in _recipe_section(section), section

    assert "gflags=2.2" in _runtime_group()

    # The pin was in the recipe and in CI's environment, and the two a reader is told to build in had the open one.
    open_sysroot = []

    for name in sorted(os.listdir(os.path.join(REPO_ROOT, "conda", "environments"))):
        lines = _text("conda", "environments", name).splitlines()

        if (any(line.startswith("- sysroot_linux-64") for line in lines) and "- sysroot_linux-64=2.28" not in lines):
            open_sysroot.append(name)

    assert not open_sysroot, open_sysroot


def test_the_recipe_names_no_package_type():
    # `type: conda_v2` was how an output asked for the `.conda` format. Current conda-build takes the format from its
    # configuration and fails on the key with KeyError 'conda_v2', after it has made the build environment.
    instructions = [line for line in _text(RECIPE).splitlines() if not line.lstrip().startswith("#")]

    assert not any(re.match(r"\s+type:", line) for line in instructions)


def test_the_smoke_test_reads_only_what_the_recipe_ships_with_it():
    # conda-build runs the test in a directory holding the recipe's `source_files` and nothing else of the tree.
    recipe = _text(RECIPE)
    shipped = re.search(r"^      source_files:\n((?:        - .*\n)+)", recipe, re.MULTILINE)

    assert shipped is not None

    files = [line.strip()[2:] for line in shipped.group(1).splitlines()]
    sample = re.search(r'^SAMPLE="(.+)"$', _text(SMOKE_TEST), re.MULTILINE).group(1)

    assert sample in files

    for path in files:
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            first = handle.readline()

        assert not first.startswith("version https://git-lfs"), f"{path} is a Git LFS pointer in a plain clone"


def test_the_smoke_test_needs_no_card():
    # An image build has no GPU, so the package's test cannot be the test suite. It runs a CPU pipeline.
    script = _text(SMOKE_TEST)

    assert "--use_cpu_only" in script
    assert "pytest" not in script


def _cmake_version() -> str:
    return re.search(r"^project\(morpheus\s+VERSION\s+([0-9.]+)", _text("CMakeLists.txt"), re.MULTILINE).group(1)


def test_the_version_has_a_source_when_the_clone_has_no_tag():
    # A clone may carry no tags. The conda build and the release image both took their version from
    # `git describe --tags`, which in such a clone is an error.
    version = subprocess.run([os.path.join(REPO_ROOT, VERSION_SCRIPT)], check=True, capture_output=True,
                             text=True).stdout.strip()
    described = subprocess.run(["git", "-C", REPO_ROOT, "describe", "--tags", "--abbrev=0"],
                               check=False,
                               capture_output=True,
                               text=True)

    if (described.returncode == 0):
        assert version == described.stdout.strip()
    else:
        assert version == f"v{_cmake_version()}"

    assert "project_version.sh" in _text(CONDA_BUILD)

    for script in ("build_container_release.sh", "run_container_release.sh"):
        text = _text("docker", script)

        assert "project_version.sh" in text, script
        assert "git describe" not in text, script


def _stages() -> list[str]:
    return re.findall(r"^FROM .+ AS (\w+)$", _text(DOCKERFILE), re.MULTILINE)


def test_every_stage_the_dockerfile_builds_from_is_one_it_defines():
    text = _text(DOCKERFILE)
    stages = _stages()

    assert len(stages) == len(set(stages)) > 5

    for source in re.findall(r"--from=([\w./:${}-]+)", text):
        assert source in stages, f"--from={source} names no stage; an image named here is not pinned by CONDA_IMAGE"

    for (position,
         parent) in enumerate(re.findall(r"^FROM --platform=\$TARGETPLATFORM (\S+) AS \w+$", text, re.MULTILINE)):
        if (not parent.startswith("${")):
            assert parent in stages[:position], f"stage {stages[position]} builds from {parent} before it is defined"


def test_the_image_starts_from_a_pinned_conda_and_verifies_what_it_downloads():
    text = _text(DOCKERFILE)
    image = re.search(r'^ARG CONDA_IMAGE="(.+)"$', text, re.MULTILINE).group(1)

    assert re.fullmatch(PINNED_IMAGE, image), f"{image} is not a version tag with a digest"

    instructions = [line for line in text.splitlines() if not line.lstrip().startswith("#")]

    assert not any(":latest" in line for line in instructions)
    assert not any("ssl_verify" in line for line in instructions)


def test_every_image_from_a_registry_is_named_by_its_digest():
    # A tag can be moved to another image, and what an image build starts from ends up in every package it makes.
    text = _text(DOCKERFILE)
    digest = re.search(r'^ARG FROM_IMAGE_DIGEST="(.*)"$', text, re.MULTILINE).group(1)
    sources = re.findall(r"^FROM \S+ (\$\{\S+) AS \w+$", text, re.MULTILINE)

    assert re.fullmatch(r"@sha256:[0-9a-f]{64}", digest)
    assert sources[0] == "${CONDA_IMAGE}" and sources[1].endswith("${LINUX_VER}${FROM_IMAGE_DIGEST}")
    assert len(sources) == 2
    assert re.fullmatch(PINNED_IMAGE, yaml.safe_load(_text(SPLUNK_COMPOSE))["services"]["splunk"]["image"])

    # The program that reads the Dockerfile and runs its steps is an image too, and the first line names it.
    assert re.fullmatch(rf"# syntax={PINNED_IMAGE}", text.splitlines()[0])


def test_every_tool_an_image_or_a_package_build_installs_is_named_at_one_version():
    # Without one, a build runs the release of the day. The environments are files, which a solve reads; apt's packages
    # are left as the Dockerfile says.
    installs = []

    for path in (DOCKERFILE, CONDA_BUILD):
        joined = re.sub(r"\\\n", " ", _text(path))
        installs += re.findall(r"\b(?:mamba|conda|pip3?|npm) install\b([^&|;\n]*)", joined)

    packages = [
        word for install in installs for word in re.sub(r"(^|\s)-[nc] \S+", " ", install).replace('"', "").split()
        if not word.startswith("-")
    ]

    loose = {package for package in packages if not re.fullmatch(r"[\w-]+=(\d[\w.]*|\$\{PYTHON_VER\})", package)}

    assert loose == {"morpheus-core"}, "only the package the image has just built is taken at the version it has"
    assert {"boa=", "git=", "git-lfs=", "anaconda-client="} <= {re.sub("=.*", "=", package) for package in packages}


def test_no_step_of_the_image_build_turns_a_protection_off():
    # Upstream sets GIT_CLONE_PROTECTION_ACTIVE=false, which git read in 2.45.1 and the releases of older lines beside
    # it, and in none since.
    assert not re.search(
        r"PROTECTION\w*=|SSL_NO_VERIFY|sslVerify|--no-gpg|--allow-unauthenticated|trusted-host|--insecure",
        _text(DOCKERFILE))


def test_the_root_of_the_repository_asks_for_no_build():
    # Nothing is built there, and `pip install .` reads the table all the same. Upstream's names nvidia-pyindex, whose
    # own setup.py adds a second package index to the user's pip configuration and turns its certificate check off.
    assert "build-system" not in tomllib.loads(_text("pyproject.toml"))

    listed = subprocess.run(["git", "grep", "-l", "-E", "nvidia-pyindex|pypi\\.ngc\\.nvidia\\.com"],
                            cwd=REPO_ROOT,
                            capture_output=True,
                            text=True,
                            check=False).stdout.split()

    assert set(listed) - {"CHANGELOG.md", AUDIT, os.path.relpath(__file__, REPO_ROOT)} == set()


def test_each_pre_commit_hook_is_named_by_a_commit():
    # pre-commit clones these and runs them on a developer's machine, and a tag can be moved to other code.
    text = _text(PRE_COMMIT)
    hooks = yaml.safe_load(text)["repos"]
    added = [name for repo in hooks for hook in repo["hooks"] for name in hook.get("additional_dependencies", [])]

    assert len(hooks) == 4 and all(re.fullmatch(r"[0-9a-f]{40}", str(repo["rev"])) for repo in hooks)
    assert len(re.findall(r"^\s+rev: [0-9a-f]{40} # v?\d+\.\d+\.\d+$", text, re.MULTILINE)) == len(hooks)
    assert added and all(re.fullmatch(r"[\w-]+==[\d.]+", name) for name in added)

    # The release of the two that CI checks with is the one in its lock: isort was four major versions behind.
    lock = _text("ci/scripts/cpu_env/linux-64-cpu.lock")
    for name in ("isort", "yapf"):
        release = re.search(rf"/{name}\n\s+rev: [0-9a-f]{{40}} # v?(\S+)$", text, re.MULTILINE).group(1)
        assert f"/noarch/{name}-{release}-" in lock


def _base_stage() -> str:
    return _text(DOCKERFILE).split(" AS base\n", 1)[1].split("\nFROM ", 1)[0]


@pytest.mark.parametrize("asked, digest, builds",
                         [({}, "@sha256:0", True), ({
                             "CUDA_MINOR_VER": "9"
                         }, "@sha256:0", False), ({
                             "CUDA_REV_VER": "1"
                         }, "@sha256:0", False), ({
                             "LINUX_VER": "24.04"
                         }, "@sha256:0", False), ({
                             "LINUX_VER": "24.04"
                         }, "", True)])
def test_an_image_build_stops_when_the_digest_is_of_another_version(tmp_path, asked, digest, builds):
    # Docker takes the digest and ignores the tag, so a version raised alone would build the old one and say nothing.
    (tmp_path / "os-release").write_text('NAME="Ubuntu"\nID=ubuntu\nVERSION_ID="22.04"\n', encoding="utf-8")
    (command, ) = re.findall(r"^RUN (\. /etc/os-release &&\\\n(?:.*\\\n)+.*)$", _base_stage(), re.MULTILINE)
    given = {
        "CUDA_MAJOR_VER": "12",
        "CUDA_MINOR_VER": "8",
        "CUDA_REV_VER": "0",
        "LINUX_DISTRO": "ubuntu",
        "LINUX_VER": "22.04"
    }
    done = subprocess.run(["bash", "-c", command.replace("/etc/os-release", str(tmp_path / "os-release"))],
                          env={
                              **os.environ, **given, **asked, "FROM_IMAGE_DIGEST": digest, "CUDA_VERSION": "12.8.0"
                          },
                          capture_output=True,
                          text=True,
                          check=False)

    assert (done.returncode == 0) is builds, done.stderr
    assert ("12.8.0-base-ubuntu22.04" in done.stderr) is not builds

    for name in (*given, "FROM_IMAGE_DIGEST"):
        # A build argument given before the first FROM is empty inside a stage that does not name it.
        assert re.search(rf"^ARG {name}$", _base_stage(), re.MULTILINE), name


@pytest.mark.parametrize("given, passed", [(None, None), ("", ""), ("@sha256:12", "@sha256:12")])
def test_the_build_script_passes_a_digest_on_only_when_it_is_given_one(tmp_path, given, passed):
    (tmp_path / "docker").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    (tmp_path / "docker").chmod(0o755)
    environment = {name: value for (name, value) in os.environ.items() if name != "FROM_IMAGE_DIGEST"}
    done = subprocess.run(
        ["bash", os.path.join(REPO_ROOT, BUILD_SCRIPT)],
        cwd=REPO_ROOT,
        env={
            **environment,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "DOCKER_IMAGE_NAME": "a",
            "DOCKER_IMAGE_TAG": "b",
            "DOCKER_TARGET": "runtime",
            "DOCKER_TARGET_ARCH": "amd64",
            **({} if given is None else {
                   "FROM_IMAGE_DIGEST": given
               })
        },
        capture_output=True,
        text=True,
        check=False)
    words = done.stdout.splitlines()

    assert done.returncode == 0 and "CUDA_MINOR_VER=8" in words, done.stderr
    assert [word.split("=", 1)[1] for word in words
            if word.startswith("FROM_IMAGE_DIGEST=")] == ([] if passed is None else [passed])


def _stubbed(tmp_path: pathlib.Path, stubs: dict[str, str], command: list[str],
             **environment: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    """
    Run one of the repository's scripts with programs of these names in place of the real ones: what the script did, and
    the words it gave the last of them, one to an item.
    """
    words = tmp_path / "words"

    for (name, body) in stubs.items():
        (tmp_path / name).write_text(f'#!/bin/bash\n{body}\nprintf "%s\\0" "$@" > "{words}"\n', encoding="utf-8")
        (tmp_path / name).chmod(0o755)

    done = subprocess.run(
        ["bash", *command],
        cwd=REPO_ROOT,
        env={
            **{
                name: value
                for (name, value) in os.environ.items() if not name.startswith(("DOCKER_", "CONDA_"))
            },
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_TARGET_ARCH": "amd64",
            "MORPHEUS_CACHE_DIR": str(tmp_path / "cache"),
            **environment
        },
        capture_output=True,
        text=True,
        check=False)

    return (done, words.read_text(encoding="utf-8").split("\0")[:-1] if words.exists() else [])


STUB_CONDA = '[[ "$1" == "list" ]] && { echo "anaconda-client 1.17.0"; exit; }'
"""A conda that has anaconda-client, so that an upload installs nothing."""


def test_an_upload_passes_the_token_on_and_prints_it_nowhere(tmp_path):
    # It was printed by `set -x`, with the rest of the command, into a log that more people read than may publish.
    token = "not-a-token-0123"
    (done, words) = _stubbed(tmp_path, {"conda": STUB_CONDA}, [CONDA_BUILD, "morpheus-core", "upload"],
                             CONDA_TOKEN=token)

    assert done.returncode == 0, done.stderr
    assert words[words.index("--token") + 1] == token
    assert token not in done.stdout + done.stderr

    # What is passed beside the token is still shown, as it is passed.
    shown = next(line for line in done.stdout.splitlines() if line.startswith("+ conda "))

    assert shown.split()[2:] == [word for word in words if word not in ("--token", token)]


def test_a_build_without_an_upload_passes_no_token(tmp_path):
    (done, words) = _stubbed(tmp_path, {"conda": STUB_CONDA}, [CONDA_BUILD, "morpheus-core"], CONDA_TOKEN="unused")

    assert done.returncode == 0, done.stderr
    assert words[0] == "mambabuild" and words[-1] == "ci/conda/recipes/morpheus-core"
    assert not {"--token", "unused"} & set(words)


def test_the_image_build_is_given_the_token_as_a_secret(tmp_path):
    # `docker history` prints a build argument, and so does the record of a build's provenance.
    text = _text(DOCKERFILE)
    named = re.findall(r"^(?:ARG|ENV) (\w+)", text, re.MULTILINE)

    assert len(named) > 20
    assert [name for name in named if re.search(r"TOKEN|SECRET|PASSWORD|_KEY|CREDENTIAL", name)] == []

    # What its comment tells a reader to pass, passed on by the script that builds the image.
    asked = re.findall(r"^# (--(?:secret|build-arg) \S+)$", text, re.MULTILINE)
    token = "not-a-token-0123"
    (done, words) = _stubbed(tmp_path, {"docker": ""}, [os.path.join("docker", "build_container_release.sh")],
                             DOCKER_EXTRA_ARGS=" ".join(asked),
                             CONDA_TOKEN=token)

    assert asked == ["--secret id=conda_token,env=CONDA_TOKEN", "--build-arg CONDA_UPLOAD=upload"]
    assert done.returncode == 0 and " ".join(asked) in " ".join(words), done.stderr
    assert not any(token in word for word in words) and token not in done.stdout + done.stderr

    # The one command that uploads mounts that secret and reads it from the file the mount makes.
    steps = re.split(r"^(?=[A-Z]+ )", text, flags=re.MULTILINE)
    (upload, ) = [step for step in steps if "./ci/conda/recipes/run_conda_build.sh" in step]

    assert "--mount=type=secret,id=conda_token \\\n" in upload
    assert 'CONDA_TOKEN="$(cat /run/secrets/conda_token 2> /dev/null)" \\\n' in upload


@pytest.mark.parametrize("script", ["run_container_dev.sh", "run_container_release.sh"])
@pytest.mark.parametrize("asked", ["", "1"])
def test_a_container_gets_the_ssh_agent_only_when_asked_and_never_the_host(tmp_path, script, asked):
    # Both scripts mounted the agent of whoever ran them, and the development one was privileged, for a packet capture
    # that this fork removed. What is compiled and installed in there could then sign in as that person.
    agent = tmp_path / "agent"
    agent.touch()
    (done, words) = _stubbed(tmp_path, {"docker": ""}, [os.path.join("docker", script)],
                             SSH_AUTH_SOCK=str(agent),
                             DOCKER_FORWARD_SSH_AGENT=asked)

    assert done.returncode == 0 and words[0] == "run", done.stderr
    assert (f"{agent.resolve()}:/ssh-agent:ro" in words) is ("SSH_AUTH_SOCK=/ssh-agent" in words) is bool(asked)
    assert not any(word.startswith(("--privileged", "/dev", "/var/run", "/run")) for word in words)
    assert [word for word in words if word.startswith("--cap-add")] == ["--cap-add=sys_nice"]
    assert (f"{REPO_ROOT}:/workspace" in words) is (script == "run_container_dev.sh")


def test_the_audit_names_no_switch_a_container_script_does_not_have():
    # Two rows still told of a flag that went with the packet capture, and with it of privileges the scripts do not ask
    # for.
    rows = [row for row in csv.DictReader(io.StringIO(_text(AUDIT))) if row["path"].startswith("docker/run_")]
    named = {(row["path"], switch)
             for row in rows
             for switch in re.findall(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b", row["purpose"])}

    assert len(rows) == 3 and ("docker/run_container.sh", "DOCKER_FORWARD_SSH_AGENT") in named
    assert {(path, switch) for (path, switch) in named if switch not in _text(path)} == set()
    assert not any(word in row["purpose"] for row in rows for word in ("--privileged", "hugepages"))


@pytest.mark.parametrize("script", ["build_container_dev.sh", "run_container_dev.sh"])
def test_the_contributing_page_names_the_tag_the_development_image_gets(tmp_path, script):
    # It named `morpheus:YYMMDD`, a tag neither script gives.
    (done, words) = _stubbed(tmp_path, {"docker": ""}, [os.path.join("docker", script)])
    (image, ) = [word for word in words if word.startswith("morpheus:")]

    assert done.returncode == 0, done.stderr

    page = re.findall(r"will default to (?:the )?`([^`]+)`", _text(CONTRIBUTING))

    assert page == ["morpheus:dev-YYMMDD-amd64", "dev-YYMMDD-amd64"]
    assert re.sub(r"\d{6}", "YYMMDD", image) == page[0]


def test_the_build_script_names_the_image_it_builds_and_the_variable_it_misses(tmp_path):
    # It named `morpheus:` and nothing, from a variable that no script sets, and `DOCKER_IMAGE_TAG` lost its dollar
    # sign.
    script = [os.path.join("docker", "build_container.sh")]
    (done, _) = _stubbed(tmp_path, {"docker": ""}, script, DOCKER_IMAGE_NAME="an-image", DOCKER_IMAGE_TAG="a-tag")

    assert done.returncode == 0, done.stderr
    assert "Building an-image:a-tag with args..." in done.stdout.splitlines()

    for (missing, given) in (("DOCKER_IMAGE_TAG", "DOCKER_IMAGE_NAME"), ("DOCKER_IMAGE_NAME", "DOCKER_IMAGE_TAG")):
        (done, _) = _stubbed(tmp_path, {"docker": ""}, script, **{given: "given"})

        assert done.returncode != 0 and f"Must set ${missing} to build" in done.stderr


def test_the_image_installs_the_package_from_the_channels_it_was_built_against():
    built_against = re.findall(r'^CONDA_ARGS_ARRAY\+=\("-c" ".*\}([\w/-]+)"\)$', _text(CONDA_BUILD), re.MULTILINE)

    assert len(built_against) >= 3

    installs = re.findall(r"mamba install -n morpheus \\\n((?:\s+-c [\w/-]+ \\\n)+)\s+morpheus-core", _text(DOCKERFILE))

    assert len(installs) == 2, "the docs stage and the runtime stage each install the built package"

    for block in installs:
        assert re.findall(r"-c ([\w/-]+)", block) == ["local"] + built_against


def test_every_build_argument_the_script_passes_is_one_the_dockerfile_takes():
    declared = set(re.findall(r"^ARG (\w+)", _text(DOCKERFILE), re.MULTILINE))
    passed = set(re.findall(r"--build-arg (\w+)=", _text(BUILD_SCRIPT)))

    assert len(passed) > 5
    assert passed <= declared, f"build_container.sh passes {sorted(passed - declared)}, which the Dockerfile ignores"


def _fetch_data():
    spec = importlib.util.spec_from_file_location("fetch_data", os.path.join(REPO_ROOT, "scripts", "fetch_data.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_the_runtime_image_ships_the_models_the_stages_score_with():
    # `TC4AbpScoreStage` and `TC7SidScoreStage` read the model inventory from the repository. The image installs the
    # package outside one, so it has to carry the inventory, fetch its Git LFS file and say where it is.
    text = _text(DOCKERFILE)
    runtime = text[text.index("# ============ Stage: runtime ============"):text.
                   index("# ============ Stage: development ============")]

    assert 'COPY --from=git_clone "/tmp/morpheus_repo/models/inventory" "./models/inventory"' in runtime
    assert "ENV MORPHEUS_REPOSITORY=${MORPHEUS_ROOT}" in runtime

    fetched = re.search(r"\./scripts/fetch_data\.py fetch ([\w ]+)$", text, re.MULTILINE).group(1).split()
    datasets = _fetch_data().LFS_DATASETS

    assert "inventory" in fetched
    assert set(fetched) <= set(datasets)
    assert datasets["inventory"] == "models/inventory/**"
    assert os.path.isfile(os.path.join(REPO_ROOT, "models", "inventory", "inventory.json"))


@pytest.mark.parametrize("stage", ["runtime", "development"])
def test_each_image_loads_the_environment_s_cxx_runtime_first(stage: str):
    # Torch before Morpheus otherwise loads Ubuntu 22.04's, and MRC and cuDF then fail to import.
    text = _text(DOCKERFILE)
    body = text[text.index(f"# ============ Stage: {stage} ============"):].split("\n# ============ Stage: ")[0]

    assert re.search(r"^COPY .*docker/activate_libstdcxx\.sh\"? /opt/conda/envs/morpheus/etc/conda/activate\.d/$",
                     body,
                     re.MULTILINE)


def test_the_cxx_runtime_is_put_first_once_and_only_where_there_is_one(tmp_path: pathlib.Path):
    script = os.path.join(REPO_ROOT, ACTIVATE_SCRIPT)
    library = tmp_path / "lib" / "libstdc++.so.6"

    def activated(preload: str, times: int) -> str:
        # `set -u` and printf are the shell's own, so nothing here is started under the preload.
        commands = f'LD_PRELOAD="{preload}"; ' + f'. "{script}"; ' * times + 'printf "%s" "$LD_PRELOAD"'
        environment = {"PATH": os.environ["PATH"], "CONDA_PREFIX": str(tmp_path)}

        return subprocess.run(["bash", "-uc", commands], env=environment, check=True, capture_output=True,
                              text=True).stdout

    assert activated("", 1) == ""

    library.parent.mkdir()
    library.touch()

    assert activated("", 2) == str(library)
    assert activated("/other.so", 2) == f"{library}:/other.so"


@pytest.mark.parametrize("name", ["dev", "runtime"])
def test_the_environment_file_each_image_copies_exists(name: str):
    # The Dockerfile copies `<name>_cuda-<major><minor>_arch-<arch>.yaml`. The script that builds it once offered
    # arm64, whose files the audit removed.
    text = _text(DOCKERFILE)
    major = re.search(r"^ARG CUDA_MAJOR_VER=(\d+)$", text, re.MULTILINE).group(1)
    minor = re.search(r"^ARG CUDA_MINOR_VER=(\d+)$", text, re.MULTILINE).group(1)
    arch = re.search(r"^ARG REAL_ARCH=(\w+)$", text, re.MULTILINE).group(1)

    assert os.path.isfile(
        os.path.join(REPO_ROOT, "conda", "environments", f"{name}_cuda-{major}{minor}_arch-{arch}.yaml"))
    assert "aarch64" not in _text(BUILD_SCRIPT)


READ_AND_RUN = (".md", ".rst", ".sh", ".yml", ".yaml")
"""What a reader follows or runs by hand. The change log is upstream's and tells what was, so it is not read."""

CONTRIBUTING = os.path.join("docs", "source", "developer_guide", "contributing.md")
KAFKA_TESTING = os.path.join("docs", "source", "developer_guide", "kafka_testing.md")
GETTING_STARTED = os.path.join("docs", "source", "getting_started.md")
CONDA_PACKAGES = os.path.join("docs", "source", "conda_packages.md")

COMMAND_START = r"(?:^|[`;&|(])[ \t]*(?:[-*>$] |\d+\. )?[ \t]*(?:sudo )?(?:\w+=\S* )*"
"""Where a command can begin: a line, a code span, or after another command. Prose that mentions one is not read."""

DOCKER_FLAGS = re.compile(r"-[ditPq]+|--(?:detach|interactive|tty|rm|init|privileged|read-only|publish-all|quiet|"
                          r"no-healthcheck|all-tags|oom-kill-disable|sig-proxy|disable-content-trust)")
"""The options of `docker run` and `docker pull` with no value after them. Any other takes the next word."""


def _docker_command(arguments: str) -> tuple[str | None, list[tuple[str, str]]]:
    """The image `docker run` or `docker pull` is given, and the options before it, each with its value."""
    options = []
    words = iter(re.sub(r"\$\([^()]*\)", "$X", arguments).split())

    for word in words:
        if (not word.startswith("-")):
            return (word.strip("\"'"), options)

        if ("=" in word):
            options.append(tuple(word.split("=", 1)))
        elif (DOCKER_FLAGS.fullmatch(word)):
            options.append(("-P" if re.fullmatch(r"-\w*P\w*", word) else word, ""))
        elif (not word.startswith("--") and len(word) > 2):
            options.append((word[:2], word[2:]))
        else:
            options.append((word, next(words, "")))

    return (None, options)


def _published(text: str) -> list[str]:
    """The ports a compose file publishes, as its short form writes them, in a file or in a block on a page."""
    entries = []

    for block in re.findall(r"^[ \t]*ports:[ \t]*(?:#.*)?\n((?:[ \t]*(?:#.*|- .*)?\n)+)", text + "\n", re.MULTILINE):
        entries.extend(
            re.findall(r"^[ \t]*- [\"']?([\d.:\[\]a-f-]*\d)(?:/\w+)?[\"']?[ \t]*(?:#.*)?$", block, re.MULTILINE))

    for block in re.findall(r"^[ \t]*ports:[ \t]*\[(.+)\]", text, re.MULTILINE):
        entries.extend(entry.strip(" \"'") for entry in block.split(","))

    return entries


def _taken_on_trust(text: str) -> list[str]:
    """
    What a page or a script has its reader run that somebody else can change, or that opens the reader's machine: an
    image with no digest, Docker's socket in a container, a port on every interface, another project with no commit.
    An image or an address written as a variable passes.
    """
    text = re.sub(r"[ \t]*\\\n[ \t]*", " ", text)
    found = []
    images = re.findall(r"^[ \t]*(?:- )?image:[ \t]+[\"']?([^\s\"'#]+)", text, re.MULTILINE)
    images += re.findall(r"\b\w*IMAGE=[\"']?([^\s\"'`]+)", text)
    ports = _published(text)

    for arguments in re.findall(COMMAND_START + r"docker (?:container |image )?(?:run|create|pull)[ \t]+([^`\n]+)",
                                text,
                                re.MULTILINE):
        (image, options) = _docker_command(arguments)
        images.append(image)
        ports.extend(value or "every port" for (name, value) in options
                     if name in ("-p", "--publish", "-P", "--publish-all"))

    for image in images:
        if (image is None or ("$" not in image and image != "..." and not re.fullmatch(PINNED_IMAGE, image))):
            found.append(f"image {image}")

    found.extend(f"port {port}" for port in ports if not re.match(r"127\.0\.0\.1:|\[::1\]:", port))
    found.extend(f"socket {mount}"
                 for mount in re.findall(r"\S*docker\.sock\S*:\S*|(?:source|src)\s*[:=]\s*\S*docker\.sock", text))

    for clone in re.split(COMMAND_START + r"git clone\b", text, flags=re.MULTILINE)[1:]:
        address = re.search(r"(?:https?|ssh|git)://[^\s`]+|git@[^\s`]+", clone.split("\n", 1)[0])

        if (address is not None and not re.fullmatch(r"https://github\.com/kj299/Morpheus(\.git)?", address.group())
                and not re.search(r"\bgit (?:-C \S+ )?(?:checkout|switch|reset)\b.*\b[0-9a-f]{40}\b", clone)):
            found.append(f"clone {address.group()}")

    return found


def test_no_page_or_script_has_a_reader_run_what_somebody_else_can_change():
    # Until 2027-01-02 the Kafka pages cloned one person's repository at its newest commit and ran that person's image,
    # untagged, with Docker's socket in the container, which is control of the host. Two pages cloned NVIDIA's
    # repository and then named files only this one has.
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    found = {}

    for name in tracked.splitlines():
        if (name.endswith(READ_AND_RUN) and name != "CHANGELOG.md"):
            taken = _taken_on_trust(_text(name))

            if (taken):
                found[name] = taken

    assert found == {}, f"images without a digest, open ports, sockets and clones without a commit: {found}"


@pytest.mark.parametrize(
    "line, found",
    [
        ("docker run --rm -it -v $PWD:/workspace someone/kafka /bin/bash", ["image someone/kafka"]),
        ("    sudo docker pull nvcr.io/a/b:25.10-runtime", ["image nvcr.io/a/b:25.10-runtime"]),
        ("run `docker run -e A=1 redis:7.4` first", ["image redis:7.4"]),
        (f"docker run --user $(id -u):$(id -g) -d \\\n  a/b:1.0@sha256:{'0' * 64} sh", []),
        ("export KAFKA_IMAGE=apache/kafka:3.9.2", ["image apache/kafka:3.9.2"]),
        ("docker run --rm ${KAFKA_IMAGE} bash", []),
        ("    image: splunk/splunk:latest", ["image splunk/splunk:latest"]),
        ("docker run -p 9092:9092 ${IMAGE}", ["port 9092:9092"]),
        ("docker run --publish=0.0.0.0:80:80 ${IMAGE}", ["port 0.0.0.0:80:80"]),
        ("docker run -dP ${IMAGE}", ["port every port"]),
        ("docker run -p 127.0.0.1:9092:9092 ${IMAGE}", []),
        ('ports:\n  # all of them\n  - "0.0.0.0::9092"\n  - "127.0.0.1:1:1"  # one', ["port 0.0.0.0::9092"]),
        ('ports: ["8000:8000"]', ["port 8000:8000"]),
        ("docker run -v /var/run/docker.sock:/var/run/docker.sock ${IMAGE}",
         ["socket /var/run/docker.sock:/var/run/docker.sock"]),
        ("git clone https://github.com/a/b.git", ["clone https://github.com/a/b.git"]),
        ("git clone https://github.com/nv-morpheus/Morpheus.git $ROOT",
         ["clone https://github.com/nv-morpheus/Morpheus.git"]),
        (f"git clone https://github.com/a/b.git\ngit -C b checkout {'a' * 40}", []),
        ("git clone https://github.com/kj299/Morpheus.git $ROOT", []),
        ("A package in a container (`docker run ... npx pkg`), or `git clone` alone", []),
    ])
def test_what_a_reader_would_take_on_trust_is_seen(line: str, found: list):
    assert _taken_on_trust(line) == found


INSTALLS = re.compile(r"\b(?:pip|conda|mamba|micromamba) (?:env )?(?:install|create|update)[ \t]+([^`\n]+)")


def _without_a_version(text: str) -> list[str]:
    """The packages a page's install commands name with no version. A lock or an environment file brings its own."""
    found = []

    for arguments in INSTALLS.findall(re.sub(r"[ \t]*\\\n[ \t]*", " ", text)):
        arguments = re.sub(r"(?:^|\s)(?:-c|-n|--channel|--name)[ =]\S+", " ", arguments.split(" #", 1)[0])

        if (not re.search(r"(?:^|\s)(?:-r|-f|--requirement|--file)[ =]", arguments)):
            found.extend(word for word in arguments.split()
                         if not word.startswith("-") and not re.search(r"[=<>]=?\d", word))

    return found


def test_every_package_a_page_has_a_reader_install_has_a_version():
    # Installed by name alone, a tool is whatever was published last, and the file generator writes another file.
    pages = subprocess.run(["git", "ls-files", "docs/source"],
                           cwd=REPO_ROOT,
                           check=True,
                           capture_output=True,
                           text=True).stdout.splitlines()
    found = {page: _without_a_version(_text(page)) for page in pages if page.endswith((".md", ".rst"))}

    assert {page: names for (page, names) in found.items() if names} == {}
    assert _without_a_version("    mamba install -c conda-forge jq \\\n  'a=1.2' b\n`pip install -r x.txt`") == [
        "jq", "b"
    ]

    release = re.search(r"^\s+rev: [0-9a-f]{40} # v([\d.]+)\n\s+hooks:\n\s+- id: rapids-dependency-file-generator$",
                        _text(".pre-commit-config.yaml"),
                        re.MULTILINE).group(1)

    assert re.findall(r"pip install rapids-dependency-file-generator==([\d.]+)", _text(CONTRIBUTING)) == [release]


def test_the_pages_install_the_release_the_cpu_environment_does():
    # Both pages named 25.10, the version in this fork's sources, which upstream released as neither.
    release = re.search(r"^\s+- morpheus-core=([\d.]+)$", _text("dependencies.yaml"), re.MULTILINE).group(1)

    assert re.findall(r"morpheus-core=([\d.]+)", _text(CONDA_PACKAGES)) == [release]
    assert set(re.findall(r"/morpheus:([\d.]+)-runtime@", _text(GETTING_STARTED))) == {release}


def test_the_development_image_has_the_tag_the_page_gives_it():
    default = re.compile(r'^export DOCKER_IMAGE_TAG=\$\{DOCKER_IMAGE_TAG:-"(.+)"\}$', re.MULTILINE)
    tags = {default.search(_text("docker", f"{name}_container_dev.sh")).group(1) for name in ("build", "run")}

    assert len(tags) == 1

    tag = tags.pop().replace("$(date +'%y%m%d')", "YYMMDD").replace("${DOCKER_TARGET_ARCH}", "amd64")

    # The image, what its six digits stand for, and the tag again where the container is started
    assert re.findall(r"`([\w:-]*YYMMDD[\w-]*)`", _text(CONTRIBUTING)) == [f"morpheus:{tag}", "YYMMDD", tag]


def test_the_file_the_message_about_a_missing_package_names_is_there():
    # The audit's check of the paths a file names passes over the tests, which make paths up. This one is a reader's.
    named = re.findall(r"conda/environments/\S+?\.yaml", _text("tests", "conftest.py"))

    assert named
    assert [path for path in named if not os.path.isfile(os.path.join(REPO_ROOT, path))] == []


def test_the_kafka_page_does_not_say_ci_runs_tests_it_leaves_out():
    scripts = subprocess.run(["git", "ls-files", ".github", "ci/scripts"],
                             cwd=REPO_ROOT,
                             check=True,
                             capture_output=True,
                             text=True).stdout.splitlines()
    run = [name for name in scripts if name.endswith((".yaml", ".yml", ".sh")) and "--run_kafka" in _text(name)]

    assert ("This fork's CI does not run them: no job passes `--run_kafka`." in _text(KAFKA_TESTING)) == (not run)


def _download_kafka(monkeypatch, tmp_path: pathlib.Path) -> tuple:
    """
    `ci/scripts/download_kafka.py` with a file of this machine as its archive and a stand-in for the package it hands
    the archive to, and the list of what that package was handed.
    """
    handed = []
    package = types.ModuleType("pytest_kafka")
    package.__file__ = str(tmp_path / "pytest_kafka" / "__init__.py")
    installer = types.ModuleType("pytest_kafka.install")

    def set_up_kafka(kafka_url: str, kafka_tar_rootdir: str, extract_location: str):
        with urllib.request.urlopen(kafka_url) as answer:
            handed.append((answer.read(), kafka_tar_rootdir, extract_location))

    installer.set_up_kafka = set_up_kafka
    monkeypatch.setitem(sys.modules, "pytest_kafka", package)
    monkeypatch.setitem(sys.modules, "pytest_kafka.install", installer)

    for name in ("URL", "TAR_DIR", "SHA512"):
        monkeypatch.delenv(f"MORPHEUS_KAFKA_{name}", raising=False)

    (tmp_path / "kafka.tgz").write_bytes(b"the archive")
    spec = importlib.util.spec_from_file_location("download_kafka",
                                                  os.path.join(REPO_ROOT, "ci", "scripts", "download_kafka.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return (module, handed)


def test_the_kafka_the_tests_download_is_the_release_the_pages_start(monkeypatch, tmp_path):
    (module, _) = _download_kafka(monkeypatch, tmp_path)
    images = re.findall(r"KAFKA_IMAGE=(\S+)", _text(CONTRIBUTING) + _text(KAFKA_TESTING))
    release = re.fullmatch(r"apache/kafka:([\d.]+)@sha256:[0-9a-f]{64}", images[0]).group(1)

    assert len(images) == 2 and len(set(images)) == 1
    # The download server drops older releases. The one named here until 2027-01-02 was gone from it.
    assert module.DEFAULT_KAFKA_URL == f"https://archive.apache.org/dist/kafka/{release}/kafka_2.13-{release}.tgz"
    assert module.DEFAULT_KAFKA_TAR_ROOTDIR == f"kafka_2.13-{release}/"
    assert re.fullmatch(r"[0-9a-f]{128}", module.DEFAULT_KAFKA_SHA512)


@pytest.mark.parametrize("own_address", [False, True])
def test_a_kafka_archive_is_unpacked_only_with_the_digest_it_should_have(monkeypatch, tmp_path, own_address: bool):
    (module, handed) = _download_kafka(monkeypatch, tmp_path)
    address = (tmp_path / "kafka.tgz").as_uri()
    monkeypatch.setenv("MORPHEUS_KAFKA_TAR_DIR", "inside/")

    def expect(digest: str):
        if (own_address):
            monkeypatch.setenv("MORPHEUS_KAFKA_URL", address)
            monkeypatch.setenv("MORPHEUS_KAFKA_SHA512", digest)
        else:
            monkeypatch.setattr(module, "DEFAULT_KAFKA_URL", address)
            monkeypatch.setattr(module, "DEFAULT_KAFKA_SHA512", digest)

    expect(hashlib.sha512(b"another archive").hexdigest())

    with pytest.raises(SystemExit, match="nothing was unpacked"):
        module.main()

    assert handed == []

    expect(hashlib.sha512(b"the archive").hexdigest())
    module.main()

    assert handed == [(b"the archive", "inside/", str(tmp_path / "pytest_kafka"))]


def test_a_kafka_archive_from_another_address_needs_a_digest_of_its_own(monkeypatch, tmp_path):
    (module, handed) = _download_kafka(monkeypatch, tmp_path)
    digest = hashlib.sha512(b"the archive").hexdigest()

    monkeypatch.setenv("MORPHEUS_KAFKA_URL", (tmp_path / "kafka.tgz").as_uri())

    with pytest.raises(SystemExit, match="set MORPHEUS_KAFKA_SHA512 to its SHA-512"):
        module.main()

    # And a digest left in the environment does not replace the one written beside the default address.
    monkeypatch.setattr(module, "DEFAULT_KAFKA_URL", os.environ["MORPHEUS_KAFKA_URL"])
    monkeypatch.setenv("MORPHEUS_KAFKA_SHA512", digest)

    with pytest.raises(SystemExit, match="nothing was unpacked"):
        module.main()

    assert handed == []
