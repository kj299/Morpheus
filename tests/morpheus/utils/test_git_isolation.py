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
A git that a test starts reads no setting of the machine the test runs on.

A test ran `git pull` with no identity. On the CI runner, which has none, the merge stopped before it touched the
tree and the test failed; on the machine it was written on, which has a global one, it had passed (fork pull request
197). `tests/conftest.py` now takes the machine's git settings out of every test session, and these hold it to that
by planting settings of their own where a machine keeps them: in the account's configuration files, in its ignore
and attributes files, and in the environment the session starts with. Each fails on any machine, with or without
settings of its own, if the session reads what was planted.
"""

import os
import subprocess

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ISOLATION = "_run_git_as_a_machine_with_no_configuration_would"


def _git(folder, *words: str, **environment: str) -> subprocess.CompletedProcess:
    """Git as any test starts it: with the session's environment, and what the test adds to it."""
    return subprocess.run(["git", "-C", str(folder), *words],
                          capture_output=True,
                          text=True,
                          check=False,
                          env={
                              **os.environ, **environment
                          })


@pytest.fixture(name="isolate")
def isolate_fixture(request):
    """What `tests/conftest.py` ran when the session started, to run again on an environment a test has planted."""
    (found, ) = {
        getattr(plugin, ISOLATION)
        for plugin in request.config.pluginmanager.get_plugins() if hasattr(plugin, ISOLATION)
    }

    return found


@pytest.fixture(name="home")
def home_fixture(tmp_path) -> dict:
    """
    A home directory holding what git reads for an account, as the environment to find it: an identity in both
    configuration files, an ignore file and an attributes file.
    """
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)

    for path in (home / ".gitconfig", home / ".config" / "git" / "config"):
        path.write_text("[user]\n\tname = Planted\n\temail = planted@example.com\n[init]\n\tdefaultBranch = planted\n",
                        encoding="utf-8")

    (home / ".config" / "git" / "ignore").write_text("*.secret\n", encoding="utf-8")
    (home / ".config" / "git" / "attributes").write_text("*.txt -text eol=crlf\n", encoding="utf-8")

    return {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}


@pytest.fixture(name="folder")
def folder_fixture(tmp_path, monkeypatch):
    """
    A folder in no repository, wherever pytest keeps its temporary files.

    Git looks for a repository in every folder above the one it runs in, and a temporary directory can lie inside a
    checkout. The ceiling stops the search below it, so what git lists here is what the session gives it.
    """
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    folder = tmp_path / "folder"
    folder.mkdir()

    return folder


@pytest.fixture(name="repository")
def repository_fixture(tmp_path):
    """A repository with one file staged and nothing committed."""
    repository = tmp_path / "repository"
    repository.mkdir()
    assert _git(repository, "init", "-q").returncode == 0
    (repository / "file.txt").write_text("content\n", encoding="utf-8")
    assert _git(repository, "add", "file.txt").returncode == 0

    return repository


def test_the_session_reads_no_global_and_no_system_configuration(folder):
    listed = _git(folder, "config", "--list", "--show-scope")

    assert listed.returncode == 0, listed.stderr
    # What is left is what the session itself passes: no line from a file of the account or the machine.
    assert {line.split("\t")[0] for line in listed.stdout.splitlines()} == {"command"}, listed.stdout


def test_an_identity_in_the_account_s_files_is_not_read(folder, home: dict):
    for key in ("user.name", "user.email", "init.defaultBranch"):
        found = _git(folder, "config", "--get", key, **home)

        assert (found.returncode, found.stdout) == (1, ""), (key, found.stdout)


def test_a_commit_with_no_identity_fails_here_as_on_the_runner(repository, home: dict):
    # The shape of the defect: a commit, or a merge that has to make one, with no identity given. With an identity in
    # the account's files, or one git could guess from the account and the host's name, it would succeed here and
    # fail on the runner.
    refused = _git(repository, "commit", "-q", "-m", "no identity", **home)

    assert refused.returncode != 0
    assert "user.useConfigOnly" in refused.stderr or "tell me who you are" in refused.stderr, refused.stderr
    assert _git(repository, "rev-parse", "--verify", "--quiet", "HEAD").returncode != 0, "the commit was made"
    # A machine whose host has no full name cannot guess an address, and refuses the commit with or without the
    # setting that forbids the guess; one that has a full name guesses. So the setting is read here as well.
    assert _git(repository, "config", "--get", "user.useConfigOnly", **home).stdout == "true\n"

    given = _git(repository, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "identity")

    assert given.returncode == 0, given.stderr


def test_the_account_s_ignore_file_is_not_read(repository, home: dict):
    # Not a configuration file, so switching those off leaves it read: a file the author's machine ignores is one
    # `git status` and `git add -A` see on the runner.
    (repository / "kept.secret").write_text("content\n", encoding="utf-8")
    status = _git(repository, "status", "--short", "--untracked-files=all", **home)

    assert status.returncode == 0, status.stderr
    assert status.stdout.splitlines() == ["A  file.txt", "?? kept.secret"]


def test_the_account_s_and_the_machine_s_attributes_files_are_not_read(repository, home: dict):
    attributes = _git(repository, "check-attr", "-a", "file.txt", **home)

    assert (attributes.returncode, attributes.stdout) == (0, ""), attributes.stdout
    # The machine's own, /etc/gitattributes, cannot be planted by a test. Git names the file it would read, and
    # names none here.
    assert _git(repository, "var", "GIT_ATTR_SYSTEM").stdout == ""


@pytest.mark.parametrize("name", ["GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"])
def test_the_session_carries_no_identity_in_its_environment(name: str, isolate, monkeypatch):
    assert name not in os.environ

    # And one the machine did set is taken out: the session's start, run again with it planted.
    monkeypatch.setenv(name, "planted@example.com")
    isolate()

    assert name not in os.environ


def test_a_setting_the_machine_hands_git_in_its_environment_is_not_read(repository, isolate, monkeypatch):
    # Both ways a machine passes git a setting with no file: what `git -c` leaves for the commands it starts (an
    # alias or a hook that runs the tests), and a numbered pair beyond the session's own.
    assert "GIT_CONFIG_PARAMETERS" not in os.environ

    count = int(os.environ["GIT_CONFIG_COUNT"])
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'user.name=Planted' 'user.email=planted@example.com'")
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(count + 1))
    monkeypatch.setenv(f"GIT_CONFIG_KEY_{count}", "init.defaultBranch")
    monkeypatch.setenv(f"GIT_CONFIG_VALUE_{count}", "planted")

    # The plant is one git reads: without this the rest would prove nothing.
    assert _git(repository, "config", "--get", "user.name").stdout == "Planted\n"
    assert _git(repository, "config", "--get", "init.defaultBranch").stdout == "planted\n"

    isolate()

    for key in ("user.name", "user.email", "init.defaultBranch"):
        found = _git(repository, "config", "--get", key)

        assert (found.returncode, found.stdout) == (1, ""), (key, found.stdout)

    assert _git(repository, "commit", "-q", "-m", "no identity").returncode != 0
    assert (os.environ["GIT_CONFIG_COUNT"], f"GIT_CONFIG_KEY_{count}" in os.environ) == (str(count), False)


def test_a_test_can_still_name_a_global_file_of_its_own(folder):
    # What the hook tests do: the file is named for one process, and that wins over the session's setting.
    settings = folder / "gitconfig"
    settings.write_text("[core]\n\thooksPath = /somewhere\n", encoding="utf-8")
    found = _git(folder, "config", "--get", "core.hooksPath", GIT_CONFIG_GLOBAL=str(settings))

    assert (found.returncode, found.stdout.strip()) == (0, "/somewhere")


def test_this_checkout_is_the_one_directory_marked_safe(folder):
    found = _git(folder, "config", "--get-all", "safe.directory")

    assert found.stdout.splitlines() == [REPO_ROOT]
    assert _git(REPO_ROOT, "rev-parse", "--show-toplevel").returncode == 0
