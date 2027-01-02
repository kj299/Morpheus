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
Whether the C++ build downloads the code that was written down and no other, survives a network that fails, and says so
when it does not.

On 2026-12-27 the C++ job failed on `main` with `include could not find requested file: rapids-cmake`. One download of
one small file had failed, the build had not looked, and the empty file it left would have failed every later configure
of the same tree. And until 2027-01-02 the build took rapids-cmake from the head of a branch and four packages from
their release tags, each of which can be moved to other code, and ran what it got. `cmake/environment/fetch.cmake` is
what downloads now. It is run here with CMake itself, against a server on this machine that fails as it is told to and
a repository whose tag is moved, so nothing leaves the machine and no compiler is needed.
"""

import hashlib
import http.server
import os
import re
import shutil
import subprocess
import threading

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FETCH = os.path.join(REPO_ROOT, "cmake", "environment", "fetch.cmake")
CMAKE = shutil.which("cmake")
CONTENT = b"set(FETCHED yes)\n"
DIGEST = hashlib.sha256(CONTENT).hexdigest()

needs_cmake = pytest.mark.skipif(CMAKE is None, reason="needs cmake, which the runners of ci/ have")
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(name="server")
def server_fixture():
    """A server that answers each request with the next of `answers`, `(status, body)`, and then with the last."""

    class Handler(http.server.BaseHTTPRequestHandler):

        def do_GET(self):  # pylint: disable=invalid-name
            answers = self.server.answers
            (status, body) = answers.pop(0) if len(answers) > 1 else answers[0]
            self.server.asked += 1
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # pylint: disable=redefined-builtin
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.answers = [(200, CONTENT)]
    server.asked = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    yield server

    server.shutdown()
    server.server_close()
    thread.join()


def _fetch(server, path, arguments: str = f"SHA256 {DIGEST}") -> subprocess.CompletedProcess:
    script = path.parent / "fetch_test.cmake"
    script.write_text(
        f'include("{FETCH}")\n'
        f'morpheus_fetch("http://127.0.0.1:{server.server_address[1]}/file.cmake" "{path}" {arguments})\n',
        encoding="utf-8")
    environment = {key: value for (key, value) in os.environ.items() if not key.lower().endswith("_proxy")}

    return subprocess.run([CMAKE, "-DMORPHEUS_FETCH_DELAY=0", "-DMORPHEUS_FETCH_ATTEMPTS=3", "-P", str(script)],
                          capture_output=True,
                          text=True,
                          check=False,
                          env={
                              **environment, "NO_PROXY": "*"
                          })


@needs_cmake
@pytest.mark.parametrize("failure", [(503, b""), (404, b"not here"), (200, b"")], ids=["busy", "missing", "empty"])
def test_a_download_that_fails_is_tried_again(server, tmp_path, failure):
    server.answers = [failure, failure, (200, CONTENT)]
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "file.cmake").read_bytes() == CONTENT and server.asked == 3
    assert done.stdout.count("failed:") == 2


@needs_cmake
def test_a_download_that_never_works_stops_the_build_there_and_leaves_no_file(server, tmp_path):
    server.answers = [(503, b"")]
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode != 0 and server.asked == 3
    assert "Could not download" in done.stderr and "file.cmake" in done.stderr
    assert "run the configure step again" in " ".join(done.stderr.split())
    # The file left behind is what made one bad moment last.
    assert not [name for name in os.listdir(tmp_path) if name.startswith("file.cmake")]


@needs_cmake
def test_an_empty_file_from_an_earlier_run_is_replaced(server, tmp_path):
    (tmp_path / "file.cmake").write_bytes(b"")
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0 and (tmp_path / "file.cmake").read_bytes() == CONTENT


@needs_cmake
def test_a_file_that_is_there_is_not_asked_for_again(server, tmp_path):
    (tmp_path / "file.cmake").write_bytes(CONTENT)
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0 and server.asked == 0
    assert (tmp_path / "file.cmake").read_bytes() == CONTENT


@needs_cmake
def test_a_file_with_the_wrong_hash_is_neither_kept_nor_accepted(server, tmp_path):
    (tmp_path / "file.cmake").write_bytes(b"half a fi")
    server.answers = [(200, b"a sign-in page"), (200, CONTENT)]
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0 and server.asked == 2 and (tmp_path / "file.cmake").read_bytes() == CONTENT

    server.answers = [(200, b"a sign-in page")]
    done = _fetch(server, tmp_path / "other.cmake")
    said = " ".join(done.stderr.split())

    assert done.returncode != 0 and not (tmp_path / "other.cmake").exists()
    # A file that was replaced at its source is not the network, and trying again is not the answer to it.
    assert hashlib.sha256(b"a sign-in page").hexdigest() in said and DIGEST in said
    assert "another one now" in said and "run the configure step again" not in said


@needs_cmake
@pytest.mark.parametrize("arguments", ["", "SHA256", f"SHA256 {DIGEST[:-1]}", f"MD5 {DIGEST[:32]}", "SHA256 \"\""])
def test_nothing_is_downloaded_that_no_digest_was_written_down_for(server, tmp_path, arguments):
    done = _fetch(server, tmp_path / "file.cmake", arguments)

    assert done.returncode != 0 and "by its SHA-256" in " ".join(done.stderr.split())
    assert server.asked == 0 and not (tmp_path / "file.cmake").exists()


@pytest.fixture(name="origin")
def origin_fixture(tmp_path):
    """
    A package's repository: `release` is the commit its tag v1.0 named, and `moved` the one the tag names now, with
    other code. Each writes what it is to a file when CMake configures it.
    """

    class Origin:
        path = tmp_path / "origin"
        cache = tmp_path / "cache"

        def git(self, *words: str) -> str:
            return subprocess.run(
                ["git", "-c", "user.name=a", "-c", "user.email=a@example.com", "-C", str(self.path), *words],
                capture_output=True,
                text=True,
                check=True).stdout.strip()

        def commit(self, code: str) -> str:
            (self.path / "CMakeLists.txt").write_text(f'file(WRITE "${{CMAKE_BINARY_DIR}}/ran" "{code}")\n',
                                                      encoding="utf-8")
            self.git("add", "-A")
            self.git("commit", "--quiet", "-m", code)
            self.git("tag", "--force", "v1.0")

            return self.git("rev-parse", "HEAD")

        def pin(self,
                *arguments: str,
                before: str = "",
                after: str = "",
                options: tuple = ()) -> subprocess.CompletedProcess:
            """`morpheus_pin_source(thing 1.0 <origin> <arguments>)`, and then which directory the build was given."""
            script = tmp_path / "pin_test.cmake"
            script.write_text(
                f'set(MORPHEUS_CACHE_DIR "{self.cache}")\n'
                f'include("{FETCH}")\n'
                f'{before}\n'
                f'morpheus_pin_source(thing 1.0 "{self.path}" {" ".join(arguments)})\n'
                f'{after}\n'
                'message(STATUS "CPM=${CPM_thing_SOURCE}")\n'
                'message(STATUS "FETCHCONTENT=${FETCHCONTENT_SOURCE_DIR_THING}")\n',
                encoding="utf-8")

            return subprocess.run(
                [CMAKE, "-DMORPHEUS_FETCH_DELAY=0", "-DMORPHEUS_FETCH_ATTEMPTS=3", *options, "-P", str(script)],
                capture_output=True,
                text=True,
                check=False)

        def given(self, done: subprocess.CompletedProcess) -> str:
            """The one directory both package managers were given."""
            assert done.returncode == 0, done.stderr
            (found, ) = {
                line.split("=", 1)[1]
                for line in done.stdout.splitlines() if "CPM=" in line or "CONTENT=" in line
            }

            return found

    origin = Origin()
    origin.path.mkdir()
    origin.git("init", "--quiet")
    # As GitHub does: any commit that is there can be asked for by its name.
    origin.git("config", "uploadpack.allowAnySHA1InWant", "true")
    origin.release = origin.commit("the release")
    origin.moved = origin.commit("other code")

    return origin


def _code(directory: str) -> str:
    with open(os.path.join(directory, "CMakeLists.txt"), encoding="utf-8") as handle:
        return handle.read()


@needs_cmake
@needs_git
def test_a_pinned_source_is_the_commit_that_was_written_down_whatever_its_tag_names_now(origin):
    given = origin.given(origin.pin(origin.release))

    assert origin.git("rev-parse", "v1.0") == origin.moved != origin.release
    assert "the release" in _code(given) and given.startswith(str(origin.cache))


@needs_cmake
@needs_git
def test_a_source_that_was_fetched_is_not_asked_for_again(origin):
    first = origin.given(origin.pin(origin.release))
    shutil.move(origin.path, f"{origin.path}-gone")

    assert origin.given(origin.pin(origin.release)) == first and "the release" in _code(first)


@needs_cmake
@needs_git
def test_a_commit_that_is_not_there_stops_the_build_and_leaves_nothing_behind(origin):
    done = origin.pin("0123456789" * 4)

    assert done.returncode != 0 and "Could not get thing at commit" in done.stderr
    assert done.stdout.count("failed:") == 3
    assert [name for name in os.listdir(origin.cache / "cpm" / "pinned") if name != ".lock"] == []


@needs_cmake
@needs_git
def test_a_fetch_that_fails_is_tried_again(origin, tmp_path):
    # A git whose first two fetches fail as a dropped connection does.
    stub = tmp_path / "git-stub"
    stub.write_text(
        "#!/bin/bash\n"
        f'if [[ " $* " == *" fetch "* ]]; then echo . >> "{tmp_path}/asked"; '
        f'[[ $(wc -l < "{tmp_path}/asked") -gt 2 ]] || {{ echo "early EOF" >&2; exit 128; }}; fi\n'
        f'exec "{shutil.which("git")}" "$@"\n',
        encoding="utf-8")
    stub.chmod(0o755)
    done = origin.pin(origin.release, options=(f"-DGIT_EXECUTABLE={stub}", ))

    assert "the release" in _code(origin.given(done))
    assert done.stdout.count("failed: early EOF") == 2


@needs_cmake
@needs_git
@pytest.mark.parametrize("name", ["v1.0", "main", "0123456", "", "0123456789" * 4 + "0"])
def test_what_is_not_a_whole_commit_is_refused(origin, name):
    done = origin.pin(f'"{name}"')

    assert done.returncode != 0 and "by all forty digits of its name" in " ".join(done.stderr.split())


@needs_cmake
@needs_git
def test_the_patches_are_applied_and_another_patch_is_another_directory(origin, tmp_path):
    patch = tmp_path / "fix.patch"
    found = []

    for word in ("first", "second"):
        # Only ever against the release, which a source that was patched already is not.
        patch.write_text(
            "--- a/CMakeLists.txt\n+++ b/CMakeLists.txt\n@@ -1 +1,2 @@\n"
            ' file(WRITE "${CMAKE_BINARY_DIR}/ran" "the release")\n'
            f"+# {word}\n",
            encoding="utf-8")
        found.append(origin.given(origin.pin(origin.release, "PATCHES", f'"{patch}"')))
        assert _code(found[-1]).endswith(f"# {word}\n") and _code(found[-1]).count("#") == 1

    assert found[0] != found[1] and origin.given(origin.pin(origin.release)) not in found

    patch.write_text("--- a/CMakeLists.txt\n+++ b/CMakeLists.txt\n@@ -1 +1 @@\n-not there\n+x\n", encoding="utf-8")
    done = origin.pin(origin.release, "PATCHES", f'"{patch}"')

    assert done.returncode != 0 and "patch" in done.stderr
    assert not [name for name in os.listdir(origin.cache / "cpm" / "pinned") if name.endswith(".partial")]


@needs_cmake
@needs_git
@pytest.mark.parametrize("variable", ["CPM_thing_SOURCE", "FETCHCONTENT_SOURCE_DIR_THING"])
def test_a_directory_the_caller_names_is_used_by_both_package_managers(origin, tmp_path, variable):
    done = origin.pin(origin.release, after="morpheus_check_pin(thing 2.0)", options=(f"-D{variable}={tmp_path}", ))

    assert origin.given(done) == str(tmp_path) and not origin.cache.exists()


@needs_cmake
@needs_git
def test_a_build_started_by_a_git_hook_does_not_fetch_into_the_repository_of_the_hook(origin, tmp_path, monkeypatch):
    hooked = tmp_path / "hooked"
    subprocess.run(["git", "init", "--quiet", str(hooked)], check=True)
    monkeypatch.setenv("GIT_DIR", str(hooked / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(hooked))
    done = origin.pin(origin.release)

    assert "the release" in _code(origin.given(done)) and os.listdir(hooked) == [".git"]


@needs_cmake
@needs_git
def test_a_version_that_moved_without_its_commit_stops_the_build(origin):
    assert origin.pin(origin.release, after="morpheus_check_pin(thing 1.0)").returncode == 0

    done = origin.pin(origin.release, after="morpheus_check_pin(thing 2.0)")

    assert done.returncode != 0 and "asks for thing '2.0'" in " ".join(done.stderr.split())


@needs_cmake
@needs_git
@pytest.mark.parametrize("closed", [True, False])
def test_a_package_that_is_neither_pinned_nor_installed_is_not_downloaded(origin, tmp_path, closed):
    # What a package manager does with a tag, in a project of its own. With nothing switched off it is the attack: the
    # code the tag was moved to runs while the project is configured.
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.25)\n"
        "project(x NONE)\n"
        f'include("{FETCH}")\n' + ("morpheus_download_only_what_is_pinned()\n" if closed else "") +
        "include(FetchContent)\n"
        f'FetchContent_Declare(thing GIT_REPOSITORY "{origin.path}" GIT_TAG v1.0)\n'
        "FetchContent_MakeAvailable(thing)\n",
        encoding="utf-8")
    subprocess.run([CMAKE, "-S", str(tmp_path / "project"), "-B", str(tmp_path / "build")],
                   capture_output=True,
                   text=True,
                   check=False)

    assert (tmp_path / "build" / "CMakeCache.txt").exists()
    assert (tmp_path / "build" / "ran").exists() is not closed


def _statements(name: str) -> list[str]:
    """The commands of a CMake file of the build, in order, with their comments out and each on one line."""
    with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as handle:
        text = re.sub(r"(?m)(^|\s)#.*$", "", handle.read())

    return [" ".join(found.split()) for found in re.findall(r"(?ms)^\s*(\w+\s*\(.*?\))\s*$", text)]


def test_every_source_the_build_downloads_is_pinned_before_what_asks_for_it():
    (top, packages, core) = (_statements(name) for name in ("CMakeLists.txt", "cmake/dependencies.cmake",
                                                            "cmake/dependencies_core.cmake"))

    def place(statements: list, start: str) -> int:
        (found, ) = [place for (place, held) in enumerate(statements) if held.startswith(start)]

        return found

    found = [
        place(top, start) for start in ("include(environment/fetch)", "morpheus_pin_source(rapids-cmake ",
                                        "morpheus_check_pin(rapids-cmake ", "morpheus_place_rapids_cmake(",
                                        "if(NOT MORPHEUS_DOWNLOAD_UNPINNED)", "morpheus_download_only_what_is_pinned(",
                                        "morpheus_utils_initialize_package_manager(", "include(dependencies)")
    ]

    assert found == sorted(found)
    assert place(packages, "morpheus_fetch_cpm(") < place(packages, "morpheus_utils_initialize_cpm(")
    assert re.fullmatch(r'morpheus_fetch_cpm\("\$\{MORPHEUS_CACHE_DIR\}/cpm" [0-9.]+ [0-9a-f]{64}\)',
                        packages[place(packages, "morpheus_fetch_cpm(")])

    for name in ("CCCL", "matx", "pybind11", "rxcpp"):
        found = [
            place(core, start) for start in (f"morpheus_pin_source({name} ",
                                             f"morpheus_utils_configure_{name.lower()}(", f"morpheus_check_pin({name} ")
        ]

        assert found == list(range(found[0], found[0] + 3)), name

    for statement in top + packages + core:
        if statement.startswith("morpheus_pin_source("):
            assert re.match(r"morpheus_pin_source\([\w-]+ [0-9.]+ https://github\.com/[\w.-]+/[\w.-]+\.git [0-9a-f]{40}[ )]",
                            statement), statement


def test_nothing_in_the_build_switches_the_downloads_back_on():
    # The switch is for a person, who gives it on the command line.
    (option, ) = [
        held for held in _statements("CMakeLists.txt") if "MORPHEUS_DOWNLOAD_UNPINNED" in held and "option" in held
    ]

    assert option.endswith(" OFF)")

    for (folder, _, names) in os.walk(REPO_ROOT):
        if (any(part in (".git", ".cache", "build", "external", "node_modules") for part in folder.split(os.sep))):
            continue

        for name in names:
            if (name.endswith((".sh", ".yaml", ".yml", ".cmake", ".txt", ".json")) or name.startswith("Dockerfile")):
                with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as handle:
                    assert not re.search(r"MORPHEUS_DOWNLOAD_UNPINNED(:\w+)?\s*[= ]\s*(ON|TRUE|YES|1)\b", handle.read()), name
