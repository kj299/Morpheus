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
Whether the C++ build's own downloads survive a network that fails, and say so when they do not.

On 2026-12-27 the C++ job failed on `main` with `include could not find requested file: rapids-cmake`. One download of
one small file had failed, the build had not looked, and the empty file it left would have failed every later configure
of the same tree. `cmake/environment/fetch.cmake` is what downloads the two such files now. It is run here with CMake
itself against a server on this machine that fails as it is told to, so nothing leaves the machine and no compiler is
needed.
"""

import hashlib
import http.server
import os
import shutil
import subprocess
import threading

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FETCH = os.path.join(REPO_ROOT, "cmake", "environment", "fetch.cmake")
CMAKE = shutil.which("cmake")
CONTENT = b"set(FETCHED yes)\n"

needs_cmake = pytest.mark.skipif(CMAKE is None, reason="needs cmake, which the runners of ci/ have")


@pytest.fixture(name="server")
def server_fixture():
    """A server that answers each request with the next of `answers`, `(status, body)`, and the last one from then on."""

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


def _fetch(server, path, *arguments: str) -> subprocess.CompletedProcess:
    script = path.parent / "fetch_test.cmake"
    script.write_text(
        f'include("{FETCH}")\n'
        f'morpheus_fetch("http://127.0.0.1:{server.server_address[1]}/file.cmake" "{path}" {" ".join(arguments)})\n',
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
    # The file left behind is what made one bad moment last.
    assert not [name for name in os.listdir(tmp_path) if name.startswith("file.cmake")]


@needs_cmake
def test_an_empty_file_from_an_earlier_run_is_replaced(server, tmp_path):
    (tmp_path / "file.cmake").write_bytes(b"")
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0 and (tmp_path / "file.cmake").read_bytes() == CONTENT


@needs_cmake
def test_a_file_that_is_there_is_not_asked_for_again(server, tmp_path):
    (tmp_path / "file.cmake").write_bytes(b"set(MINE yes)\n")
    done = _fetch(server, tmp_path / "file.cmake")

    assert done.returncode == 0 and server.asked == 0
    assert (tmp_path / "file.cmake").read_bytes() == b"set(MINE yes)\n"


@needs_cmake
def test_a_file_with_the_wrong_hash_is_neither_kept_nor_accepted(server, tmp_path):
    expected = hashlib.md5(CONTENT).hexdigest()
    (tmp_path / "file.cmake").write_bytes(b"half a fi")
    server.answers = [(200, b"a sign-in page"), (200, CONTENT)]
    done = _fetch(server, tmp_path / "file.cmake", "MD5", expected)

    assert done.returncode == 0 and server.asked == 2 and (tmp_path / "file.cmake").read_bytes() == CONTENT

    server.answers = [(200, b"a sign-in page")]
    done = _fetch(server, tmp_path / "other.cmake", "MD5", expected)

    assert done.returncode != 0 and not (tmp_path / "other.cmake").exists()


def test_the_build_fetches_each_file_before_what_would_download_it_once():

    def places(name: str, *lines: str) -> list:
        with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as handle:
            text = handle.read().splitlines()

        return [next(place for (place, held) in enumerate(text) if held.startswith(line)) for line in lines]

    for found in (places("CMakeLists.txt",
                         "include(environment/fetch)",
                         "morpheus_fetch_rapids_cmake(",
                         "morpheus_utils_initialize_package_manager("),
                  places("cmake/dependencies.cmake", "morpheus_fetch_cpm(", "morpheus_utils_initialize_cpm(")):
        assert found == sorted(found)
