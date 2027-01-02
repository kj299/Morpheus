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
The CPU test environment's lock, generated from `dependencies.yaml` (guide 13, plan item 11).

The lock named its own packages and channels in a comment, and `dependencies.yaml` named others, so the repository
defined the environment twice and the two disagreed. `dependencies.yaml` is now the one definition: its `cpu-test`
file key lists what the environment asks for, and one regeneration produces everything derived from it:

1. `rapids-dependency-file-generator` writes `conda/environments/cpu-test_arch-x86_64.yaml`, the request: the
   repository's channels and the `cpu_test` packages;
2. `micromamba` solves that file into a throwaway environment and exports it as the explicit list
   `ci/scripts/cpu_env/linux-64-cpu.lock`: every package's URL and the SHA-256 of its file, which is what
   `.github/workflows/fork-cpu.yaml` installs, with no solve on the runner.

The lock's header carries the SHA-256 of the request it was solved from, and
`tests/morpheus/determinism/test_cpu_lock.py` holds the three files to each other, so a change to the request
without a new lock fails a test.

The documentation job's environment is defined and locked the same way, as the `cpu-docs` file key and
`linux-64-docs.lock`. Its request also asks pip for packages no conda channel carries, which an explicit list cannot
hold, so those are written beside the lock, pinned to the versions installed and to the SHA-256 of each one's wheel, as
`linux-64-docs.lock.pip.txt`.

micromamba exports an explicit list with the MD5 of each file or with none. Two files can be made with one MD5, so the
digest written is the SHA-256 the channel published for the file, which the solve leaves in the environment's records
and micromamba checks on the runner.

The C++ job's environment is the third: the `cpu-build` file key and `linux-64-build.lock`, the compilers, the CUDA
toolkit and the libraries the kept C++ core and its tests are built against (guide 13, plan item 10).

Run it from the repository's root, with `rapids-dependency-file-generator` and `micromamba` on the path, naming the
environments to lock or none for every one:

    python ci/scripts/cpu_env/make_lock.py cpu-docs

A new lock takes no package built in the last seven days, unless one of the committed locks holds it already: most
packages a stolen account publishes are found and withdrawn within days. Where the newest build is younger, the solve is
asked again without that version. A fix that cannot wait is let in by name, which puts the decision in the command:

    python ci/scripts/cpu_env/make_lock.py cpu-docs --allow-new openssl

The age is counted from the time the package was built, by the clock of the machine that built it: the channel's index
gives that time and no time of upload, so a builder who sets the clock back is not seen. Pip's index gives the time of
upload, and pip is told to hold to the same seven days, whatever the committed list holds.

A new lock is a new environment: run what CI runs in it before committing it.
"""

import argparse
import functools
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import typing

ENVIRONMENTS = {
    "cpu-test": os.path.join("ci", "scripts", "cpu_env", "linux-64-cpu.lock"),
    "cpu-docs": os.path.join("ci", "scripts", "cpu_env", "linux-64-docs.lock"),
    "cpu-build": os.path.join("ci", "scripts", "cpu_env", "linux-64-build.lock"),
}
"""Each environment `dependencies.yaml` defines for the fork's CI, by its file key, and the lock it is solved into."""

REQUEST = os.path.join("conda", "environments", "cpu-test_arch-x86_64.yaml")
LOCK = ENVIRONMENTS["cpu-test"]
HASH_PREFIX = "# request-sha256: "
PIP_SUFFIX = ".pip.txt"
"""Beside a lock whose request asks pip for packages: everything pip installed, each pinned to the version installed and
to its wheel's SHA-256. An explicit conda list cannot hold a pip package, so CI installs these after it, with
`--no-deps --require-hashes --only-binary :all:`: nothing unlisted, nothing with another digest, and no source archive,
whose build would run code of its own."""

MATRIX = {"cpu-build": "cuda-128_arch-x86_64"}
"""A file key's matrix as the generator spells it in the request's name, where it is more than the architecture."""

MINIMUM_AGE_DAYS = 7
"""How old a package's build is before a new lock takes it. A build in a committed lock, or one `--allow-new` names, is
taken at any age."""

SOLVES = 8
"""How often a solve is asked again without the versions that are too new before the run gives up."""


def request_path(key: str) -> str:
    """Where `rapids-dependency-file-generator` writes the request for a file key."""
    return os.path.join("conda", "environments", f"{key}_{MATRIX.get(key, 'arch-x86_64')}.yaml")


HEADER = """\
# The fork's `{key}` environment, as an explicit package list: every package pinned to the build that was solved,
# with the SHA-256 of its file. GENERATED by ci/scripts/cpu_env/make_lock.py; do not edit it by hand.
#
# The environment's one definition is the `{key}` file key of dependencies.yaml. From it,
# rapids-dependency-file-generator writes the request, {request}, and make_lock.py
# solves that request with micromamba into this list. .github/workflows/fork-cpu.yaml creates the runner's environment
# from this file, so CI installs the environment the tests were run in rather than whatever the channels solve to on
# the day. To change the environment, edit dependencies.yaml and run:
#   python ci/scripts/cpu_env/make_lock.py {key}
# then run what CI runs in the new environment before committing. tests/morpheus/determinism/test_cpu_lock.py fails
# while this file's request hash is not the request's.
{hash_prefix}{digest}
"""


def request_digest(root: str, key: str = "cpu-test") -> str:
    """The SHA-256 of a file key's generated request file, which its lock's header records."""
    with open(os.path.join(root, request_path(key)), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def pip_requests(request_text: str) -> list[str]:
    """The names of the packages a request asks pip for, lower-cased; a request file's `- pip:` list."""
    names = []
    in_pip = False

    for line in request_text.splitlines():
        if (line.strip() == "- pip:"):
            in_pip = True
        elif (in_pip and line.startswith("  - ")):
            names.append(re.split(r"[<>=!~\[ ]", line[4:].strip(), maxsplit=1)[0].lower())
        else:
            in_pip = False

    return names


def _normal(name: str) -> str:
    return name.lower().replace("_", "-")


def pip_pins(inspected: str, names: list[str]) -> list[str]:
    """
    The `name==version` of everything pip installed, from `pip inspect` output.

    That is the packages the request asks pip for and what they brought with them: CI installs the list with
    `--no-deps`, so a dependency left out of it is a dependency missing on the runner.
    """
    installed = {
        entry["metadata"]["name"]: entry["metadata"]["version"]
        for entry in json.loads(inspected)["installed"] if entry.get("installer") == "pip"
    }
    missing = {_normal(name) for name in names} - {_normal(name) for name in installed}

    if (missing):
        raise ValueError(f"pip did not install {sorted(missing)}, which the request asks it for")

    return [f"{name}=={version}" for (name, version) in sorted(installed.items(), key=lambda item: item[0].lower())]


def render_pip(pins: list[str], report: str) -> str:
    """The pins with the SHA-256 of the one wheel pip takes for each, from `pip install --dry-run --report` output."""
    digests = {
        f'{_normal(entry["metadata"]["name"])}=={entry["metadata"]["version"]}':
            entry["download_info"]["archive_info"]["hashes"]["sha256"]
        for entry in json.loads(report)["install"]
    }

    return "".join(f"{pin} --hash=sha256:{digests[_normal(pin)]}\n" for pin in pins)


def package_digests(prefix: str) -> dict[str, str]:
    """Every package installed in an environment: the URL it came from and the SHA-256 the channel published for it."""
    digests = {}

    for path in glob.glob(os.path.join(prefix, "conda-meta", "*.json")):
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)

        digests[record["url"]] = record["sha256"]

    return digests


def locked_urls(root: str) -> set[str]:
    """The URL of every package the committed locks hold."""
    urls = set()

    for path in ENVIRONMENTS.values():
        with open(os.path.join(root, path), encoding="utf-8") as handle:
            urls.update(line.partition("#")[0].strip() for line in handle if line.startswith("https://"))

    return urls


def too_new(packages: list[dict], known: set[str], allowed: typing.Iterable[str], now: float) -> list[str]:
    """
    The versions a solve must do without, as `name!=version`: of each package built less than `MINIMUM_AGE_DAYS` ago.

    `packages` are the records of a solve. One whose URL is in `known` is in a committed lock already, and one whose
    name is in `allowed` was let in by the command. A record with no time of build is a `KeyError` and not an old one.
    """
    versions = []

    for package in packages:
        built = package["timestamp"]
        # A channel's index gives milliseconds or seconds, and a second's count reaches this in the year 5138.
        built = built / 1000 if built > 1e11 else built

        if (now - built < MINIMUM_AGE_DAYS * 86400 and package["url"] not in known and package["name"] not in allowed):
            versions.append(f"{package['name']}!={package['version']}")

    return sorted(versions)


def _solved(create: list[str], refused: list[str]) -> list[dict]:
    """The records of the packages `create`, a micromamba command, would install without the versions in `refused`."""
    return json.loads(_run(*create, "--dry-run", "--json", *refused))["actions"]["LINK"]


def without_the_newest(solve: typing.Callable[[list[str]], list[dict]],
                       known: set[str],
                       allowed: typing.Iterable[str],
                       now: float) -> list[str]:
    """Ask `solve` again until it takes nothing too new, and return the versions it had to be told to do without."""
    refused = []

    for _ in range(SOLVES):
        found = too_new(solve(refused), known, allowed, now)

        if (not found):
            return refused

        print(f"less than {MINIMUM_AGE_DAYS} days old, solving again without: {' '.join(found)}")
        refused += found

    raise ValueError(f"after {SOLVES} solves the newest packages are still less than {MINIMUM_AGE_DAYS} days old: "
                     f"{' '.join(found)}; wait, or name what cannot wait with --allow-new")


def render(explicit: str, digests: dict[str, str], digest: str, key: str = "cpu-test") -> str:
    """
    The lock file's text: the header, then micromamba's explicit export from its `@EXPLICIT` line on, each package's
    URL followed by the SHA-256 of its file. A package with no digest is a `KeyError` and not a line without one.
    """
    lines = explicit.splitlines()
    start = next(index for (index, line) in enumerate(lines) if line.strip() == "@EXPLICIT")
    platform = [line for line in lines[:start] if line.startswith("# platform:")]
    packages = [f"{url}#sha256:{digests[url]}" for url in (line.partition("#")[0] for line in lines[start + 1:]) if url]
    header = HEADER.format(key=key, request=request_path(key), hash_prefix=HASH_PREFIX, digest=digest)

    return header + "\n".join(platform + [lines[start]] + packages) + "\n"


def _run(*command: str, cwd: typing.Optional[str] = None) -> str:
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout


def main(argv: typing.Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("keys",
                        nargs="*",
                        choices=[[], *ENVIRONMENTS],
                        help="The environments to lock; every one "
                        "by default.")
    parser.add_argument("--root", default=os.getcwd(), help="The repository's root.")
    parser.add_argument("--micromamba", default=shutil.which("micromamba") or "micromamba")
    parser.add_argument("--generator",
                        default=shutil.which("rapids-dependency-file-generator") or "rapids-dependency-file-generator")
    parser.add_argument("--keep",
                        help="Create the solved environment at this prefix and keep it, to run CI's steps "
                        "in. With one environment only.")
    parser.add_argument("--allow-new",
                        action="append",
                        default=[],
                        metavar="NAME",
                        help=f"Take this package even where it was built less than {MINIMUM_AGE_DAYS} days ago. "
                        "May be given more than once.")
    arguments = parser.parse_args(argv)
    keys = arguments.keys or list(ENVIRONMENTS)

    if (arguments.keep and len(keys) != 1):
        parser.error("--keep takes one environment")

    root = os.path.abspath(arguments.root)
    _run(arguments.generator, cwd=root)
    known = locked_urls(root)
    now = time.time()
    # Read by every pip this starts, micromamba's own included.
    os.environ["PIP_UPLOADED_PRIOR_TO"] = f"P{MINIMUM_AGE_DAYS}D"

    for key in keys:
        request = os.path.join(root, request_path(key))

        with open(request, encoding="utf-8") as handle:
            pip_names = pip_requests(handle.read())

        with tempfile.TemporaryDirectory() as scratch:
            prefix = arguments.keep or os.path.join(scratch, "env")
            create = [arguments.micromamba, "create", "--yes", "--prefix", prefix, "--file", request]
            refused = without_the_newest(functools.partial(_solved, create), known, arguments.allow_new, now)
            subprocess.run([*create, *refused], check=True)
            explicit = _run(arguments.micromamba, "env", "export", "--prefix", prefix, "--explicit", "--no-md5")
            locked = render(explicit, package_digests(prefix), request_digest(root, key), key)
            pinned = ""

            if (pip_names):
                pip = [os.path.join(prefix, "bin", "python"), "-m", "pip"]
                pins = pip_pins(_run(*pip, "inspect"), pip_names)
                pinned = render_pip(
                    pins,
                    _run(*pip,
                         "install",
                         "--dry-run",
                         "--quiet",
                         "--ignore-installed",
                         "--no-deps",
                         "--only-binary",
                         ":all:",
                         "--report",
                         "-",
                         *pins))

        lock = os.path.join(root, ENVIRONMENTS[key])

        with open(lock, "w", encoding="utf-8") as handle:
            handle.write(locked)

        if (pinned):
            with open(lock + PIP_SUFFIX, "w", encoding="utf-8") as handle:
                handle.write(pinned)

        print(f"wrote {ENVIRONMENTS[key]} from {request_path(key)}")

    return 0


if (__name__ == "__main__"):
    sys.exit(main())
