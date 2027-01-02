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
Ask OSV, the open database of published flaws, about every Python package the fork's locks name.

GitHub's alerts do not do this here. They cover what its dependency graph holds, and the graph reads no explicit conda
list and no `.lock.pip.txt`: of this repository's packages it holds torch and the actions. So "no open alerts" says
nothing about the locks.

    python ci/scripts/cpu_env/check_advisories.py

It reads the three locks, the pip list beside the documentation's, and the pip requirements of `morpheus-core`, and
asks https://api.osv.dev about each name and version. What a pin is held at with a published flaw is written down in
`held_advisories.json`, with what holds it and what of it is reached here. The run ends with 0 when OSV returns exactly
what is written there; with 1 when it returns an advisory that is not, or no longer returns one that is, so the list
cannot go stale unnoticed; and with 2 when it could not ask. `.github/workflows/advisories.yaml` runs it every week.

OSV knows a Python package by its name on PyPI. It is not asked about the C libraries in the locks, which conda names as
it likes, nor about Python itself. The libraries found to have a flaw are in the second half of `held_advisories.json`,
each with the page to read by hand; a test fails when a lock moves one, so that its page is read again.
"""

import json
import os
import re
import sys
import typing
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HELD = os.path.join(HERE, "held_advisories.json")
REQUIREMENTS = os.path.join(HERE,
                            "..",
                            "..",
                            "..",
                            "python",
                            "morpheus",
                            "morpheus",
                            "requirements_morpheus_core_arch-x86_64.txt")

OSV = "https://api.osv.dev/v1/"
BATCH = 1000
"""The most questions OSV takes in one request."""

PYPI_NAMES = {
    "cupy-core": "cupy",
    "dask-core": "dask",
    "docker-py": "docker",
    "fastapi-core": "fastapi",
    "matplotlib-base": "matplotlib",
    "mlflow-ui": "mlflow",
    "msgpack-python": "msgpack",
    "nbconvert-core": "nbconvert",
    "py-xgboost": "xgboost",
    "python-confluent-kafka": "confluent-kafka",
    "python-fastjsonschema": "fastjsonschema",
    "python-flatbuffers": "flatbuffers",
    "python-graphviz": "graphviz",
    "python-tzdata": "tzdata",
}
"""The packages conda-forge names otherwise than PyPI, by their conda name."""


def normal(name: str) -> str:
    """A package's name as PyPI compares it."""
    return re.sub("[-_.]+", "-", name).lower()


def pins() -> set[tuple[str, str]]:
    """Every name and version the locks, the pip list and the pip requirements hold, by the name PyPI has for it."""
    found = set()

    for entry in sorted(os.listdir(HERE)):
        if (not entry.endswith((".lock", ".lock.pip.txt"))):
            continue

        with open(os.path.join(HERE, entry), encoding="utf-8") as handle:
            text = handle.read()

        found |= set(re.findall(r"^https://\S+/([^/\s]+)-([^-/\s]+)-[^-/\s]+\.(?:conda|tar\.bz2)#", text, re.MULTILINE))
        found |= set(re.findall(r"^([\w.-]+)==([\w.]+)", text, re.MULTILINE))

    with open(REQUIREMENTS, encoding="utf-8") as handle:
        found |= set(re.findall(r"^([\w.-]+)==([\w.]+)", handle.read(), re.MULTILINE))

    return {(PYPI_NAMES.get(name, normal(name)), version) for (name, version) in found}


def fetch(path: str, question: typing.Optional[dict] = None) -> dict:
    """OSV's answer to one request, a POST where there is a question."""
    request = urllib.request.Request(OSV + path,
                                     data=None if question is None else json.dumps(question).encode(),
                                     headers={"Content-Type": "application/json"})

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def advisories(asked: typing.Iterable[tuple[str, str]]) -> dict[str, dict[str, set[str]]]:
    """For each package with a published flaw: OSV's identifier of each, and every name it goes by."""
    asked = sorted(asked)
    found: dict[str, dict[str, set[str]]] = {}

    for start in range(0, len(asked), BATCH):
        part = asked[start:start + BATCH]
        questions = [{"package": {"name": name, "ecosystem": "PyPI"}, "version": version} for (name, version) in part]
        answers = fetch("querybatch", {"queries": questions})["results"]

        if (len(answers) != len(part) or any("next_page_token" in answer for answer in answers)):
            raise ValueError("OSV's answer does not hold every result")

        for ((name, _), answer) in zip(part, answers):
            for flaw in answer.get("vulns", []):
                record = fetch("vulns/" + urllib.parse.quote(flaw["id"], safe=""))
                names = {flaw["id"], *record.get("aliases", [])}

                # They are printed in a workflow's log, where a line can be a command.
                if (any(re.fullmatch(r"[\w.:-]+", one) is None for one in names)):
                    raise ValueError("OSV's answer holds a name that is not an advisory's")

                if ("withdrawn" not in record):
                    found.setdefault(name, {})[flaw["id"]] = names

    return found


def differences(found: dict[str, dict[str, set[str]]], held: typing.Iterable[dict]) -> list[str]:
    """What OSV returns and the list does not hold, and what the list holds and OSV does not return."""
    listed = {(entry["package"], name) for entry in held for name in entry["advisories"]}
    returned = {(package, name) for (package, flaws) in found.items() for names in flaws.values() for name in names}
    lines = []

    for (package, flaws) in sorted(found.items()):
        # One flaw can have a record of its own in each of OSV's sources, which name each other.
        for names in sorted(flaws.values(), key=sorted):
            if (not any((package, name) in listed for name in names)):
                lines.append(f"{package}: {', '.join(sorted(names))} is published and not in held_advisories.json")

    for (package, name) in sorted(listed - returned):
        lines.append(f"{package}: {name} is in held_advisories.json and OSV does not return it for what is locked")

    return lines


def main() -> int:
    """Ask, print what differs and the pages to read by hand, and say with the exit status whether anything does."""
    with open(HELD, encoding="utf-8") as handle:
        held = json.load(handle)

    asked = pins()

    try:
        lines = differences(advisories(asked), held["asked"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"OSV could not be asked: {type(error).__name__}", file=sys.stderr)
        return 2

    print(f"Asked OSV about {len(asked)} packages; {len(held['asked'])} are held with an advisory.")
    print("\n".join(lines) or "It returns what held_advisories.json holds, and nothing else.")
    print("Not asked about, to be read by hand:")

    for entry in held["read_by_hand"]:
        print(f"  {entry['package']} {entry['version']}, last read {entry['read']}: {entry['page']}")

    return 1 if lines else 0


if (__name__ == "__main__"):
    sys.exit(main())
