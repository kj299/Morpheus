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
A pytest plugin that runs one part of a test file, so the file's tests can be shared between jobs.

The fork's CI runs the CPU tiers as legs beside each other (`ci/scripts/cpu_tier_legs.py`), and one test file took
longer than a whole leg should. Loaded with `pytest -p tier_parts` (with this directory on `PYTHONPATH`),
`--tier-part=FILE:K/N:TEST,TEST` keeps, of the tests collected from FILE, those of part K of N and leaves the rest
to the runs that are given the other parts. Every other file runs whole, and so does FILE when no part of it is
named.

Which part a test is in is decided by the name of its function, and by nothing else:

- The tests named after `K/N` are each a part by themselves, in the order named: the first is part 1. That is how
  a test that takes most of its file's time gets a leg of its own.
- Every other test is in one of the parts after those, by a digest of its name. With one such part, which is what
  CI uses, it is simply every test that is not named. A test added to the file is therefore in a part with nobody
  editing a list, and a named test that is renamed runs with the others; its own part is then empty, which
  `tests/morpheus/determinism/test_cpu_tier_legs.py` fails on.
- The name is the function's, with the classes it stands in, as Python spells them. Not the file's path, so the
  part is the same from any directory, and not the parameters: every variant of a parametrized test is in the part
  of its function. A parameter's id may be built from a value that differs between two processes, and a test whose
  id differed between two legs would be in no part or in two.
- The digest is SHA-256, which is the same in every process. Python's own `hash` of a string is not.
- The place of a test in the file does not count, so a test added, removed or moved changes the part of no other
  test.

So the parts 1 to N of a file hold every test of it exactly once, whatever the file holds, provided every part is
named with the same N and the same tests; `cpu_tier_legs.py` writes them from one table. That is arithmetic; what
it does not say is that a part holds any test at all: the test file above collects each part of each file CI
splits and compares them with the file collected whole.

The tests of the other parts are taken out before the markers are read, and reported to pytest as deselected. The
summary line pytest prints counts them with the tests a marker deselected, so this plugin prints the two apart, at
the end of every run it is loaded in: over all the legs, the tests deselected by a marker add up to what one run of
every file deselects, and the tests left to another part to the split files' tests once for each other part.
"""

import hashlib
import os
import re

import pytest

OPTION = "--tier-part"
PART = re.compile(r"(?P<file>[^:]+):(?P<part>[0-9]+)/(?P<parts>[0-9]+)(?::(?P<alone>.+))?")
"""`FILE:K/N`, or `FILE:K/N:TEST,TEST`, as `ci/scripts/cpu_tier_legs.py` writes a part."""

COUNTS = "tier-parts:"
"""What starts the line that says how many tests were deselected, and why."""


def part_of(name: str, parts: int, alone: tuple = ()) -> int:
    """The part, counted from 1, of the test function `name` in a file run as `parts` parts.

    A test named in `alone` is the part of its place there. Any other is one of the parts after those, by its digest.
    """
    if (name in alone):
        return alone.index(name) + 1

    digest = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")

    return len(alone) + digest % (parts - len(alone)) + 1


def function_name(item: pytest.Item) -> str:
    """A test's function and the classes it stands in, below its file, without its parameters."""
    chain = item.listchain()
    file_at = max((index for (index, node) in enumerate(chain) if isinstance(node, pytest.File)), default=-1)
    # A parametrized test is named `function[id]`; `originalname` is the function's.
    names = [node.name for node in chain[file_at + 1:-1]] + [getattr(item, "originalname", None) or item.name]

    return "::".join(names)


class TierParts:
    """The parts named on the command line, and what was deselected on their account and on any other."""

    def __init__(self, config: pytest.Config):
        self.wanted = {}
        self.named = {}
        self.deselected = 0
        self.left = {}
        self.kept = {}

        for value in config.getoption("tier_part") or []:
            match = PART.fullmatch(value)

            if (match is None):
                raise pytest.UsageError(f"{OPTION}={value}: not FILE:K/N")

            (part, parts) = (int(match["part"]), int(match["parts"]))
            path = os.path.realpath(os.path.join(str(config.invocation_params.dir), match["file"]))

            alone = tuple(match["alone"].split(",")) if match["alone"] else ()

            if (not 1 <= part <= parts):
                raise pytest.UsageError(f"{OPTION}={value}: there is no part {part} of {parts}")

            if (len(set(alone)) != len(alone) or "" in alone):
                raise pytest.UsageError(f"{OPTION}={value}: the tests after K/N are not named once each")

            if (len(alone) >= parts):
                # With every part a named test's, a test that is not named would run in no part.
                raise pytest.UsageError(f"{OPTION}={value}: {len(alone)} named tests need more parts than {parts}, "
                                        "one of them for the tests that are not named")

            if (not os.path.isfile(path)):
                raise pytest.UsageError(f"{OPTION}={value}: there is no file {match['file']}")

            if (path in self.wanted):
                # One run, one part of a file. Two would need the same N and names, and a leg is never given two.
                raise pytest.UsageError(f"{OPTION}={value}: a part of {match['file']} is named already")

            self.wanted[path] = (part, parts, alone)
            self.named[path] = value

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, session: pytest.Session, config: pytest.Config, items: list):
        # First of all the hooks, before the markers deselect: a test is in one part whatever its markers say.
        kept = []
        left = []

        for item in items:
            path = os.path.realpath(str(item.path))

            if (path not in self.wanted):
                kept.append(item)

                continue

            (part, parts, alone) = self.wanted[path]

            if (part_of(function_name(item), parts, alone) == part):
                kept.append(item)
                self.kept[path] = self.kept.get(path, 0) + 1
            else:
                left.append(item)
                self.left[path] = self.left.get(path, 0) + 1

        unseen = [self.named[path] for path in self.wanted if path not in self.kept and path not in self.left]

        if (unseen and not session.testsfailed):
            # The file was not given to this run, or holds no test: a part of nothing would pass as a part that ran.
            # With a file that could not be collected pytest fails the run itself, and says why.
            raise pytest.UsageError(f"{OPTION}: no test was collected from the file of {', '.join(unseen)}")

        if (left):
            items[:] = kept
            config.hook.pytest_deselected(items=left)

    def pytest_deselected(self, items: list):
        self.deselected += len(items)

    def lines(self) -> list:
        left = sum(self.left.values())
        lines = [
            f"{COUNTS} {self.deselected - left} tests deselected by a marker or a keyword, "
            f"{left} left to another part of their file"
        ]

        for (path, value) in self.named.items():
            lines.append(f"{COUNTS} {value}: {self.kept.get(path, 0)} tests of this part, "
                         f"{self.left.get(path, 0)} left to the other parts")

        return lines

    def pytest_terminal_summary(self, terminalreporter):
        for line in self.lines():
            terminalreporter.write_line(line)


def pytest_addoption(parser: pytest.Parser):
    parser.addoption(OPTION,
                     action="append",
                     dest="tier_part",
                     metavar="FILE:K/N",
                     help="Of the tests of FILE, run part K of N and leave the rest to the other parts.")


def pytest_configure(config: pytest.Config):
    config.pluginmanager.register(TierParts(config), "tier-parts-selection")
