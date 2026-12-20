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
Rewrite the counts the documents quote from the repository, so that nobody edits them by hand.

Two sets of numbers are checked by tests and were kept by hand: the distinct test count the README and guide 11 state
(`tests/morpheus/determinism/test_readme_inventory.py`), and the tracked-file and verdict counts guide 13 quotes from
`ci/artifacts/repository_audit_manifest.csv` (`tests/morpheus/determinism/test_repository_audit.py`). Every pull
request that adds a test or a file changed them, so two pull requests open at once always conflicted on the same
lines, and a merge had to pick one figure and recount. After a merge, or before a commit, run this instead:

    python ci/scripts/sync_counts.py           # rewrite the counts in place
    python ci/scripts/sync_counts.py --check   # exit 1 and say what is stale, changing nothing

The counts come from the checks' own code, imported from the test modules, so this script and the tests cannot
disagree about what a count is. It does not write manifest rows: a file without one needs its purpose written by
the person who added it, and this script lists those files and stops there.
"""

import argparse
import collections
import csv
import importlib.util
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TESTS = os.path.join(REPO_ROOT, "tests", "morpheus", "determinism")
MANIFEST = os.path.join(REPO_ROOT, "ci", "artifacts", "repository_audit_manifest.csv")
GUIDE_13 = os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "guides", "13_repository_audit.md")


def _module(name: str):
    """A test module, loaded from its file, for the counting code it holds."""
    # The test modules import helpers from `tests/`, as pytest's configuration puts it on the path.
    if (os.path.join(REPO_ROOT, "tests") not in sys.path):
        sys.path.insert(0, os.path.join(REPO_ROOT, "tests"))

    spec = importlib.util.spec_from_file_location(name, os.path.join(TESTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def _replace_span(text: str, match: re.Match, group: int, value: str) -> str:
    return text[:match.start(group)] + value + text[match.end(group):]


def test_count_edits() -> dict:
    """`{path: new text}` for each document whose stated test count is not the count of tests there are."""
    inventory = _module("test_readme_inventory")
    written = f"{inventory.count_tests():,}"
    edits = {}

    for path in inventory.DOCUMENTS.values():
        with open(path, encoding="utf-8") as handle:
            text = handle.read()

        match = inventory.CLAIM.search(text)

        if (match is None):
            raise SystemExit(f"{os.path.relpath(path, REPO_ROOT)} no longer states the count in the form the check "
                             "reads; restore the sentence before syncing")

        if (match.group(3) != written):
            edits[path] = _replace_span(text, match, 3, written)

    return edits


def _tracked() -> list:
    out = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout

    return sorted(line for line in out.splitlines() if line)


def manifest_gaps() -> tuple:
    """Tracked files without a manifest row, and rows for files no longer tracked."""
    with open(MANIFEST, encoding="utf-8", newline="") as handle:
        rows = {row["path"] for row in csv.DictReader(handle)}

    tracked = set(_tracked())

    return (sorted(tracked - rows), sorted(rows - tracked))


def guide_13_edit() -> str | None:
    """Guide 13 with its verdict table and tracked-file count taken from the manifest, or `None` when they agree."""
    with open(MANIFEST, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    counts = collections.Counter(row["verdict"] for row in rows)

    with open(GUIDE_13, encoding="utf-8") as handle:
        text = handle.read()

    table = re.search(r"\| Verdict \| Files \|.*?\n\n", text, re.S)

    if (table is None):
        raise SystemExit("guide 13 has no verdict table; restore it before syncing")

    def recount(match: re.Match) -> str:
        return f"| `{match.group(1)}` | {counts.get(match.group(1), 0)} |"

    new_table = re.sub(r"^\| `([a-z-]+)` \| \d+ \|", recount, table.group(0), flags=re.M)
    new_text = text[:table.start()] + new_table + text[table.end():]
    new_text = re.sub(r"\b[\d,]+ tracked files\b", f"{len(rows):,} tracked files", new_text, count=1)

    return new_text if new_text != text else None


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--check", action="store_true", help="report stale counts and exit 1, changing nothing")
    args = parser.parse_args(argv)

    edits = test_count_edits()
    (unlisted, untracked) = manifest_gaps()

    if (not unlisted and not untracked):
        guide = guide_13_edit()

        if (guide is not None):
            edits[GUIDE_13] = guide

    for (path, text) in sorted(edits.items()):
        print(f"{'stale' if args.check else 'updated'}: {os.path.relpath(path, REPO_ROOT)}")

        if (not args.check):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)

    for path in unlisted:
        print(f"needs a manifest row (write its purpose by hand): {path}")

    for path in untracked:
        print(f"manifest row for a file that is no longer tracked: {path}")

    if (unlisted or untracked):
        print("guide 13's counts were not synced: the manifest does not match the tree yet")

    if (not edits and not unlisted and not untracked):
        print("every count is current")

    return 1 if (unlisted or untracked or (args.check and edits)) else 0


if __name__ == "__main__":
    sys.exit(main())
