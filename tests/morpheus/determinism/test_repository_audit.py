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
The repository audit's manifest is kept honest by the tree it describes.

`ci/artifacts/repository_audit_manifest.csv` gives every tracked file a verdict: keep, update, keep-dependency or
remove. A manifest that names files the tree no longer has, or misses files the tree gained, is the drift this test
exists to catch; so is a file marked for removal that a file marked to keep still imports, because carrying out the
removal would then break what stays. A file marked `update` may import one marked for removal only when its row says
what changes. The audit guide quotes the manifest's counts, and they are checked here too.
"""

import ast
import collections
import csv
import os
import re
import subprocess

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MANIFEST = os.path.join(REPO_ROOT, "ci", "artifacts", "repository_audit_manifest.csv")
REMOVALS = os.path.join(REPO_ROOT, "ci", "artifacts", "repository_audit_removals.txt")
GUIDE = os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "guides", "13_repository_audit.md")
VERDICTS = ("keep", "update", "keep-dependency", "remove")
PACKAGE_ROOTS = ("python/morpheus/", )
CHECKED_PACKAGES = ("morpheus", "morpheus_dfp", "morpheus_llm")
"""Top-level packages whose imports must resolve to a file in the tree. `morpheus_dfp` and `morpheus_llm` are listed
although the tree no longer has them, so that an import of either reads as what it is: an import of something
removed."""

IMPORTS_FROM_HISTORY = {
    "examples/upstream_reuse/evaluate.py": "morpheus_dfp",
}
"""Files that import a removed package on purpose, from the repository's history rather than the tree: the reuse
evaluation measures upstream's `morpheus_dfp` and extracts it from the upstream commit with `git archive` before it
imports it. Only the named package is excused, and only in the named file."""

NAMES_NO_FILE = {
    # The names a reader gives files of their own
    "docs/source/developer_guide/fork_contributing.md": ("tests/morpheus/determinism/golden_CORPUS_expected.csv",
                                                         "tests/morpheus/stages/test_my_stage.py"),
    # Files of the upstream commit that each of these names beside them
    "models/inventory/abp-pcap-xgb/conversion_check.json": ("tests/tests_data/", ),
    "models/inventory/inventory.json": ("examples/abp_pcap_detection/",
                                        "models/data/",
                                        "models/datasets/",
                                        "models/model-information.csv",
                                        "models/training-tuning-scripts/"),  # kj299/siem_fun's exporter
    ".claude/skills/agentic-detection-engineering/references/portable-behavior-list.md": ("scripts/export_behaviors.py",
                                                                                          ),
    "examples/agentic_ai_hunting/README.md": ("scripts/export_behaviors.py", "docs/conf/settings.json"),
    # An agent's configuration file in a repository under attack, as in the README above
    "python/morpheus/morpheus/utils/agentic_hunt/service.py": ("docs/conf/settings.json", ),
    # Where the image build puts the environment file it copies
    "docker/Dockerfile": ("conda/environments/dev.yaml", ),
}
"""Paths a file names on purpose although the tree does not hold them, each by its start."""

WRITTEN_PATH = re.compile(r"(?<![\w/.:@$%{}~-])((?:tests|ci|docs|scripts|docker|cmake|conda|python|examples|models)/"
                          r"(?:[\w.-]+/)*[\w.-]+\.(?:py|sh|ya?ml|json|csv|md|cmake|txt|lock|conf))(?![\w/-])")


def _tracked() -> list:
    out = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
    return sorted(line for line in out.splitlines() if line)


@pytest.fixture(name="manifest", scope="module")
def manifest_fixture() -> dict:
    with open(MANIFEST, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    return {row["path"]: row for row in rows}


def test_every_tracked_file_has_exactly_one_verdict(manifest: dict):
    tracked = _tracked()
    missing = sorted(set(tracked) - set(manifest))
    stale = sorted(set(manifest) - set(tracked))

    assert missing == [], f"tracked files without a verdict: {missing[:20]}"
    assert stale == [], f"verdicts for files the tree no longer has: {stale[:20]}"
    assert all(row["verdict"] in VERDICTS for row in manifest.values())
    assert all(row["purpose"].strip() and row["why_here"].strip() and row["reason"].strip()
               for row in manifest.values())


def test_only_an_empty_file_is_recorded_as_empty(manifest: dict):
    """`bytes` is the size when a row was last written, so it ages; a 0 for a file with content was never true."""
    wrong = [
        path for (path, row) in manifest.items()
        if row["bytes"] == "0" and os.path.getsize(os.path.join(REPO_ROOT, path)) > 0
    ]

    assert wrong == []


def test_the_removal_list_is_the_manifest_s_remove_rows(manifest: dict):
    with open(REMOVALS, encoding="utf-8") as handle:
        listed = sorted(line.strip() for line in handle if line.strip() and not line.startswith("#"))

    marked = sorted(path for (path, row) in manifest.items() if row["verdict"] == "remove")

    assert listed == marked


def _module_index(paths: list) -> dict:
    index = {}

    for path in paths:
        # A compiled module is in the tree as its type stub, which is enough to say it exists.
        if not path.endswith((".py", ".pyi")):
            continue

        for root in PACKAGE_ROOTS:
            if path.startswith(root):
                module = path[len(root):path.rindex(".")].replace("/", ".")
                index.setdefault(module[:-9] if module.endswith(".__init__") else module, path)

    return index


def _parse(path: str) -> ast.AST:
    try:
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            return ast.parse(handle.read())
    except (SyntaxError, UnicodeDecodeError):
        return ast.Module(body=[], type_ignores=[])


def _imports(path: str) -> set:
    tree = _parse(path)

    names = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)

    return names


def _imports_of_removed(manifest: dict) -> dict:
    index = _module_index(list(manifest))
    removed = {path for (path, row) in manifest.items() if row["verdict"] == "remove"}
    found = collections.defaultdict(set)

    for (path, row) in manifest.items():
        if row["verdict"] == "remove" or not path.endswith(".py"):
            continue

        for name in _imports(path):
            parts = name.split(".")

            for length in range(len(parts), 0, -1):
                target = index.get(".".join(parts[:length]))

                if target is not None:
                    if target in removed:
                        found[path].add(target)
                    break

    return found


def test_nothing_kept_imports_what_is_marked_for_removal(manifest: dict):
    # The removal is marked, not done; this is the check that doing it would leave the kept tree importable.
    offenders = {
        path: targets
        for (path, targets) in _imports_of_removed(manifest).items()
        if manifest[path]["verdict"] in ("keep", "keep-dependency")
    }

    assert not offenders, f"kept files importing files marked for removal: {offenders}"


def test_a_file_the_removal_breaks_says_how_it_changes(manifest: dict):
    # An `update` file may still import what is marked for removal, because its edit lands with the removal; the
    # edit has to be written down, or the removal change has nothing to follow.
    silent = sorted(path for path in _imports_of_removed(manifest) if not manifest[path]["action"].strip())

    assert silent == [], f"files importing removals with no recorded change: {silent}"


def _unresolved(tree: ast.AST, index: dict) -> set:
    """
    The modules a parsed file imports, from the checked packages, that no file in the tree provides.

    `import a.b` and `from a.b import c` both need `a.b` to exist. `c` may be a submodule or a name defined in `a.b`,
    and only the first can be told apart from the tree, so a `from` import is checked down to its module and no
    further.
    """
    wanted = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            wanted.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            wanted.add(node.module)

    return {name for name in wanted if name.split(".")[0] in CHECKED_PACKAGES and name not in index}


def test_nothing_kept_imports_a_module_the_tree_no_longer_has(manifest: dict):
    # The check above sees only removals still to be made, because a file already deleted has left both the tree and
    # the manifest. This one resolves imports against the tree itself, so a removal already carried out cannot leave
    # a kept file importing what it took away.
    index = _module_index(_tracked())
    offenders = {}

    for (path, row) in manifest.items():
        if row["verdict"] == "remove" or not path.endswith(".py"):
            continue

        missing = {
            name
            for name in _unresolved(_parse(path), index) if name.split(".")[0] != IMPORTS_FROM_HISTORY.get(path)
        }

        if missing:
            offenders[path] = sorted(missing)

    assert not offenders, f"kept files importing modules the tree does not have: {offenders}"


def test_a_file_excused_an_import_takes_the_package_from_history():
    # The excuse holds only while the file does what it says: reads the package out of a commit with `git archive`.
    # Whether the package is back is asked of git and not of the disk: a clone that once built it still has the
    # folder, holding build leftovers git ignores, and that failed the GPU run of 2026-12-30.
    tracked = _tracked()

    for (path, package) in IMPORTS_FROM_HISTORY.items():
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            source = handle.read()

        assert '"archive"' in source and f"python/{package}" in source, path
        assert not [name for name in tracked if name.startswith(f"python/{package}/")], f"{package} is back in the tree"


def test_an_import_of_a_deleted_module_is_seen():
    # The resolver itself, against a tree that has one module, so the check above cannot pass by seeing nothing.
    index = {"morpheus.utils.entity_key": "python/morpheus/morpheus/utils/entity_key.py"}
    source = ast.parse("import morpheus.modules.input.multi_file_source\n"
                       "from morpheus_llm.llm import LLMEngine\n"
                       "from morpheus.utils.entity_key import is_missing\n"
                       "import numpy\n")

    assert _unresolved(source, index) == {"morpheus.modules.input.multi_file_source", "morpheus_llm.llm"}


def _paths_that_are_gone(name: str, text: str, tracked: set) -> set:
    """
    The paths of this repository that `text` names and the tree does not hold. A path may be written from the root or
    from a folder below it, so one that ends a tracked path is there. What is part of an address is not read: the
    pages link removed upstream files at the commit that held them, with the path as the link's own words.
    """
    gone = set()

    for line in text.splitlines():
        for written in WRITTEN_PATH.findall(re.sub(r"\[[^\]]*\]\(https?://[^)]*\)", "", line)):
            if (written not in tracked and not any(path.endswith(f"/{written}") for path in tracked)):
                gone.add(written)

    return {path for path in gone if not path.startswith(NAMES_NO_FILE.get(name, ("//", )))}


def test_a_page_a_script_and_a_recipe_name_only_files_that_are_there():
    # The conda recipe sent its reader to `test_conda_recipe.py` for the check of its requirements until 2027-01-02.
    # The check is in test_container_build.py, and no file of the other name was ever committed.
    tracked = set(_tracked())
    gone = {}

    for name in sorted(tracked):
        # Tests make files up. The audit's own tables and the two guides beside them name what was removed, and so do
        # the change log and the submodule's folder.
        if (name.startswith(("tests/", "ci/artifacts/", "external/", "examples/agentic_ai_hunting/fixtures/"))
                or name == "CHANGELOG.md" or re.search(r"guides/1[23]_", name)):
            continue

        if (name.endswith((".md", ".sh", ".yaml", ".yml", ".py", ".cmake", ".toml", ".txt", ".json"))
                or os.path.basename(name) == "Dockerfile"):
            with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as handle:
                found = _paths_that_are_gone(name, handle.read(), tracked)

            if (found):
                gone[name] = sorted(found)

    assert gone == {}, f"files that name a path the tree does not have: {gone}"


def test_every_path_excused_is_still_named_and_still_gone():
    tracked = set(_tracked())

    for (name, starts) in NAMES_NO_FILE.items():
        with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as handle:
            written = _paths_that_are_gone("", handle.read(), tracked)

        for start in starts:
            assert any(path.startswith(start) for path in written), f"{name} no longer names a missing {start}"


def test_a_path_that_is_gone_is_seen():
    tracked = {"ci/scripts/a.sh", "python/morpheus/morpheus/stages/b.py"}

    assert _paths_that_are_gone("x", "see `ci/scripts/a.sh` and ./ci/scripts/a.sh, or ci/scripts/gone.sh.",
                                tracked) == {"ci/scripts/gone.sh"}
    assert _paths_that_are_gone("x", "[`ci/c.py`](https://github.com/a/b/blob/c6a3b56d/ci/c.py) was removed",
                                tracked) == set()
    assert _paths_that_are_gone("x", "[a page](docs/gone.md)", tracked) == {"docs/gone.md"}


def test_the_guide_quotes_the_manifest_s_counts(manifest: dict):
    counts = collections.Counter(row["verdict"] for row in manifest.values())

    with open(GUIDE, encoding="utf-8") as handle:
        guide = handle.read()

    table = re.search(r"\| Verdict \| Files \|.*?\n\n", guide, re.S)

    assert table is not None, "the audit guide has no verdict table"

    stated = {
        verdict: int(count)
        for (verdict, count) in re.findall(r"^\| `([a-z-]+)` \| (\d+) \|", table.group(0), re.M)
    }

    assert stated == dict(counts), f"the guide says {stated}; the manifest holds {dict(counts)}"
    assert f"{len(manifest):,} tracked files" in guide
