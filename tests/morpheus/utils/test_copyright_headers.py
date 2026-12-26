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
Where `ci/scripts/copyright.py` puts the license header it adds to a file that has none.

A Markdown file can open with YAML front matter, and an agent skill has to: its name and description are read from
there, and only when the first line of the file is `---`. The script put the header on the first line of every
file but a script's, so running `ci/scripts/fix_all.sh` over a skill left a file no agent would load.
"""

import datetime
import glob
import importlib.util
import os
import sys

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SCRIPTS = os.path.join(REPO_ROOT, "ci", "scripts")
SKILLS = sorted(glob.glob(os.path.join(REPO_ROOT, ".claude", "skills", "*", "SKILL.md")))


@pytest.fixture(name="checker", scope="module")
def checker_fixture():
    """`ci/scripts/copyright.py`, which is a script and in no package."""
    sys.path.insert(0, SCRIPTS)

    try:
        spec = importlib.util.spec_from_file_location("fork_copyright", os.path.join(SCRIPTS, "copyright.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(SCRIPTS)

    return module


def _fixed(checker, path, text: str) -> str:
    """What a file holding `text` holds once the script has added the header, having checked that it then passes."""
    path.write_text(text, encoding="utf-8")

    assert checker.check_copyright(str(path), False, verify_apache_v2=True) != []
    assert checker.check_copyright(str(path), False, verify_apache_v2=True, do_insert_license=True) == []

    fixed = path.read_text(encoding="utf-8")

    assert checker.check_copyright(str(path), False, verify_apache_v2=True) == []
    assert f"Copyright (c) {datetime.datetime.now().year}, NVIDIA CORPORATION" in fixed

    return fixed


@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: os.path.basename(os.path.dirname(path)))
def test_a_skill_is_still_a_skill_with_the_header_added(checker, tmp_path, skill: str):
    with open(skill, encoding="utf-8") as handle:
        text = handle.read()

    fixed = _fixed(checker, tmp_path / "SKILL.md", text)
    (_, before, body) = text.split("---\n", 2)
    (opening, after, rest) = fixed.split("---\n", 2)

    assert opening == "" and after == before and yaml.safe_load(after)["name"]
    # The header is a comment of its own below the front matter, and the text follows it unchanged.
    assert rest.startswith("\n<!--\n") and rest.endswith("-->\n" + body)


def test_there_are_skills_to_check():
    assert len(SKILLS) >= 4


@pytest.mark.parametrize("text", ["# Title\n\nText.\n", "---\n\nA rule at the top, and no front matter.\n"])
def test_a_file_without_front_matter_gets_the_header_first(checker, tmp_path, text: str):
    fixed = _fixed(checker, tmp_path / "page.md", text)

    assert fixed.startswith("<!--\n") and fixed.endswith("\n" + text)


def test_a_yaml_document_marker_is_not_front_matter(checker, tmp_path):
    text = "---\na: 1\n---\nb: 2\n"
    fixed = _fixed(checker, tmp_path / "two.yaml", text)

    assert fixed.startswith("# SPDX-FileCopyrightText") and fixed.endswith("\n" + text)


def test_a_script_keeps_its_first_line(checker, tmp_path):
    fixed = _fixed(checker, tmp_path / "run.sh", "#!/bin/bash\necho hello\n")

    assert fixed.startswith("#!/bin/bash\n# SPDX-FileCopyrightText") and fixed.endswith("\necho hello\n")
