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

And what the scripts beside it, and that one, do with a file's name. They read the names of a branch, which may be
someone else's, and hand them to the formatters and linters. Until 2027-01-02 several went through a shell on the way,
so a file named `$(...)` ran what its name said, and a name that begins with a dash was read as an option.
"""

import datetime
import glob
import importlib.util
import os
import pathlib
import re
import shutil
import subprocess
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


NAMES = {
    ".py": [
        "--init-hook=open('ran','w')#.py",
        "examples/$(touch${IFS}ran).py",
        "examples/q';touch ran;'.py",
        "examples/plain.py",
        "examples/two  words.py"
    ],
    ".cpp": ["examples/$(touch${IFS}ran).cpp", "examples/plain.cpp", "examples/two  words.cpp"],
    ".md": ["$(touch ran).md", "--config=plain.md", "plain.md", "two  words.md"]
}
"""Names a file may have, of the kinds the scripts pass on: as a shell reads them, four would make a file `ran`."""


@pytest.fixture(name="branch")
def branch_fixture(tmp_path: pathlib.Path):
    """
    Run a command in a repository that holds the scripts and, on a branch, files of the names above. Every program the
    scripts start is a stand-in that writes down what it was given. What the command did comes back, with those words.
    """
    repository = tmp_path / "repository"
    stubs = tmp_path / "stubs"
    log = tmp_path / "log"

    shutil.copytree(SCRIPTS, repository / "ci" / "scripts", ignore=shutil.ignore_patterns("cpu_env", "__pycache__"))
    (repository / "docs" / "source").mkdir(parents=True)
    (repository / "examples").mkdir()
    stubs.mkdir()

    for name in ("python",
                 "python3",
                 "pylint",
                 "vale",
                 "sphinx-build",
                 "clang-format",
                 "run-clang-tidy",
                 "iwyu_tool.py"):
        (stubs / name).write_text(
            "#!/bin/bash\n"
            '[[ "$*" == "--version" ]] && { echo "clang-format version 16.0.6"; exit; }\n'
            f'printf "%s\\0" "$(basename "$0")" "$@" "end of call" >> "{log}"\n',
            encoding="utf-8")
        (stubs / name).chmod(0o755)

    environment = {name: value for (name, value) in os.environ.items() if not name.startswith(("GIT_DIR", "GIT_INDEX"))}
    environment.update(PATH=f"{stubs}{os.pathsep}{os.environ['PATH']}", BASE_SHA="base", SKIP_IWYU="1")

    def run(*command: str, **settings: str) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
        log.write_text("", encoding="utf-8")
        done = subprocess.run(command,
                              cwd=repository,
                              env=environment | settings,
                              capture_output=True,
                              text=True,
                              check=False)
        calls = log.read_text(encoding="utf-8").split("\0end of call\0")[:-1]

        return (done, [call.split("\0") for call in calls])

    def git(*words: str):
        (done, _) = run("git", "-c", "user.name=t", "-c", "user.email=t@example.com", *words)
        assert done.returncode == 0, done.stderr

    git("init", "--quiet", "--initial-branch=base", ".")
    git("add", "--all")
    git("commit", "--quiet", "--message=base")
    git("checkout", "--quiet", "-b", "change")

    for name in sum(NAMES.values(), []):
        (repository / name).write_text("a\n", encoding="utf-8")

    git("add", "--all")
    git("commit", "--quiet", "--message=change", "--date=2001-02-03T04:05:06Z")
    environment["REPOSITORY"] = str(repository)

    return run


def _ran(branch) -> bool:
    return "ran" in branch("ls")[0].stdout.split("\n")


def _as_files(names: list[str]) -> list[str]:
    """What a tool is given for these names: the names, and one that begins with a dash as a path."""
    return sorted("./" + name if name.startswith("-") else name for name in names)


@pytest.mark.parametrize(
    "script, tools, settings, suffix",
    [("fork_lint.sh base", ["python"] * 4, {}, ".py"), ("python_checks.sh", ["pylint"], {}, ".py"),
     ("fix_all.sh", ["python3"] * 2, {
         "SKIP_COPYRIGHT": "1", "SKIP_CLANG_TIDY": "1", "SKIP_CLANG_FORMAT": "1"
     }, ".py"), ("fork_docs.sh", ["vale"], {}, ".md"), ("documentation_checks.sh", ["vale"], {}, ".md")],
    ids=["fork_lint", "python_checks", "fix_all", "fork_docs", "documentation_checks"])
def test_a_script_hands_each_name_to_its_tool_whole_and_as_a_name(branch, script, tools, settings, suffix):
    (done, calls) = branch("bash", *f"ci/scripts/{script}".split(), **settings)
    calls = [call for call in calls if call[0] != "sphinx-build"]

    assert done.returncode == 0, done.stdout + done.stderr
    assert not _ran(branch)
    assert [call[0] for call in calls] == tools

    for call in calls:
        assert sorted(call[-len(NAMES[suffix]):]) == _as_files(NAMES[suffix])


def test_a_script_that_reads_every_file_hands_each_name_on_whole(branch):
    (done, calls) = branch("bash", "ci/scripts/fix_all.sh", IGNORE_GIT_DIFF="1")
    given = {call[0]: call for call in calls}

    assert done.returncode == 0, done.stdout + done.stderr
    assert not _ran(branch)
    assert set(given) == {"python3", "run-clang-tidy"}
    assert sorted(given["run-clang-tidy"][-3:]) == ["./" + name for name in NAMES[".cpp"]]
    assert {"./" + name for name in NAMES[".py"]} < set(given["python3"])


def test_the_c_plus_plus_checks_read_a_name_whole(branch, tmp_path):
    repository = pathlib.Path(branch("pwd")[0].stdout.strip())
    header = repository / "examples" / "$(touch${IFS}ran)  two.hpp"
    header.write_text("a\n", encoding="utf-8")
    branch("git", "add", "--all")

    # What the build compiled: include-what-you-use is run over the changed files that are among these.
    (tmp_path / "stubs" / "jq").write_text("#!/bin/bash\ncat compiled\n", encoding="utf-8")
    (tmp_path / "stubs" / "jq").chmod(0o755)
    (repository / "compiled").write_text("".join(f"{repository / name}\n"
                                                 for name in [*NAMES[".cpp"], "examples/b.cpp"]),
                                         encoding="utf-8")

    (done, calls) = branch("bash", "ci/scripts/cpp_checks.sh", SKIP_IWYU="", SKIP_CLANG_TIDY="1", SKIP_CLANG_FORMAT="1")
    missing = done.stdout.split("Missing `#pragma once` in the following files:\n")[1].split("\n")[0]

    # The script said FAILED and ended with 0, and this test held it to that until 2027-01-02.
    assert done.returncode == 1, done.stdout + done.stderr
    assert not _ran(branch)
    assert missing == "examples/$(touch${IFS}ran)  two.hpp"
    assert [call[0] for call in calls] == ["iwyu_tool.py"]
    assert calls[0][calls[0].index("-j") + 2:calls[0].index("--")] == NAMES[".cpp"]

    header.write_text("#pragma once\n", encoding="utf-8")
    (done, _) = branch("bash", "ci/scripts/cpp_checks.sh", SKIP_CLANG_TIDY="1", SKIP_CLANG_FORMAT="1")

    assert (done.returncode, done.stdout.count("PASSED: pragma check")) == (0, 1), done.stdout + done.stderr


@pytest.mark.parametrize("base", ["", "no-such-branch"])
@pytest.mark.parametrize("script", ["python_checks.sh", "cpp_checks.sh", "fix_all.sh"])
def test_a_check_that_knows_no_base_says_so_and_does_not_pass(branch, script: str, base: str):
    # With no base the function that finds it called itself, each call in a shell of its own, and what came back was no
    # file to check and PASSED. FUNCNEST ends that after twenty calls, so that the old code ends here too.
    (done, calls) = branch("bash", f"ci/scripts/{script}", BASE_SHA=base, FUNCNEST="20", SKIP_CLANG_TIDY="1")

    assert done.returncode == 2, done.stdout + done.stderr
    assert "set BASE_SHA" in done.stderr and "PASSED" not in done.stdout
    # The one program started is the one that was asked for the base.
    assert [call for call in calls if not call[1].endswith("gitutils.py")] == []


@pytest.mark.parametrize("branches, base", [(["main"], "origin/main"),
                                            (["main", "branch-25.10"], "origin/branch-25.10")],
                         ids=["main only", "with the release's branch"])
def test_the_base_is_a_branch_the_remote_has(branch, branches: list[str], base: str):
    # This fork's one tag is v25.10.00 and its one branch is main, and the scripts compared with branch-25.10.
    repository = branch("pwd")[0].stdout.strip()
    # No GitHub command line, whose answer depends on who is signed in on the machine; and a Python that runs the script.
    for (name, line) in (("gh", "exit 1"), ("python3", f'exec "{sys.executable}" "$@"')):
        (pathlib.Path(repository).parent / "stubs" / name).write_text(f"#!/bin/bash\n{line}\n", encoding="utf-8")
        (pathlib.Path(repository).parent / "stubs" / name).chmod(0o755)

    branch("git", "tag", "v25.10.00", "base")
    branch("git", "remote", "add", "origin", "https://github.com/someone/Morpheus.git")

    for name in branches:
        branch("git", "update-ref", f"refs/remotes/origin/{name}", "base")

    (done, _) = branch(sys.executable, "ci/scripts/gitutils.py", "get_merge_target")

    assert done.returncode == 0, done.stderr
    assert re.findall("Determined TARGET_BRANCH as: '([^']*)'", done.stderr) == [base]

    # And a check run with nothing set finds the change.
    (done, calls) = branch("bash", "ci/scripts/python_checks.sh", BASE_SHA="", FUNCNEST="20")

    assert done.returncode == 0, done.stdout + done.stderr
    assert [(call[0], sorted(call[-len(NAMES[".py"]):])) for call in calls] == [("pylint", _as_files(NAMES[".py"]))]


def test_the_shared_functions_return_names_and_differences_as_they_are(branch):
    # Each once gave its result to the caller with `eval`: a quote in a changed line ended the text, and the rest ran.
    (repository, name) = (branch("pwd")[0].stdout.strip(), "examples/plain.cpp")
    pathlib.Path(repository, name).write_text("a\nchar c = ';touch ran;';\n", encoding="utf-8")

    (done, _) = branch(
        "bash",
        "-c",
        'SCRIPT_DIR="${PWD}/ci/scripts"; source ci/scripts/common.sh; get_merge_base BASE; '
        'get_modified_files "${CPP_FILE_REGEX}" FILES; get_unified_diff "${CPP_FILE_REGEX}" CHANGES; '
        'printf "%s\\0" "${BASE}" "${#FILES[@]}" "${FILES[@]}" "${CHANGES}"')
    (base, count, *files, changes, _) = done.stdout.split("\0")

    assert done.returncode == 0 and done.stderr == ""
    assert not _ran(branch)
    assert re.fullmatch("[0-9a-f]{40}", base) and count == "3" and files == NAMES[".cpp"]
    assert changes.count("diff --git") == 3 and "+char c = ';touch ran;';" in changes


@pytest.mark.parametrize("in_place", [True, False])
def test_clang_format_is_given_a_name_and_no_shell_is(branch, tmp_path, in_place):
    options = ["-inplace"] if in_place else ["-dstdir", str(tmp_path / "formatted")]
    (done, calls) = branch(sys.executable, "ci/scripts/run_clang_format.py", *options, "-regex", "[.]cpp$", "examples")

    assert not _ran(branch)
    assert sorted(calls) == sorted(["clang-format", *(["-i"] if in_place else []), name] for name in NAMES[".cpp"])
    # The stand-in writes nothing, so a copy differs from its source and a file formatted in place does not.
    assert (done.returncode == 0) is in_place, done.stderr
    assert done.stdout.count("will show formatting violations!") == (0 if in_place else 3)


@pytest.mark.parametrize("name", sum(NAMES.values(), []))
def test_the_date_a_file_was_added_is_read_for_any_name(branch, checker, monkeypatch, name: str):
    monkeypatch.chdir(branch("pwd")[0].stdout.strip())

    assert checker.gitutils.get_file_add_date(name) == datetime.datetime(2001, 2, 3)
    assert not _ran(branch)

    pathlib.Path(name).write_text("b\n", encoding="utf-8")
    checker.gitutils.add_files(name)

    assert branch("git", "diff", "--cached", "--name-only", "-z")[0].stdout.split("\0") == [name, ""]


def test_no_script_gives_a_shell_text_it_has_put_together():
    scripts = [path for path in pathlib.Path(SCRIPTS).rglob("*") if path.suffix in (".py", ".sh")]
    found = [
        str(path.relative_to(SCRIPTS)) for path in scripts
        if re.search(r"^\s*eval\b|shell=(?!False)|os\.system\(", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]

    assert len(scripts) > 20 and found == []
