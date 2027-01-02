#!/bin/bash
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

# The fork's Python lint, as its CI runs it (guide 13, plan item 14), over the Python files a change adds or modifies:
# yapf and isort must leave each file as it is, and pylint must report no error. Pylint's other messages are printed
# and do not fail the run, because the pylint the CPU environment resolves is newer than the one the repository's
# configuration was written for and reports conventions that configuration never weighed.
#
# Usage: ci/scripts/fork_lint.sh [BASE]
# BASE is what the change is compared with: a branch, a tag or a commit. It defaults to origin/main, or to
# origin/branch-25.10 in a clone made before the base branch was renamed. Run it from the repository's root in the
# environment ci/scripts/cpu_env/linux-64-cpu.lock describes.

DEFAULT_BASE="origin/main"
git rev-parse --verify --quiet "${DEFAULT_BASE}" > /dev/null || DEFAULT_BASE="origin/branch-25.10"
BASE="${1:-${DEFAULT_BASE}}"
REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." &> /dev/null && pwd )"

cd "${REPO_ROOT}" || exit 2

# Run by hand, this is the first of the two checks of CI's "Docs and lint" job. A change was pushed after this one
# alone had passed and failed there on the second, the prose check, so say where both are.
if [[ -z "${GITHUB_ACTIONS}" && -z "${FORK_BEFORE_PUSH}" ]]; then
    echo "NOTE: this is the lint alone. CI also checks the prose and builds the documentation;"
    echo "      ci/scripts/fork_before_push.sh runs this and that."
fi

MERGE_BASE="$(git merge-base "${BASE}" HEAD)" || { echo "cannot find where HEAD left ${BASE}"; exit 2; }
mapfile -d '' -t FILES < <(git diff -z --name-only --diff-filter=AM "${MERGE_BASE}" HEAD -- '*.py')
# A name that begins with a dash is read as an option, by pylint 4.1 even after `--`, and pylint runs the code in an
# `--init-hook=`. In front of such a name, `./` keeps it a name.
FILES=("${FILES[@]/#-/./-}")

if [[ "${#FILES[@]}" == "0" ]]; then
    echo "No Python file added or modified since ${BASE}"
    exit 0
fi

echo "Checking ${#FILES[@]} Python files added or modified since ${BASE}"
FAILED=0

# -P keeps this folder off the import path: a file named yapf.py here would be what runs, and could say what it likes.
python -P -m yapf --diff "${FILES[@]}" || { echo ">>>> FAILED: yapf would reformat the files above; run yapf -i on them"; FAILED=1; }

python -P -m isort --settings-path pyproject.toml --check-only --diff "${FILES[@]}" \
    || { echo ">>>> FAILED: isort would reorder the imports above"; FAILED=1; }

python -P -m pylint "${FILES[@]}"
python -P -m pylint --errors-only "${FILES[@]}" || { echo ">>>> FAILED: pylint reports the errors above"; FAILED=1; }

[[ "${FAILED}" == "0" ]] && echo ">>>> PASSED: yapf, isort and pylint"
exit ${FAILED}
