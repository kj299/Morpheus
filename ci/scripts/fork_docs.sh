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

# The fork's documentation checks, as its CI runs them (guide 13, plan item 14): the prose of every tracked Markdown and
# reStructuredText file through Vale, then the Sphinx build of docs/source. Either failing fails the script.
#
# Run it from the repository's root in the environment ci/scripts/cpu_env/linux-64-docs.lock describes, after
# overlaying the sources (ci/scripts/cpu_env/overlay_fork_sources.py), since Sphinx imports the package to document it.
#
# Upstream built the documentation through CMake, as a target that depends on the compiled package. This job
# compiles nothing, so it calls sphinx-build directly with the arguments docs/CMakeLists.txt gives it. The build fails on an
# error, and on any warning of the kinds in FATAL_WARNINGS below: a link to a page or a file that does not exist, or a
# table of contents naming a page that does not exist. Other warnings are counted in the output and do not fail the
# build. Most come from upstream's generated API pages. Five are in-page links to headings whose text holds an
# underscore or a slash (`ref.ref`): they resolve on GitHub and under MyST alone, and an extension the upstream
# configuration loads stops them resolving here.
#
# SKIP_PROSE_CHECK, when set, skips Vale and builds the pages only. The image build sets it (docker/Dockerfile, stage
# build_docs): it builds the pages the runtime image ships, in an environment that has Sphinx and no Vale, and the
# prose is CI's to check.

set -o pipefail

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." &> /dev/null && pwd )"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build/docs}"
FATAL_WARNINGS='\[(myst\.xref_missing|ref\.doc|toc\.[a-z_]+)\]'

cd "${REPO_ROOT}" || exit 2

if [[ -n "${SKIP_PROSE_CHECK}" ]]; then
    echo "== Vale: skipped (SKIP_PROSE_CHECK is set)"
else
    echo "== Vale: the prose of every tracked document"
    # The styles are committed (ci/vale/README.md), so nothing is downloaded here.
    # CHANGELOG.md is upstream's and immutable, as ci/scripts/documentation_checks.sh also holds.
    # A name is passed on whole, and one that begins with a dash with `./` in front, or Vale reads it as an option.
    git ls-files -z "*.md" "*.rst" | grep -zvxF 'CHANGELOG.md' | sed -z 's|^-|./-|' | xargs -0 vale || exit 1
fi

echo "== Sphinx: the documentation build"
mkdir -p "${BUILD_DIR}"
LOG="${BUILD_DIR}/sphinx.log"
(cd docs/source && BUILD_DIR="${BUILD_DIR}" sphinx-build -b html -j auto -T . "${BUILD_DIR}/html") 2>&1 | tee "${LOG}" | tail -n 5
STATUS=${PIPESTATUS[0]}

if [[ "${STATUS}" != "0" ]]; then
    # Sphinx saves an exception's traceback to a file and prints only its name; show both, so a CI log is enough.
    tail -n 40 "${LOG}"
    grep -o '/tmp/sphinx-err-[^ ]*\.log' "${LOG}" | sort -u | xargs -r cat
    echo ">>>> FAILED: sphinx-build exited ${STATUS}; see ${LOG}"
    exit 1
fi

echo "$(grep -c 'WARNING' "${LOG}") warnings in all"

if grep -E "WARNING.*${FATAL_WARNINGS}" "${LOG}"; then
    echo ">>>> FAILED: the build has the broken links or unreachable pages above"
    exit 1
fi

echo ">>>> PASSED: documentation built to ${BUILD_DIR}/html"
