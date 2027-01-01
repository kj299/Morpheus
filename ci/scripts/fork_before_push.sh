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

# What to run before a push: every check of the fork workflow's "Docs and lint" job, in one command.
#
# The job runs two scripts, fork_lint.sh and fork_docs.sh, and a change was pushed after only the first had been run
# here: the lint passed, and the prose check, which is the first thing the second does, failed on GitHub on two lines
# (fork pull request 197). One command leaves nothing to remember. It runs the scripts the job's steps run, in the
# job's order, and runs the second whatever the first said, as the job does; the prose is checked before the pages are
# built, so a line Vale refuses shows in seconds. tests/morpheus/determinism/test_cpu_lock.py holds this script to the
# job: a check added to one and not to the other fails there.
#
# Usage: ci/scripts/fork_before_push.sh [BASE]
# BASE is what the lint compares the change with, as fork_lint.sh reads it. Run it from the repository's root in the
# environment ci/scripts/cpu_env/linux-64-docs.lock describes, after overlaying the sources
# (ci/scripts/cpu_env/overlay_fork_sources.py). The lint reads committed files, so commit first.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
FAILED=()
# Tells fork_lint.sh it is not being run alone, so it does not point back here.
export FORK_BEFORE_PUSH=1

echo "=== fork_lint.sh: the Python the change adds or modifies"
"${SCRIPT_DIR}/fork_lint.sh" "$@" || FAILED+=("fork_lint.sh")

echo ""
echo "=== fork_docs.sh: the prose, then the documentation build"
"${SCRIPT_DIR}/fork_docs.sh" || FAILED+=("fork_docs.sh")

echo ""
if [[ "${#FAILED[@]}" != "0" ]]; then
    echo ">>>> FAILED before the push: ${FAILED[*]}"
    exit 1
fi

echo ">>>> PASSED: the lint, the prose check and the documentation build"
