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
#
# Download the one micromamba that creates the locked environments, and check it before anything can run it.
#
# Every package in the locks carries its SHA-256, and the action that installs them is pinned to a commit. The program
# that reads the locks and checks those digests was the exception: the action downloads it from a GitHub release by
# its version and looks at nothing. A release's file can be replaced under the same name, and whoever replaced this one
# would have run code in every job of .github/workflows/fork-cpu.yaml, ahead of every other check. So each job runs
# this first and hands the action the file, with the action's own download turned off.
#
# To move to another release, change the version and the digest together. The release publishes the digest in
# micromamba-linux-64.sha256; compare it with the file you downloaded.
#
#   ci/scripts/cpu_env/fetch_micromamba.sh <where to put it>

set -euo pipefail

VERSION="2.9.0-0"
SHA256="366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3"
URL="https://github.com/mamba-org/micromamba-releases/releases/download/${VERSION}/micromamba-linux-64"

TARGET="${1:?the path to put micromamba at}"

mkdir -p "$(dirname "${TARGET}")"

# Beside its place, and moved there only once it is known to be the file named above.
PARTIAL="$(mktemp "${TARGET}.XXXXXX")"
trap 'rm -f "${PARTIAL}"' EXIT

curl --fail --silent --show-error --location --proto '=https' --retry 5 --retry-delay 2 --retry-all-errors \
     --max-time 300 --output "${PARTIAL}" "${URL}"

FOUND="$(sha256sum < "${PARTIAL}" | cut -d ' ' -f 1)"

if [[ "${FOUND}" != "${SHA256}" ]]; then
    echo "FAILED: micromamba ${VERSION} from ${URL} has the SHA-256 ${FOUND} and not ${SHA256}. Nothing was installed." >&2
    exit 1
fi

chmod 755 "${PARTIAL}"
mv "${PARTIAL}" "${TARGET}"
echo "micromamba ${VERSION} is at ${TARGET}, its SHA-256 checked"
