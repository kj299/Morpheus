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

# Sourced when the `morpheus` environment is activated in a container; docker/Dockerfile copies it to
# `etc/conda/activate.d`.
#
# The NVIDIA libraries PyTorch's wheel brings do not look in the environment for the C++ runtime. Where PyTorch is
# imported before Morpheus they take the system's, which on Ubuntu 22.04 is older than MRC and cuDF were built for,
# and those then fail to import: "version `GLIBCXX_3.4.32' not found". A process has one C++ runtime, so load the
# environment's first. It is newer than the system's and runs everything the system's does.
_morpheus_libstdcxx="${CONDA_PREFIX}/lib/libstdc++.so.6"

if [ -e "${_morpheus_libstdcxx}" ]; then
    case ":${LD_PRELOAD:-}:" in
        *":${_morpheus_libstdcxx}:"*) ;;
        *) export LD_PRELOAD="${_morpheus_libstdcxx}${LD_PRELOAD:+:${LD_PRELOAD}}" ;;
    esac
fi

unset _morpheus_libstdcxx
