# SPDX-FileCopyrightText: Copyright (c) 2021-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

list(APPEND CMAKE_MESSAGE_CONTEXT "dep_core")

# Each package the build downloads is pinned to the commit its release tag named on 2027-01-02, and the version asked
# for is held to the one pinned. The others have to be installed: see environment/fetch.cmake. To move one, move the
# version here with the one the submodule or rapids-cmake asks for, and the commit to the one
# `git ls-remote <url> 'refs/tags/v<version>*'` prints, the line that ends in ^{} where there is one.
set(MORPHEUS_PACKAGE_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/external/utilities/cmake/morpheus_utils/package_config")

# cccl -- get an explicit cccl build, matx tries to pull a tag that doesn't exist.
# =========
# The version and the patch are rapids-cmake's, out of cpm/versions.json.
file(READ "${rapids-cmake-dir}/cpm/versions.json" MORPHEUS_RAPIDS_VERSIONS)
string(JSON MORPHEUS_CCCL_VERSION GET "${MORPHEUS_RAPIDS_VERSIONS}" packages CCCL version)
morpheus_pin_source(CCCL 2.7.0 https://github.com/NVIDIA/cccl.git
  b5fe509fd11a925f90d6495176707cc1184eed9d
  PATCHES "${rapids-cmake-dir}/cpm/patches/cccl/backport-suppress-execution-checks.patch"
)
morpheus_utils_configure_cccl()
morpheus_check_pin(CCCL "${MORPHEUS_CCCL_VERSION}")

# indicators
# ==========
morpheus_utils_configure_indicators()

# matx
# ====
morpheus_pin_source(matx 0.8.0 https://github.com/NVIDIA/MatX.git
  7719779532176540f70ee1f50f9f57ad0ae0ed2b
  PATCHES "${MORPHEUS_PACKAGE_CONFIG}/matx/patches/matx_cccl_interface_fix.patch"
)
morpheus_utils_configure_matx()
morpheus_check_pin(matx "${MATX_VERSION}")

# pybind11
# =========
morpheus_pin_source(pybind11 2.12.1 https://github.com/pybind/pybind11.git
  2e0815278cb899b20870a67ca8205996ef47e70f
  PATCHES "${MORPHEUS_PACKAGE_CONFIG}/pybind11/patches/gil_dec_ref.patch"
)
morpheus_utils_configure_pybind11()
morpheus_check_pin(pybind11 "${PYBIND11_VERSION}")

# RD-Kafka
# =====
morpheus_utils_configure_rdkafka()

# RxCpp
# =====
morpheus_pin_source(rxcpp 4.1.1.2 https://github.com/mdemoret-nv/RxCpp.git
  5f144832f175408840a2bd403dafab497c772dd3
)
morpheus_utils_configure_rxcpp()
morpheus_check_pin(rxcpp "${RXCPP_VERSION}")

# MRC (Should come after all third party but before NVIDIA repos)
# =====
morpheus_utils_configure_mrc()

# CuDF
# =====
morpheus_utils_configure_cudf()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
