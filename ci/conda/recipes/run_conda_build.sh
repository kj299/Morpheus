# SPDX-FileCopyrightText: Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

set -e

NUMARGS=$#
ARGS=$*

function hasArg {
   (( ${NUMARGS} != 0 )) && (echo " ${ARGS} " | grep -q " $1 ")
}

# The version the package is built as: the nearest tag, cut at its first hyphen, or without a tag the version
# CMakeLists.txt gives the project. See ci/scripts/project_version.sh.
function get_version() {
   echo "$("${MORPHEUS_ROOT}/ci/scripts/project_version.sh" | grep -o -E '^([^-]*?)')"
}

# Color variables
export b="\033[0;36m"
export g="\033[0;32m"
export r="\033[0;31m"
export e="\033[0;90m"
export y="\033[0;33m"
export x="\033[0m"

# Ensure yes is always selected otherwise it can stop halfway through on a prelink message
export CONDA_ALWAYS_YES=true

# Change this to switch between build/mambabuild/debug
export CONDA_COMMAND=${CONDA_COMMAND:-"mambabuild"}

# Get the path to the morpheus git folder
export MORPHEUS_ROOT=${MORPHEUS_ROOT:-$(git rev-parse --show-toplevel)}

# Export script_env variables that must be set for conda build
# CMAKE_CUDA_ARCHITECTURES is what the package is compiled for: RAPIDS, the list of architectures RAPIDS supports,
# unless set. A package for one card can name that card's architecture instead, 89 for compute capability 8.9.
# CMAKE_CONFIGURE_EXTRA_ARGS is passed to the CMake configure step as scripts/compile.sh passes it, for example
# -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE=<clone> where the build cannot download from GitHub; the other sources it
# downloads, each at one commit, are in cmake/dependencies_core.cmake.
export CMAKE_CONFIGURE_EXTRA_ARGS=${CMAKE_CONFIGURE_EXTRA_ARGS:-""}
export CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES:-"RAPIDS"}
export MORPHEUS_PYTHON_BUILD_STUBS=${MORPHEUS_PYTHON_BUILD_STUBS:-"ON"}
export MORPHEUS_CACHE_DIR=${MORPHEUS_CACHE_DIR:-"${MORPHEUS_ROOT}/.cache"}
export PARALLEL_LEVEL=${PARALLEL_LEVEL:-$(nproc)}

# Set CONDA_CHANNEL_ALIAS to mimic the conda config channel_alias property during the build
CONDA_CHANNEL_ALIAS=${CONDA_CHANNEL_ALIAS:-""}
export USE_SCCACHE=${USE_SCCACHE:-""}

export CMAKE_GENERATOR="Ninja"

# Export variables for the cache
export CCACHE_DIR="${MORPHEUS_CACHE_DIR}/ccache"
export CCACHE_NOHASHDIR=1

# Ensure the necessary folders exist before continuing
mkdir -p ${MORPHEUS_CACHE_DIR}
mkdir -p ${CCACHE_DIR}

# Local builds use ccache
# ci builds will use sccache which is a ccache work-alike but uses an S3 backend
# (https://github.com/mozilla/sccache)
if [[ "${USE_SCCACHE}" == "" ]]; then
   # Export CCACHE variables
   export CMAKE_C_COMPILER_LAUNCHER="ccache"
   export CMAKE_CXX_COMPILER_LAUNCHER="ccache"
   export CMAKE_CUDA_COMPILER_LAUNCHER="ccache"
else
   export CMAKE_C_COMPILER_LAUNCHER="sccache"
   export CMAKE_CXX_COMPILER_LAUNCHER="sccache"
   export CMAKE_CUDA_COMPILER_LAUNCHER="sccache"
fi

# Holds the arguments in an array to allow for complex json objects
CONDA_ARGS_ARRAY=()
CONDA_TOKEN_ARGS=()

if hasArg upload; then
   # Set the conda token
   CONDA_TOKEN=${CONDA_TOKEN:?"CONDA_TOKEN must be set to allow upload"}

   # Get the label to apply to the package
   CONDA_PKG_LABEL=${CONDA_PKG_LABEL:-"dev"}

   # Ensure we have anaconda-client installed for upload
   if [[ -z "$(conda list | grep anaconda-client)" ]]; then
      echo -e "${y}anaconda-client not found and is required for up. Installing...${x}"

      mamba install -y -c conda-forge "anaconda-client=1.17.0"
   fi

   echo -e "${y}Uploading conda package${x}"

   # Add the conda token needed for uploading. In an array of its own, which is never printed
   CONDA_TOKEN_ARGS=("--token" "${CONDA_TOKEN}")

   if [[ -n "${CONDA_PKG_LABEL}" ]]; then
      CONDA_ARGS_ARRAY+=("--label" "${CONDA_PKG_LABEL}")
      echo -e "${y}   Using label: ${CONDA_PKG_LABEL}${x}"
   fi
fi

# Some default args
CONDA_ARGS_ARRAY+=("--use-local")
CONDA_ARGS_ARRAY+=("--override-channels")

if [[ "${CONDA_COMMAND}" == "mambabuild" || "${CONDA_COMMAND}" == "build" ]]; then
   # Remove the timestamp from the work folder to allow caching to work better
   CONDA_ARGS_ARRAY+=("--build-id-pat" "{n}-{v}")
fi

# And default channels (should match dependencies.yaml) with optional channel alias
CONDA_ARGS_ARRAY+=("-c" "${CONDA_CHANNEL_ALIAS:+"${CONDA_CHANNEL_ALIAS%/}/"}conda-forge")
CONDA_ARGS_ARRAY+=("-c" "${CONDA_CHANNEL_ALIAS:+"${CONDA_CHANNEL_ALIAS%/}/"}rapidsai")
CONDA_ARGS_ARRAY+=("-c" "${CONDA_CHANNEL_ALIAS:+"${CONDA_CHANNEL_ALIAS%/}/"}nvidia")
CONDA_ARGS_ARRAY+=("-c" "${CONDA_CHANNEL_ALIAS:+"${CONDA_CHANNEL_ALIAS%/}/"}nvidia/label/dev")

if [[ ${NUMARGS} == 0 ]]; then
   echo -e "${r}ERROR: No arguments were provided. Please provide at least one package to build. Available packages:${x}"
   echo -e "${r}   morpheus-core${x}"
   echo -e "${r}   morpheus-libs (the same package, under its older name)${x}"
   echo -e "${r}Exiting...${x}"
   exit 12
fi

# A name that is not a package builds nothing. That used to exit 0, so a mistyped target looked like a build.
if ! (hasArg morpheus-core || hasArg morpheus-libs); then
   echo -e "${r}ERROR: none of [${ARGS}] is a package this script builds. Available packages:${x}"
   echo -e "${r}   morpheus-core${x}"
   echo -e "${r}   morpheus-libs (the same package, under its older name)${x}"
   exit 12
fi

if hasArg morpheus-core || hasArg morpheus-libs; then
   # Set GIT_VERSION to set the project version inside of meta.yaml
   export GIT_VERSION="$(get_version)"

   echo "Running conda-build for morpheus-core v${GIT_VERSION}..."
   # Not `set -x`, which would print the upload token with the rest: the log of a build is kept, and is read by more
   # people than may publish a package.
   echo "+ conda ${CONDA_COMMAND} ${CONDA_ARGS_ARRAY[*]} ${CONDA_ARGS} ci/conda/recipes/morpheus-core"
   conda ${CONDA_COMMAND} "${CONDA_TOKEN_ARGS[@]}" "${CONDA_ARGS_ARRAY[@]}" ${CONDA_ARGS} ci/conda/recipes/morpheus-core
fi
