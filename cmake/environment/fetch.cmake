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

# Two CMake files the build needs are downloaded with a single `file(DOWNLOAD)`: RAPIDS.cmake by the
# external/utilities submodule, which does not look at whether it worked, and CPM.cmake by rapids-cmake, which does.
# When either download fails, an empty file is left in its place. The configure step then stops at the first command
# the file should have defined, and does so again every time, since the file is there and is not asked for a second
# time. Both skip a file that is already present, so it is put there first, by a download that tries again and says
# what went wrong. Everything else the build fetches goes through FetchContent or git, which try again by themselves.

set(MORPHEUS_FETCH_ATTEMPTS 5 CACHE STRING "How many times to try each file the build downloads")
set(MORPHEUS_FETCH_DELAY 2 CACHE STRING "Seconds before the second attempt; each later wait is twice the one before")
mark_as_advanced(MORPHEUS_FETCH_ATTEMPTS MORPHEUS_FETCH_DELAY)

# Sets `result` to TRUE when `file` holds something, and has the MD5 `hash` where one is given.
function(morpheus_fetched file hash result)
  set(${result} FALSE PARENT_SCOPE)

  if(NOT EXISTS "${file}")
    return()
  endif()

  file(SIZE "${file}" size)

  if(size EQUAL 0)
    return()
  endif()

  if(hash)
    file(MD5 "${file}" found)

    if(NOT found STREQUAL hash)
      return()
    endif()
  endif()

  set(${result} TRUE PARENT_SCOPE)
endfunction()

# Puts what is at `url` in `file`, unless it is there: morpheus_fetch(<url> <file> [MD5 <hash>])
function(morpheus_fetch url file)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "MD5" "")
  morpheus_fetched("${file}" "${arg_MD5}" ready)

  if(ready)
    return()
  endif()

  set(delay ${MORPHEUS_FETCH_DELAY})

  foreach(attempt RANGE 1 ${MORPHEUS_FETCH_ATTEMPTS})
    # Beside its place and then moved into it, so that a file that is there is a whole one.
    file(DOWNLOAD "${url}" "${file}.partial" STATUS status INACTIVITY_TIMEOUT 60)
    list(GET status 0 code)
    list(GET status 1 reason)
    morpheus_fetched("${file}.partial" "${arg_MD5}" ready)

    if(code EQUAL 0 AND ready)
      file(RENAME "${file}.partial" "${file}")
      return()
    endif()

    if(code EQUAL 0)
      set(reason "what came back is empty or is not the file expected")
    endif()

    file(REMOVE "${file}.partial")
    message(STATUS "Download ${attempt} of ${MORPHEUS_FETCH_ATTEMPTS} of ${url} failed: ${reason}")

    if(attempt LESS MORPHEUS_FETCH_ATTEMPTS)
      execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${delay})
      math(EXPR delay "${delay} * 2")
    endif()
  endforeach()

  # An empty or damaged file from an earlier run would be taken for the real one.
  file(REMOVE "${file}")
  message(FATAL_ERROR "Could not download ${url}: ${reason}. This is the network or the server and not the build: "
                      "run the configure step again.")
endfunction()

# RAPIDS.cmake, where the submodule's ensure_rapids_cmake_init.cmake looks for it.
function(morpheus_fetch_rapids_cmake version)
  morpheus_fetch("https://raw.githubusercontent.com/rapidsai/rapids-cmake/branch-${version}/RAPIDS.cmake"
                 "${CMAKE_BINARY_DIR}/RAPIDS_CMAKE_${version}.cmake")
endfunction()

# CPM.cmake, where rapids_cpm_download looks for it when `source_cache` is the CPM source cache. The version and its
# hash are read from rapids-cmake, so that they cannot differ from the ones it checks. If they cannot be read there,
# or the location was chosen by the caller, the download is left to rapids-cmake.
function(morpheus_fetch_cpm source_cache)
  set(definition "${rapids-cmake-dir}/cpm/detail/download.cmake")

  if(DEFINED CPM_DOWNLOAD_LOCATION OR NOT EXISTS "${definition}")
    return()
  endif()

  file(READ "${definition}" text)

  if(NOT text MATCHES "set\\(CPM_DOWNLOAD_VERSION ([0-9.]+)\\)")
    return()
  endif()

  set(version "${CMAKE_MATCH_1}")

  if(NOT text MATCHES "set\\(CPM_DOWNLOAD_MD5_HASH ([0-9a-f]+)\\)")
    return()
  endif()

  morpheus_fetch("https://github.com/cpm-cmake/CPM.cmake/releases/download/v${version}/CPM.cmake"
                 "${source_cache}/cpm/CPM_${version}.cmake" MD5 "${CMAKE_MATCH_1}")
endfunction()
