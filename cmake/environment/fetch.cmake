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

# Everything the build downloads, it downloads here: the sources of a package at one commit, and CPM.cmake held to its
# SHA-256. What is not pinned has to be installed.
#
# Left to themselves the external/utilities submodule and rapids-cmake take rapids-cmake from the head of a branch and
# each package from a tag. Both can be moved to other code, by whoever holds the repository or the account behind it,
# and what a package brings runs on this machine as soon as it is configured. They also take RAPIDS.cmake and CPM.cmake
# with a single `file(DOWNLOAD)` each. The submodule does not look at whether that worked, and when either fails an
# empty file is left in its place: the configure step then stops at the first command the file should have defined, and
# does so again every time, since the file is there and is not asked for a second time. So each is put where it is
# looked for, before it is looked for, by a download that tries again and says what went wrong.

set(MORPHEUS_FETCH_ATTEMPTS 5 CACHE STRING "How many times to try each thing the build downloads")
set(MORPHEUS_FETCH_DELAY 2 CACHE STRING "Seconds before the second attempt; each later wait is twice the one before")
mark_as_advanced(MORPHEUS_FETCH_ATTEMPTS MORPHEUS_FETCH_DELAY)

# Sets `result` to TRUE when `file` has the SHA-256 `hash`.
function(morpheus_fetched file hash result)
  set(${result} FALSE PARENT_SCOPE)

  if(EXISTS "${file}")
    file(SHA256 "${file}" found)

    if(found STREQUAL hash)
      set(${result} TRUE PARENT_SCOPE)
    endif()
  endif()
endfunction()

# After attempt number `attempt` at `what` failed for `reason`: says so, and waits when there is another to come.
function(morpheus_fetch_again what attempt reason)
  message(STATUS "Download ${attempt} of ${MORPHEUS_FETCH_ATTEMPTS} of ${what} failed: ${reason}")

  if(attempt LESS MORPHEUS_FETCH_ATTEMPTS)
    math(EXPR delay "${MORPHEUS_FETCH_DELAY} << (${attempt} - 1)")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${delay})
  endif()
endfunction()

# Puts what is at `url` in `file`, unless it is there: morpheus_fetch(<url> <file> SHA256 <hash>)
function(morpheus_fetch url file)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "SHA256" "")
  string(LENGTH "${arg_SHA256}" length)

  # The build runs what it downloads, so there is no download of something nobody wrote down.
  if(NOT length EQUAL 64 OR NOT arg_SHA256 MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "${url} is downloaded by its SHA-256, all 64 digits of it, and not by '${arg_SHA256}'")
  endif()

  morpheus_fetched("${file}" "${arg_SHA256}" ready)

  if(ready)
    return()
  endif()

  foreach(attempt RANGE 1 ${MORPHEUS_FETCH_ATTEMPTS})
    # Beside its place and then moved into it, so that a file that is there is a whole one.
    file(DOWNLOAD "${url}" "${file}.partial" STATUS status INACTIVITY_TIMEOUT 60)
    list(GET status 0 code)
    list(GET status 1 reason)
    morpheus_fetched("${file}.partial" "${arg_SHA256}" ready)

    if(code EQUAL 0 AND ready)
      file(RENAME "${file}.partial" "${file}")
      return()
    endif()

    set(advice "This is the network or the server and not the build: run the configure step again.")

    if(code EQUAL 0)
      file(SIZE "${file}.partial" size)

      if(size EQUAL 0)
        set(reason "what came back is empty")
      else()
        file(SHA256 "${file}.partial" found)
        set(reason "what came back has the SHA-256 ${found}, and the file written down has ${arg_SHA256}")
        string(CONCAT advice "Either something on the way answered in the server's place, or the file there is another "
                             "one now. Find out which before you change what is written down.")
      endif()
    endif()

    file(REMOVE "${file}.partial")
    morpheus_fetch_again("${url}" ${attempt} "${reason}")
  endforeach()

  # An empty or damaged file from an earlier run would be taken for the real one.
  file(REMOVE "${file}")
  message(FATAL_ERROR "Could not download ${url}: ${reason}. ${advice}")
endfunction()

# Runs git in `directory` and sets `reason` to what it said when it fails, and to nothing when it does not:
# morpheus_git(<reason> <directory> <argument>...)
function(morpheus_git reason directory)
  # A build started by a git hook has these set, and git would then work in the repository of the hook.
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE --unset=GIT_INDEX_FILE
            GIT_TERMINAL_PROMPT=0 "${GIT_EXECUTABLE}" -C "${directory}" ${ARGN}
    RESULT_VARIABLE code
    OUTPUT_VARIABLE said
    ERROR_VARIABLE said
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE)

  if(code EQUAL 0)
    set(${reason} "" PARENT_SCOPE)
  elseif(said STREQUAL "")
    set(${reason} "git ended with ${code}" PARENT_SCOPE)
  else()
    set(${reason} "${said}" PARENT_SCOPE)
  endif()
endfunction()

# Has the build take the sources of `name` from `url` at `commit`, which is its release `version`:
# morpheus_pin_source(<name> <version> <url> <commit> [PATCHES <file>...])
#
# A commit is named by the hash of what it holds, and git checks what it receives against that name, so this is the code
# that was there when the commit was written down, or nothing. It is kept in the CPM source cache, in a directory named
# after the commit and the patches applied to it, and CPM and FetchContent are told to take it from there. A directory
# the caller chose with -DCPM_<name>_SOURCE or -DFETCHCONTENT_SOURCE_DIR_<NAME> stays chosen.
function(morpheus_pin_source name version url commit)
  cmake_parse_arguments(PARSE_ARGV 4 arg "" "" "PATCHES")
  string(LENGTH "${commit}" length)

  if(NOT length EQUAL 40 OR NOT commit MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "${name} is taken at a commit, by all forty digits of its name, and not at '${commit}'")
  endif()

  string(TOUPPER "${name}" upper)

  foreach(variable CPM_${name}_SOURCE FETCHCONTENT_SOURCE_DIR_${upper})
    # FetchContent keeps the one it was given in the cache, so the next configure step finds ours there.
    if(NOT "${${variable}}" STREQUAL "" AND NOT "${${variable}}" STREQUAL "${MORPHEUS_PINNED_${name}_DIR}")
      message(STATUS "Taking ${name} from ${${variable}}, which ${variable} names")
      # For CPM and for FetchContent, whichever of the two was given.
      set(CPM_${name}_SOURCE "${${variable}}" PARENT_SCOPE)
      set(FETCHCONTENT_SOURCE_DIR_${upper} "${${variable}}" PARENT_SCOPE)
      return()
    endif()
  endforeach()

  set(key "${commit}")

  foreach(patch IN LISTS arg_PATCHES)
    file(SHA256 "${patch}" digest)
    string(APPEND key " ${digest}")
  endforeach()

  string(SHA256 key "${key}")
  string(SUBSTRING "${key}" 0 16 key)
  set(root "${MORPHEUS_CACHE_DIR}/cpm/pinned")
  set(directory "${root}/${name}-${version}-${key}")
  file(MAKE_DIRECTORY "${root}")
  file(LOCK "${root}/.lock" GUARD FUNCTION)

  if(NOT EXISTS "${directory}")
    find_package(Git REQUIRED)
    message(STATUS "Downloading ${name} ${version}, commit ${commit} of ${url}")
    # Beside its place and then moved into it, so that a directory that is there is a whole one.
    set(partial "${directory}.partial")
    file(REMOVE_RECURSE "${partial}")
    file(MAKE_DIRECTORY "${partial}")
    morpheus_git(reason "${partial}" init --quiet)

    if(NOT reason)
      foreach(attempt RANGE 1 ${MORPHEUS_FETCH_ATTEMPTS})
        morpheus_git(reason "${partial}" fetch --quiet --depth 1 --no-tags "${url}" "${commit}")

        if(NOT reason)
          break()
        endif()

        morpheus_fetch_again("${url}" ${attempt} "${reason}")
      endforeach()
    endif()

    if(NOT reason)
      morpheus_git(reason "${partial}" -c advice.detachedHead=false checkout --quiet --detach "${commit}")
    endif()

    foreach(patch IN LISTS arg_PATCHES)
      if(NOT reason)
        morpheus_git(reason "${partial}" apply --whitespace=fix "${patch}")
      endif()
    endforeach()

    if(reason)
      file(REMOVE_RECURSE "${partial}")
      message(FATAL_ERROR "Could not get ${name} at commit ${commit} of ${url}: ${reason}")
    endif()

    file(RENAME "${partial}" "${directory}")
  endif()

  set(CPM_${name}_SOURCE "${directory}" PARENT_SCOPE)
  set(FETCHCONTENT_SOURCE_DIR_${upper} "${directory}" PARENT_SCOPE)
  set(MORPHEUS_PINNED_${name}_DIR "${directory}" CACHE INTERNAL "")
  set(MORPHEUS_PINNED_${name} "${version}" PARENT_SCOPE)
endfunction()

# After what configures `name`: stops when the build asked for another version of it than the one that is pinned. CPM
# does not notice, since it takes the directory it was given for whatever it was asked for. It records no version for
# one either, and would warn of each package that asks for this one that it needs a newer one, so that is done here.
function(morpheus_check_pin name asked)
  if(NOT DEFINED MORPHEUS_PINNED_${name})
    return()
  endif()

  if(NOT "${asked}" VERSION_EQUAL "${MORPHEUS_PINNED_${name}}")
    message(FATAL_ERROR "The build asks for ${name} '${asked}', and the commit pinned for it is version "
                        "${MORPHEUS_PINNED_${name}}. Move the version and the commit together, where "
                        "morpheus_pin_source(${name}) is called.")
  endif()

  set(CPM_PACKAGE_${name}_VERSION "${asked}" CACHE INTERNAL "")
endfunction()

# Has CPM and FetchContent download nothing of their own accord. A package that is not pinned has to be installed, and
# one that is not is an error that names it, where it would have been taken from wherever its tag or its branch pointed
# that day. A macro, since these are for the caller's scope and everything below it.
macro(morpheus_download_only_what_is_pinned)
  set(CPM_LOCAL_PACKAGES_ONLY ON)
  set(FETCHCONTENT_FULLY_DISCONNECTED ON)
endmacro()

# RAPIDS.cmake, where the submodule's ensure_rapids_cmake_init.cmake looks for it, out of the sources of rapids-cmake
# that morpheus_pin_source named. One from an earlier run, which came from the branch, is replaced.
function(morpheus_place_rapids_cmake version)
  file(COPY_FILE "${FETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE}/RAPIDS.cmake"
       "${CMAKE_BINARY_DIR}/RAPIDS_CMAKE_${version}.cmake" ONLY_IF_DIFFERENT)
endfunction()

# CPM.cmake, where rapids_cpm_download looks for it when `source_cache` is the CPM source cache. rapids-cmake would hold
# it to an MD5, and two files can be made with one MD5. If the location was chosen by the caller, it is left to
# rapids-cmake.
function(morpheus_fetch_cpm source_cache version sha256)
  if(DEFINED CPM_DOWNLOAD_LOCATION)
    return()
  endif()

  file(READ "${rapids-cmake-dir}/cpm/detail/download.cmake" text)

  if(NOT text MATCHES "set\\(CPM_DOWNLOAD_VERSION ([0-9.]+)\\)" OR NOT CMAKE_MATCH_1 STREQUAL version)
    message(FATAL_ERROR "rapids-cmake asks for CPM '${CMAKE_MATCH_1}', and the version pinned is ${version}. Move the "
                        "version and the SHA-256 together, where morpheus_fetch_cpm is called.")
  endif()

  morpheus_fetch("https://github.com/cpm-cmake/CPM.cmake/releases/download/v${version}/CPM.cmake"
                 "${source_cache}/cpm/CPM_${version}.cmake" SHA256 "${sha256}")
endfunction()
