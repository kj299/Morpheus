<!--
SPDX-FileCopyrightText: Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Contributing to Morpheus

> **Note for this fork**: This page is the upstream guide to building from source and contributing to Morpheus, and its
> issue links point at the upstream project. To change this fork and get the change through its checks, follow
> [Contributing to This Fork](./fork_contributing.md): the locked CPU environment, the source overlay, the test
> tiers that `ci/scripts/gpu_conformance.sh` lists, and the `fork-cpu.yaml` workflow that runs them.

Contributions to Morpheus fall into the following three categories.

1. To report a bug, request a new feature, or report a problem with
    documentation, file an [issue](https://github.com/nv-morpheus/Morpheus/issues/new/choose)
    describing in detail the problem or new feature. The Morpheus team evaluates
    and triages issues, and schedules them for a release. If you believe the
    issue needs priority attention, comment on the issue to notify the
    team.
2. To propose and implement a new Feature, file a new feature request
    [issue](https://github.com/nv-morpheus/Morpheus/issues/new/choose). Describe the
    intended feature and discuss the design and implementation with the team and
    community. Once the team agrees that the plan is good, go ahead and
    implement it, using the [code contributions](#code-contributions) guide below.
3. To implement a feature or bug-fix for an existing outstanding issue,
    follow the [code contributions](#code-contributions) guide below. If you
    need more context on a particular issue, ask in a comment.

As contributors and maintainers to this project,
you are expected to abide by Morpheus' code of conduct.
More information can be found at: [Contributor Code of Conduct](https://github.com/nv-morpheus/.github/blob/main/CODE_OF_CONDUCT.md).

## Code contributions

### Your first issue

1. Find an issue to work on. The best way is to search for issues with the [good first issue](https://github.com/nv-morpheus/Morpheus/issues) label.
2. Comment on the issue stating that you are going to work on it.
3. Code! Make sure to update unit tests! Ensure the [license headers are set properly](#licensing).
4. When done, [create your pull request](https://github.com/nv-morpheus/Morpheus/compare).
5. Wait for other developers to review your code and update code as needed.
6. Once reviewed and approved, a Morpheus developer will merge your pull request.

Remember, if you are unsure about anything, don't hesitate to comment on issues and ask for clarifications!

### Seasoned developers

Once you have gotten your feet wet and are more comfortable with the code, you can review the prioritized issues for our next release in our [project boards](https://github.com/nv-morpheus/Morpheus/projects).

> **Pro Tip:** Always review the release board with the highest number for issues to work on. This is where Morpheus developers also focus their efforts.

Review the unassigned issues, and find an issue to which you are comfortable contributing. Start with _Step 2_ above, commenting on the issue to let others know you are working on it. If you have any questions related to the implementation of the issue, ask them in the issue instead of the PR.

## Building from Source

The following instructions are for developers who are getting started with the Morpheus repository. The Morpheus development environment is flexible (Docker, Conda and bare metal workflows) but has a high number of dependencies that can be difficult to set up. These instructions outline the steps for setting up a development environment inside a Docker container or on a host machine with Conda.

All of the following instructions assume that the given variable has been defined:
 - `MORPHEUS_ROOT`: The Morpheus repository has been checked out at a location specified by this variable. Any non-absolute paths are relative to `MORPHEUS_ROOT`.


### Clone the repository and pull large file data from Git LFS

```bash
export MORPHEUS_ROOT=$(pwd)/morpheus
git clone https://github.com/kj299/Morpheus.git $MORPHEUS_ROOT
cd $MORPHEUS_ROOT
```

This is the fork, whose files the rest of this page describes. To work on the upstream project instead, clone `https://github.com/nv-morpheus/Morpheus.git` and follow the guide in that repository.

Ensure all submodules are checked out:

```bash
git submodule update --init --recursive
```

The large model and data files in this repo are stored using [Git Large File Storage (LFS)](https://git-lfs.github.com/). These files will be required for running the training/validation scripts and example pipelines for the Morpheus pre-trained models.

By default only those files stored in LFS strictly needed for running Morpheus are included when the Morpheus repository is cloned. Additional datasets can be downloaded using the `scripts/fetch_data.py` script. Refer to the section [Git LFS](../getting_started.md#git-lfs) of the [getting_started.md](../getting_started.md) guide for details on this.

### Build in Docker Container

This workflow utilizes a Docker container to set up most dependencies ensuring a consistent environment.

#### Prerequisites

1. Ensure all [requirements](../getting_started.md#requirements) from [getting_started.md](../getting_started.md) are met.
1. Build the development container
   ```bash
   ./docker/build_container_dev.sh
   ```
   1. The container image will default to `morpheus:dev-YYMMDD-amd64` where `YYMMDD` is the current 2 digit year, month and day respectively. The tag can be overridden by setting `DOCKER_IMAGE_TAG`. For example,
      ```bash
      DOCKER_IMAGE_TAG=my_tag ./docker/build_container_dev.sh
      ```
      Would build the container `morpheus:my_tag`.
   1. Note: This does not build any Morpheus or MRC code and defers building the code until the entire repo can be mounted into a running container. This allows for faster incremental builds during development.
2. Run the development container
   ```bash
   ./docker/run_container_dev.sh
   ```
   1. The container tag follows the same rules as `build_container_dev.sh` and will default to the `dev-YYMMDD-amd64` of the current day. To run an image built on another day, or under another tag, specify it with `DOCKER_IMAGE_TAG`. For example, `DOCKER_IMAGE_TAG=my_tag ./docker/run_container_dev.sh`
   2. This will automatically mount the current working directory to `/workspace`.
   3. The container cannot use your `ssh-agent` unless you start it with `DOCKER_FORWARD_SSH_AGENT=1`, for instance to push over SSH from inside it. While it runs, everything in it can then sign in with your keys.

3. Compile Morpheus
   ```bash
   ./scripts/compile.sh
   ```
   This script will run CMake Configure with default options, the CMake build and install Morpheus into the environment.

4. [Run Morpheus](../getting_started.md#running-morpheus)
   ```bash
   morpheus run pipeline-nlp ...
   ```
   At this point, Morpheus can be fully used. Any changes to Python code will not require a rebuild. Changes to C++ code will require calling `./scripts/compile.sh`.

### Build in a Conda Environment

If a [Conda](https://docs.conda.io/projects/conda/en/latest/) environment on the host machine is preferred over Docker, it is relatively easy to install the necessary dependencies (In reality, the Docker workflow creates a Conda environment inside the container).

#### Conda Environment YAML Files
Morpheus provides multiple Conda environment files to support different workflows. Morpheus utilizes [rapids-dependency-file-generator](https://pypi.org/project/rapids-dependency-file-generator/) to manage these multiple environment files. All of Morpheus' Conda and [pip](https://pip.pypa.io/en/stable/) dependencies along with the different environments are defined in the `dependencies.yaml` file.

The following are the available Conda environment files, all are located in the `conda/environments` directory, with the following naming convention: `<environment>_<cuda_version>_arch-<architecture>.yaml`. This fork builds for `x86_64` only.
| Environment | File | Description |
| --- | --- | --- |
| `all` | `all_cuda-128_arch-x86_64.yaml` | All dependencies required to build, run and test Morpheus, along with the examples. This is a superset of the `dev` and `runtime` environments. |
| `dev` | `dev_cuda-128_arch-x86_64.yaml` | Dependencies required to build, run and test Morpheus. This is a superset of the `runtime` environment. |
| `runtime` | `runtime_cuda-128_arch-x86_64.yaml` | Minimal set of dependencies strictly required to run Morpheus. |

The fork's own CI environments, `cpu-test`, `cpu-docs` and `cpu-build`, are defined in the same file and locked under
`ci/scripts/cpu_env`; [the fork's contributor guide](./fork_contributing.md) describes them.


##### Updating Morpheus Dependencies
Changes to Morpheus dependencies can be made in the `dependencies.yaml` file, then run `rapids-dependency-file-generator` to update the individual environment files in the `conda/environments` directory  .

Install `rapids-dependency-file-generator` into the base Conda environment, at the release `.pre-commit-config.yaml` names:
```bash
conda run -n base --live-stream pip install rapids-dependency-file-generator==1.13.11
```

Then to generate update the individual environment files run:
```bash
conda run -n base --live-stream rapids-dependency-file-generator
```

When ready, commit both the changes to the `dependencies.yaml` file and the updated environment files into the repo.

#### Prerequisites

- Volta architecture GPU or better
- [CUDA 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive)
- `conda`
  - If `conda` is not installed, we recommend using the [MiniForge install guide](https://github.com/conda-forge/miniforge). This will install `conda` and set the channel default to use `conda-forge`.

1. Set up environment variables and clone the repo:
   ```bash
   export MORPHEUS_ROOT=$(pwd)/morpheus
   git clone https://github.com/kj299/Morpheus.git $MORPHEUS_ROOT
   cd $MORPHEUS_ROOT
   ```
1. Ensure all submodules are checked out:
   ```bash
   git submodule update --init --recursive
   ```
1. Create the Morpheus Conda environment using either the `dev` or `all` environment file. Refer to the [Conda Environment YAML Files](#conda-environment-yaml-files) section for more information.
   ```bash
   conda env create --solver=libmamba -n morpheus --file conda/environments/dev_cuda-128_arch-x86_64.yaml
   ```
   or
   ```bash
   conda env create --solver=libmamba -n morpheus --file conda/environments/all_cuda-128_arch-x86_64.yaml

   ```

   This creates a new environment named `morpheus`. Activate the environment with:
   ```bash
   conda activate morpheus
   ```

1. Build Morpheus
   ```bash
   ./scripts/compile.sh
   ```
   This script will build and install Morpheus into the Conda environment.
1. Test the build (Note: some tests will be skipped)
   Some of the tests will rely on external data sets.
   ```bash
   MORPHEUS_ROOT=${PWD}

   git lfs install
   git lfs update
   ./scripts/fetch_data.py fetch all
   ```
   This script will fetch the data sets needed. Then run:
   ```bash
   pytest
   ```
1. Optional: Run full end-to-end tests
   - Run end-to-end (aka slow) tests:
      ```bash
      pytest --run_slow
      ```
1. Optional: Run Kafka tests
   - Download Kafka:
      ```bash
      python ./ci/scripts/download_kafka.py
      ```
      The script compares the archive with the SHA-512 written in it before it unpacks anything. To use another archive, set `MORPHEUS_KAFKA_URL` to its address, `MORPHEUS_KAFKA_TAR_DIR` to the folder inside it, and `MORPHEUS_KAFKA_SHA512` to its digest; without a digest the script stops.

   - Run all tests (this will skip over tests that require optional dependencies which are not installed):
      ```bash
      pytest --run_slow --run_kafka
      ```

   - Run all tests including those that require optional dependencies:
      ```bash
      pytest --fail_missing --run_slow --run_kafka
      ```

1. Run Morpheus
   ```bash
   morpheus run pipeline-nlp ...
   ```
   At this point, Morpheus can be fully used. Any changes to Python code will not require a rebuild. Changes to C++ code will require calling `./scripts/compile.sh`. Installing Morpheus is only required once per virtual environment.

### Quick Launch Kafka Cluster

Launching a full production Kafka cluster is outside the scope of this project; however, if a quick cluster is needed for testing or development, a single broker can be launched with Docker. The following commands outline that process. They use the image the Apache Kafka project publishes; refer to [its guide](https://github.com/apache/kafka/blob/3.9.2/docker/examples/README.md) for more in-depth information:

1. Name the image, in each terminal that launches a container from it:

   ```bash
   export KAFKA_IMAGE=apache/kafka:3.9.2@sha256:05b4616e0702ef2729327705d54ad6b50ea70b271c4b730fabd2320789fb7b02
   ```
   Docker goes by the digest, so this is the same image on every machine and on every day. It holds the same Kafka release that `ci/scripts/download_kafka.py` downloads for the tests.
2. Launch Kafka:

   ```bash
   docker run -d --rm --name morpheus-kafka -p 127.0.0.1:9092:9092 ${KAFKA_IMAGE}
   ```
   This is one broker, which needs no ZooKeeper. Morpheus reaches it with `--bootstrap_servers localhost:9092`; the value `auto` does not find it. The broker asks for no password, so it is published on `127.0.0.1` and not on every interface. Before Docker 28.0.0, other machines on the same network segment [could still reach such a port](https://docs.docker.com/engine/network/port-publishing/). The broker is ready when `docker logs morpheus-kafka` shows `Kafka Server started`.
3. Launch the Kafka shell
   1. To configure the cluster, you will need to launch a second container, which has the Kafka command line tools.
   2. You can do this with:
      ```bash
      # Change to the morpheus root to make it easier for mounting volumes
      cd ${MORPHEUS_ROOT}

      # Run the Kafka shell Docker container
      docker run --rm -it --network container:morpheus-kafka \
         -v $PWD:/workspace:ro -w /workspace ${KAFKA_IMAGE} /bin/bash
      ```
      Note the `-v $PWD:/workspace:ro`. This will make anything in your current directory available in `/workspace`, to read and not to change. The `--network container:morpheus-kafka` gives the shell the network of the broker, which is `localhost:9092` there too.
   3. Once the Kafka shell has been launched, you can begin configuring the cluster. All of the following commands require the argument `--bootstrap-server`. To simplify things, put the tools on the path and set the `BOOTSTRAP_SERVER` and `MY_TOPIC` variables:
      ```bash
      export PATH=$PATH:/opt/kafka/bin
      export BOOTSTRAP_SERVER=localhost:9092
      export MY_TOPIC="your-topic-here"
      ```
4. Create the topic

   ```bash
   # Create the topic
   kafka-topics.sh --bootstrap-server ${BOOTSTRAP_SERVER} --create --topic ${MY_TOPIC}

   # Change the number of partitions
   kafka-topics.sh --bootstrap-server ${BOOTSTRAP_SERVER} --alter --topic ${MY_TOPIC} --partitions 3

   # Refer to the topic info
   kafka-topics.sh --bootstrap-server ${BOOTSTRAP_SERVER} --describe --topic=${MY_TOPIC}
   ```
   **Note:** If you are using `to-kafka`, ensure your output topic is also created.

5. Generate input messages
   1. In order for Morpheus to read from Kafka, messages need to be published to the cluster. You can use the `kafka-console-producer.sh` script to load data:

      ```bash
      kafka-console-producer.sh --bootstrap-server ${BOOTSTRAP_SERVER} --topic ${MY_TOPIC} < ${FILE_TO_LOAD}
      ```

      **Note:** In order for this to work, your input file must be accessible from the current directory the Kafka shell was launched from.

   2. You can view the messages with:

      ```bash
      kafka-console-consumer.sh --bootstrap-server ${BOOTSTRAP_SERVER} --topic ${MY_TOPIC}
      ```

      **Note:** This will consume messages.
6. Stop Kafka. The topics are kept in the broker's container, which this removes:

   ```bash
   docker stop morpheus-kafka
   ```

### Troubleshooting the Build

Due to the large number of dependencies, it's common to run into build issues. The follow are some common issues, tips, and suggestions:

 - Issues with the build cache
   - To avoid rebuilding every compilation unit for all dependencies after each change, a fair amount of the build is cached. By default, the cache is located at `${MORPHEUS_ROOT}/.cache`. The cache contains both compiled object files, source repositories, ccache files, clangd files and even the cuDF build.
   - The entire cache folder can be deleted at any time and will be redownload/recreated on the next build
 - Message indicating that a package could not be fetched at a commit, or that a patch does not apply
   - The build takes the sources of RAPIDS-CMake, CCCL, MatX, pybind11 and RxCpp at one commit each, written in `CMakeLists.txt` and `cmake/dependencies_core.cmake`, applies the small patches some of them need, and keeps the result in `.cache/cpm/pinned/<package>-<version>-<key>`. A package that failed leaves nothing there, so running the configure step again is enough once the network is back. A patch that does not apply means the commit was moved without its patch.
 - Message indicating `CPM: <package> not found via find_package`
   - Every other package has to be installed, and the build downloads none of them: a release tag or a branch can be moved to other code, which would then run on your machine. Create the environment again from `conda/environments/`, or install the package it names. To let the build download what it does not find, from wherever the tag points that day, add `-DMORPHEUS_DOWNLOAD_UNPINNED=ON` to `CMAKE_CONFIGURE_EXTRA_ARGS`.
 - Building from your own copy of a package, or on a machine that cannot reach GitHub
   - Add `-DCPM_<package>_SOURCE=<folder>` to `CMAKE_CONFIGURE_EXTRA_ARGS`, with the name as it is written in `cmake/dependencies_core.cmake`, or `-DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE=<folder>` for RAPIDS-CMake. The folder is used as it is: no patch is applied to it.
 - Older build artifacts when performing an in-place build.
   - When built with `MORPHEUS_PYTHON_INPLACE_BUILD=ON` compiled libraries will be deployed in-place in the source tree, and older build artifacts exist in the source tree. Remove these with:
       ```bash
       find ./python -name "*.so" -delete
       find ./examples -name "*.so" -delete
       ```
 - Issues building documentation
   - Intermediate documentation build artifacts can cause errors for Sphinx. To remove these, run:
       ```bash
       rm -rf build/docs/ docs/source/_modules docs/source/_lib
       ```

Refer to the [troubleshooting guide](../extra_info/troubleshooting.md) for more information on common issues and how to resolve them.

## Licensing
Morpheus is licensed under the Apache v2.0 license. All new source files including CMake and other build scripts should contain the Apache v2.0 license header. Any edits to existing source code should update the date range of the copyright to the current year. The format for the license header is:

```
/*
 * SPDX-FileCopyrightText: Copyright (c) <year>, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 ```

### Third-party code
Third-party code included in the source tree (that is not pulled in as an external dependency) must be compatible with the Apache v2.0 license and should retain the original license along with a URL to the source. If this code is modified, it should contain both the Apache v2.0 license followed by the original license of the code and the URL to the original code.

Ex:
```
/**
 * SPDX-FileCopyrightText: Copyright (c) <year>, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//
// Original Source: https://github.com/org/other_project
//
// Original License:
// ...
```


---

## Attribution
Portions adopted from
* [https://github.com/pytorch/pytorch/blob/master/CONTRIBUTING.md](https://github.com/pytorch/pytorch/blob/master/CONTRIBUTING.md)
* [https://github.com/dask/dask/blob/master/docs/source/develop.rst](https://github.com/dask/dask/blob/master/docs/source/develop.rst)
