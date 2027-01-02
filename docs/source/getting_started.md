<!--
SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Getting Started with Morpheus

> **Note for this fork**: The pre-built containers and Conda packages this page describes come from the upstream project and do not
> hold this fork's stages. To go from a clone of this fork to a running pipeline and passing tests, with no GPU and
> nothing to build, follow [Getting Started with This Fork on a CPU](./fork_getting_started.md). For a GPU run, build
> the development container as below and run `ci/scripts/gpu_conformance.sh` inside it.

There are three ways to get started with Morpheus:
- [Using pre-built Docker containers](#using-pre-built-docker-containers)
- [Using the Morpheus Conda packages](#using-morpheus-conda-packages)
- [Building the Morpheus Docker container](#building-the-morpheus-container)
- [Building Morpheus from source](./developer_guide/contributing.md#building-from-source)

The [pre-built Docker containers](#using-pre-built-docker-containers) are the easiest way to get started with the latest release of Morpheus. Released versions of Morpheus containers can be found on [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/morpheus/collections/morpheus_).

More advanced users, or those who are interested in using the latest pre-release features, will need to [build the Morpheus container](#building-the-morpheus-container) or [build from source](./developer_guide/contributing.md#building-from-source).

## Requirements
- Volta architecture GPU or better
- [CUDA 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive)
- [Docker](https://docs.docker.com/get-docker/)
- [The NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installation)
- NVIDIA Driver >=525,<580 (currently Morpheus is not compatible with NVIDIA Driver versions 580+ due to a known issue with Numba refer to [#2305](https://github.com/nv-morpheus/Morpheus/issues/2305))

> **Note for Arm64/AArch64 users:**
>
> This is about upstream's pre-built containers. The container this fork builds is for `amd64` only.
>
> In testing, performance issues were observed running on Ubuntu 22.04 and switching to Ubuntu 24.04 resolved the issues. Arm64 users should consider upgrading to the latest release of their Linux distribution.
> In addition to this, Arm64 users should be aware that most but not all Morpheus pipelines are supported on Arm64. Refer to the [Known Issues](./extra_info/known_issues.md) document for more information.

> **Note about Docker:**
>
> The Morpheus documentation and examples assume that the [Manage Docker as a non-root user](https://docs.docker.com/engine/install/linux-postinstall/#manage-docker-as-a-non-root-user) post-installation step has been performed, allowing Docker commands to be executed by a non-root user. This is not strictly necessary as long as the current user has `sudo` privileges to execute Docker commands.

## Using Pre-Built Docker Containers
### Pull the Morpheus Image
1. Go to [https://catalog.ngc.nvidia.com/orgs/nvidia/teams/morpheus/containers/morpheus/tags](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/morpheus/containers/morpheus/tags)
1. Choose a version
1. Download the selected version, for example for `25.06`, the newest release on 2027-01-02. The sources of this fork carry the version 25.10, for which upstream has released no container:
    ```bash
    docker pull nvcr.io/nvidia/morpheus/morpheus:25.06-runtime@sha256:d0e62171420ee98d30ecd40958ecb08695f0a28e49c8cb2e3a478f70ee8325bf
    ```

> **Note about Morpheus versions:**
>
> Morpheus uses Calendar Versioning ([CalVer](https://calver.org/)). For each Morpheus release there will be an image tagged in the form of `YY.MM-runtime` this tag will always refer to the latest point release for that version. In addition to this there will also be at least one point release version tagged in the form of `vYY.MM.00-runtime` this will be the initial point release for that version (ex. `v25.06.00-runtime`). In the event of a major bug, we may release additional point releases (ex. `v25.02.03-runtime`), and the `YY.MM-runtime` tag will be updated to reference that point release.
>
> Users who want to ensure they are running with the latest bug fixes should use a release image tag (`YY.MM-runtime`). Users who need to deploy a specific version into production should use a point release image tag (`vYY.MM.00-runtime`).
>
> Either tag can be moved to another image. The digest after the `@` cannot, and Docker goes by it when it is there. To print the digest of another version, run `docker buildx imagetools inspect nvcr.io/nvidia/morpheus/morpheus:<tag>`.

### Starting the Morpheus Container
1. Ensure that [The NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installation) is installed.
1. Start the container downloaded from the previous section:
```bash
docker run --rm -ti --runtime=nvidia --gpus=all --net=host \
  nvcr.io/nvidia/morpheus/morpheus:25.06-runtime@sha256:d0e62171420ee98d30ecd40958ecb08695f0a28e49c8cb2e3a478f70ee8325bf bash
```

Note about some of the flags above:
| Flag | Description |
| ---- | ----------- |
| `--runtime=nvidia` | Choose the NVIDIA docker runtime. This enables access to the GPU inside the container. This flag isn't needed if the `nvidia` runtime is already set as the default runtime for Docker. |
| `--gpus=all` | Specify which GPUs the container has access to. Alternately, a specific GPU could be chosen with `--gpus=<gpu-id>` |
| `--net=host` | Gives the container the host system's network, so pipelines can reach services such as Kafka running elsewhere on the host; production deployments may opt for an explicit network configuration. |

Skip ahead to the [Models](#models) section.

## Using Morpheus Conda Packages
The Morpheus stages are available as libraries that are hosted on the [`nvidia`](https://anaconda.org/nvidia) Conda channel. The Morpheus Conda package this fork builds is
[`morpheus-core`](https://anaconda.org/nvidia/morpheus-core); upstream also publishes `morpheus-dfp`, whose source this fork removed.

For details on these libraries and how to use them, refer to the [Morpheus Conda Packages](./conda_packages.md) guide.

## Building the Morpheus Container
### Clone the Repository

```bash
MORPHEUS_ROOT=$(pwd)/morpheus
git clone https://github.com/kj299/Morpheus.git $MORPHEUS_ROOT
cd $MORPHEUS_ROOT
```

### Git LFS

The large model and data files in this repo are stored using [Git Large File Storage (LFS)](https://git-lfs.github.com/). Only those files which are strictly needed to run Morpheus are downloaded by default when the repository is cloned.

The `scripts/fetch_data.py` script can be used to fetch the Morpheus pre-trained models, and other files required for running the training/validation scripts and example pipelines.

If any data-related issues occur when running the pipeline, the script should be rerun outside the container.

Usage of the script is as follows:
```bash
scripts/fetch_data.py fetch <dataset> [<dataset>...]
```

At time of writing the defined datasets are:
* all - Meta-set includes all others
* datasets - Input files needed for many of the examples
* docs - Graphics needed for documentation
* examples - Data needed by scripts in the `examples` directory
* inventory - The model inventory under `models/inventory`: the SID model and its validation set
* models - Morpheus models (largest dataset)
* tests - Data used by unittests
* validation - Subset of the models dataset needed by some unittests

To download just the examples and the model inventory, which is what the release container build copies into the image and so needs fetched first:
```bash
scripts/fetch_data.py fetch examples inventory
```

To download the data needed for unittests:
```bash
scripts/fetch_data.py fetch tests validation
```

If `Git LFS` is not installed before cloning the repository, the `scripts/fetch_data.py` script will fail. If this is the case, follow the instructions for installing `Git LFS` from [here](https://git-lfs.github.com/), and then run the following command:
```bash
git lfs install
```

### Build the Container

To assist in building the Morpheus container, several scripts have been provided in the `./docker` directory. To build the "release" container, run the following:

```bash
./docker/build_container_release.sh
```

By default, this will create an image named `morpheus:${MORPHEUS_VERSION}-runtime-amd64`, where `${MORPHEUS_VERSION}` is the output of `ci/scripts/project_version.sh`: the nearest Git tag, or in a clone fetched without tags, the version `CMakeLists.txt` gives the project, `v25.10.00`. You can specify a different Docker image name and tag by passing the script the `DOCKER_IMAGE_NAME`, and `DOCKER_IMAGE_TAG` environment variables respectively.

The build compiles the `morpheus-core` Conda package from the checkout and installs it into the image, with the examples, the Splunk app and the model inventory the scoring stages read. Three things about it are specific to this fork:

- No step of an image build has a GPU. The package is therefore tested with a smoke test that needs none, `ci/conda/recipes/morpheus-core/morpheus_core_test.sh`, which runs a CPU pipeline over a committed sample. The test tiers run from a checkout; refer to [Contributing to This Fork](./developer_guide/fork_contributing.md).
- The package is compiled for every CUDA architecture RAPIDS supports. To compile for one card, set `CMAKE_CUDA_ARCHITECTURES` to its architecture, `89` for compute capability 8.9: `CMAKE_CUDA_ARCHITECTURES=89 ./docker/build_container_release.sh`.
- Only `amd64` images can be built, because the fork keeps `x86_64` environment files only.

To run the built "release" container, use the following:

```bash
./docker/run_container_release.sh
```

The `./docker/run_container_release.sh` script accepts the same `DOCKER_IMAGE_NAME`, and `DOCKER_IMAGE_TAG` environment variables that the `./docker/build_container_release.sh` script does. For example, to run version `v25.10.00` use the following:

```bash
DOCKER_IMAGE_TAG="v25.10.00-runtime-amd64" ./docker/run_container_release.sh
```

In the container the repository's files are under `/workspace`, and `MORPHEUS_REPOSITORY` is set to that directory so that the compositions find the saved searches and the models wherever a command is run from.

## Models

The two shipped models this fork's stages score with, the ABP flow classifier and the SID payload classifier, run on
the CPU inside the pipeline; no inference server is involved. They are in `models/inventory`, with the digest and
settings of each file; refer to the [model inventory](https://github.com/kj299/Morpheus/blob/main/models/inventory/README.md). The SID model and its
validation set are stored in Git LFS:
```bash
git lfs pull --exclude="" --include="models/inventory/**"
```

## Running Morpheus

To run Morpheus, users will need to choose from the Morpheus Command Line Interface (CLI) or Python interface. Which interface to use depends on the user's needs, amount of customization, and operating environment. More information on each interface can be found below.

For full example pipelines using both the Python API and command line interface, refer to the [Morpheus Examples](./examples.md).

### Morpheus Python Interface

The Morpheus Python interface allows users to configure their pipelines using a Python script file. This is ideal for users who are working in a Jupyter Notebook, and users who need complex initialization logic. Documentation on using both the Morpheus Python and C++ APIs can be found in the [Morpheus Developer Guide](./developer_guide/guides.md).

### Morpheus Command Line Interface (CLI)

The CLI allows users to completely configure a Morpheus pipeline directly from a terminal. This is ideal for users configuring a pipeline in Kubernetes. The Morpheus CLI can be invoked using the `morpheus` command and is capable of running linear pipelines as well as additional tools. Instructions for using the CLI can be queried directly in the terminal using `morpheus --help`:

```bash
$ morpheus --help
Usage: morpheus [OPTIONS] COMMAND [ARGS]...

Options:
  --debug / --no-debug            [default: no-debug]
  --log_level [CRITICAL|FATAL|ERROR|WARN|WARNING|INFO|DEBUG]
                                  Specify the logging level to use.  [default:
                                  WARNING]
  --log_config_file FILE          Config file to use to configure logging. Use
                                  only for advanced situations. Can accept
                                  both JSON and ini style configurations
  --plugin TEXT                   Adds a Morpheus CLI plugin. Can either be a
                                  module name or path to a python module
  --version                       Show the version and exit.
  --help                          Show this message and exit.

Commands:
  run    Run one of the available pipelines
  tools  Run a utility tool
```

Each command in the CLI has its own help information. Use `morpheus [command] [...sub-command] --help` to get instructions for each command and sub-command. For example:

```bash
$ morpheus run pipeline-nlp tc7-sid-score --help
Configuring Pipeline via CLI
Usage: morpheus run pipeline-nlp tc7-sid-score [OPTIONS]

  Stateless, so it may run at any concurrency.

Options:
  --inventory_path TEXT  The model inventory document,
                         `models/inventory/inventory.json` in a checkout of
                         this repository.  [required]
  --text_column TEXT     Column holding the text to score.  [default: body]
  --model_name TEXT      The inventory entry to score with.  [default: sid-
                         minibert-20230424]
  --help                 Show this message and exit.
```

Several examples on using the Morpheus CLI can be found in the [Basic Usage](./basics/overview.rst) guide along with the other [Morpheus Examples](./examples.md).

#### CLI Stage Configuration

When configuring a pipeline via the CLI, you start with the command `morpheus run pipeline` and then list the stages in order from start to finish. The order that the commands are placed in will be the order that data flows from start to end. The output of each stage will be linked to the input of the next. For example, to build a simple pipeline that reads from Kafka, deserializes messages, serializes them, and then writes to a file, use the following:

```bash
morpheus --log_level=INFO run pipeline-nlp from-kafka --bootstrap_servers localhost:9092 --input_topic test_pcap deserialize serialize to-file --filename .tmp/temp_out.json --overwrite
```

The output should contain lines similar to:
```
====Building Segment: linear_segment_0====
Added source: <from-kafka-0; KafkaSourceStage(bootstrap_servers=localhost:9092, input_topic=('test_pcap',), group_id=morpheus, client_id=None, poll_interval=10millis, disable_commit=False, disable_pre_filtering=False, auto_offset_reset=AutoOffsetReset.LATEST, stop_after=0, async_commits=True)>
  └─> morpheus.MessageMeta
Added stage: <deserialize-1; DeserializeStage(ensure_sliceable_index=True)>
  └─ morpheus.MessageMeta -> morpheus.ControlMessage
Added stage: <serialize-2; SerializeStage(include=(), exclude=('^ID$', '^_ts_'), fixed_columns=True)>
  └─ morpheus.ControlMessage -> morpheus.MessageMeta
Added stage: <to-file-3; WriteToFileStage(filename=.tmp/temp_out.json, overwrite=True, file_type=FileTypes.Auto, include_index_col=True, flush=False)>
  └─ morpheus.MessageMeta -> morpheus.MessageMeta
====Building Segment Complete!====
====Pipeline Started====
```

This is important because when the log level is set to `INFO` and above, it shows you the order of the stages and the output type of each one. Since some stages cannot accept all types of inputs, Morpheus will report an error if you have configured your pipeline incorrectly. For example, if we run the same command as above but forget the `serialize` stage, Morpheus should output an error similar to:

```bash
$ morpheus run pipeline-nlp from-kafka --bootstrap_servers localhost:9092 --input_topic test_pcap deserialize to-file --filename .tmp/temp_out.json --overwrite
Configuring Pipeline via CLI
Starting pipeline via CLI... Ctrl+C to Quit
E20221214 14:53:17.425515 452045 controller.cpp:62] exception caught while performing update - this is fatal - issuing kill
E20221214 14:53:17.425714 452045 context.cpp:125] rank: 0; size: 1; tid: 140065439217216; fid: 0x7f6144041000: set_exception issued; issuing kill to current runnable. Exception msg: RuntimeError: The to-file stage cannot handle input of <class 'morpheus.messages.ControlMessage'>. Accepted input types: (<class 'morpheus.messages.message_meta.MessageMeta'>,)
```

This indicates that the `to-file` stage cannot accept the input type of `morpheus.messages.ControlMessage`. This is because the `to-file` stage does not know how to write that class to a file; it only knows how to write messages of type `morpheus.messages.message_meta.MessageMeta`. To ensure you have a valid pipeline, examine the `Accepted input types: (<class 'morpheus.messages.message_meta.MessageMeta'>,)` portion of the error message. This indicates you need a stage that converts from the output type of the `deserialize` stage, `morpheus.messages.ControlMessage`, to `morpheus.messages.message_meta.MessageMeta`, which is exactly what the `serialize` stage does.

#### Pipeline Stages

The CLI allows for an easy way to query the available stages for each pipeline type. Refer to [Morpheus Stages](./stages/morpheus_stages.md) for more extensive documentation of the stages included in Morpheus.

> **Note**: While most stages are available from the CLI, a small subset of stages, and configuration options for stages are unavailable from the CLI and can only be used via the Python API.

```
$ morpheus run pipeline-nlp --help
Usage: morpheus run pipeline-nlp [OPTIONS] COMMAND1 [ARGS]... [COMMAND2 [ARGS]...]...

<Help Paragraph Omitted>

Commands:
  buffer        (Deprecated) Buffer results.
  delay         (Deprecated) Delay results for a certain duration.
  deserialize   Messages are logically partitioned based on the pipeline config's `pipeline_batch_size` parameter.
  dropna        Drop null data entries from a DataFrame.
  from-file     Load messages from a file.
  from-kafka    Load messages from a Kafka cluster.
  gen-viz       (Deprecated) Write out visualization DataFrames.
  mlflow-drift  Report model drift statistics to ML Flow.
  monitor       Display throughput numbers at a specific point in the pipeline.
  serialize     Includes & excludes columns from messages.
  to-file       Write all messages to a file.
  to-kafka      Write all messages to a Kafka cluster.
  trigger       Buffer data until the previous stage has completed.
  validate      Validate pipeline output for testing.
```

And for the FIL pipeline:
```
$ morpheus run pipeline-fil --help
Usage: morpheus run pipeline-fil [OPTIONS] COMMAND1 [ARGS]... [COMMAND2 [ARGS]...]...

<Help Paragraph Omitted>

Commands:
  buffer          (Deprecated) Buffer results.
  delay           (Deprecated) Delay results for a certain duration.
  deserialize     Messages are logically partitioned based on the pipeline config's `pipeline_batch_size` parameter.
  dropna          Drop null data entries from a DataFrame.
  from-file       Load messages from a file.
  from-kafka      Load messages from a Kafka cluster.
  mlflow-drift    Report model drift statistics to ML Flow.
  monitor         Display throughput numbers at a specific point in the pipeline.
  serialize       Includes & excludes columns from messages.
  to-file         Write all messages to a file.
  to-kafka        Write all messages to a Kafka cluster.
  trigger         Buffer data until the previous stage has completed.
  validate        Validate pipeline output for testing.
```

> **Note**: The available commands for different types of pipelines are not the same. This means that the same stage may have different options when used in different pipelines. Check the CLI help for the most up-to-date information during development.

## Next Steps
* [Morpheus Examples](./examples.md) - Example pipelines using both the Python API and command line interface
* [Models](./models_and_datasets.md) - The models the fork's stages score with, and how each score is pinned to its model
* [Morpheus Developer Guide](./developer_guide/guides.md) - Documentation on using the Morpheus Python & C++ APIs
