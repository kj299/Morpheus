<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Repository Audit: Every File Against the Objective

This document records an audit of every tracked file in the repository, taken on 2026-10-23 at the commit that
regenerated the real-format fixtures (7cd4bb7e). Each file was asked two questions: **what is its purpose**, and
**why is it here**. Each then got one verdict on whether it serves the future of the objective the
[README](https://github.com/kj299/Morpheus/blob/main/README.md) states: behavioral analytics across all seven OSI layers, feeding a SIEM, with output
a detection engineer can reproduce and defend months later.

The answer for most of the repository is that it was never there for this objective. The fork diverged from upstream
Morpheus at commit c6a3b56d (2026-05-06) and inherited every upstream use case with it: language models and
retrieval, DOCA packet capture, ransomware, phishing, fraud graphs, log parsing, the Triton inference path and the
organization automation that builds and ships them. The fork's own work sits on a thin, well-defined slice of that
inheritance. This audit names the slice, marks the rest for removal, and lists the edits the removal forces on what
stays.

Nothing is deleted by this change. The removals are marked, in a manifest a test holds against the tree, and carried
out in later changes the repository owner approves one ruling at a time.

## Method

### Inventory and classification

The inventory is `git ls-files`: 2,407 files. Each was classified against the fork point:

- **`fork_added`**: 436 files the fork added.
- **`fork_modified`**: 18 upstream files the fork changed.
- **`upstream`**: the rest, untouched since c6a3b56d.

A static import closure over the fork's Python code found the 94 upstream modules the fork reaches directly or
transitively. That closure is a hint, not a proof: it misses dynamic imports, command-line registration and C++, so
every reader was told to look for a dependent by name before calling anything unused.

### Two passes, sixty readers

**Pass 1** split the inventory into 36 partitions. One reader per partition read every file in it: text files under
200 KB whole, larger text files by their head, tail and line count, binary files by type, size and every reference
to their name. Each reader wrote one record per file with its purpose, why it is here, a verdict, the reason, the
change it calls for, what depends on it, and anything the objective needs that the file's area does not provide.

Where readers in different partitions answered the same question differently, the conflict was settled once, as a
ruling, before pass 2 began. The rulings are below.

**Pass 2** split the inventory differently, into 24 partitions, so that no file had the same reader twice and every
cross-partition dependency had a second chance to be seen. Each reader re-read every file against its pass-1 record
and the rulings, and either agreed or recorded the disagreement with its evidence. Pass 2 changed 165 verdicts. The
final verdict is pass 2's, with one reconciliation: ruling D10 makes all thirteen corpus pipeline modules `update`,
and six of them still read `keep`.

### Verdicts

- **`keep`**: serves the objective and is current.
- **`update`**: serves the objective but is stale, wrong, duplicated or misplaced; the record says exactly what to
  change.
- **`keep-dependency`**: upstream code, build, packaging or test scaffolding that the fork's pipelines, command line,
  tests, documentation build or CI need, directly or transitively, on the CPU or the GPU. The record names the
  dependent.
- **`remove`**: not suitable for the future of the objective, and nothing on the objective's path uses it, or a
  fork file that something newer superseded.

A kept file that a removal forces to change is `update`, never `keep-dependency`, so the removal and its edits land
together.

## Result

The manifest is `ci/artifacts/repository_audit_manifest.csv`: one row per tracked file with its class, both passes'
verdicts, the final verdict, purpose, why it is here, reason, action, dependents and needs. Its `bytes` column is the
size when the row was last written, not today's. The files marked for
removal are listed one per line in `ci/artifacts/repository_audit_removals.txt`. Both cover all 1,207 tracked files:
the 2,407 the passes read, the five this audit adds (the two manifests, this guide, its test and the shared
corpus pipeline helper) and the seven the repository research pass of 2026-10-24 added (the Entra ID sign-in fixture, the host segment's runner and its five input samples)
and the sixteen ruling D2 added (four model inventory files, six modules and their six tests) and the two plan
section 3.1 added (the identity anchor module and its test) and the five section 3.2 added (the network
context stage, its test, the two samples it produces and the search-head run over them) and the one section 3.3 added
(the search-head run it superseded, kept as history) and the one section 3.4 added (the test that
sends every composed pipeline's output through `CompareDataFrameStage`) and the four section 3.6 added (the
threshold module, its test, the threshold registry and the derivation tool) and the one section 3.7 added (the
search-head run it superseded, kept as history) and the one section 4.1 added (the run before it, kept as
history too) and the two section 4.2 added (the reference data module and its test) and the two section 4.3
added (the telemetry base class and its test) and the four section 4.4 added (the partition merge stage, its test,
the Kafka source's broker-free test and the recorded-topic helper) and the thirty-nine section 4.5 added (twenty-three
modules of `morpheus.compositions`, fifteen of the corpora beside the examples and the test that holds the two
apart) and the fifteen section 4.5b added (the estate context module and its test, the CMDB's corpus and the twelve
context files beside the segments' samples) and the seven section 4.6a added (the `.conf` reader, the golden driver,
the harnesses' golden helpers and its test, the stage tests' frame helpers and shared samples, and the corpora's
record helpers) and the two section 4.6b added (the number-word reader and the test that holds the counts) and the one section 4.7a added (the search-head
run it superseded, kept as history) and the seven section 4.7b added (six fixture files for the layer 1, 2 and 5
classes and the search-head run it superseded) and the twelve section 4.7c added (eleven fixture files for the last
eight classes and the search-head run it superseded) and the five section 4.8a added (the GPU verdict report, the
throughput benchmark, their tests and the throughput baseline) and the three section 4.8b added (the lock's
generator, the environment request it solves and their test) and the seven section 4.8c added (the fork's
getting-started page and contributor guide, the documentation environment's request, lock and pip pins, and the
documentation and lint scripts) and the five section 4.8d added (the C++ build script, the C++ test runner and its
test, and the build environment's request and lock) and the one the GPU run of 2026-11-19 added (its
conformance artifact) and the one the GPU model run of 2026-11-20 added (its artifact) and the three the audit
refactors of 2026-11-21 added (the sum window, its test and the harnesses' saved search reader) and the two the
container work of the same day added (the version script and the test of the container build's inputs) and the
thirty-four the agentic AI hunting work of 2026-11-24 added (four Claude Code skills and two references, the
project's MCP configuration, the hunting engine with its command line, MCP server, fixtures and SIEM queries, and
its two tests) and the two the pipeline stage of 2026-11-25 added (`AgenticHuntStage` and its test, the
engine moving into the package with it) and the six the retrospective of 2026-11-28 added (the command reader and
the command analysis, the two labelled corpus files, their test and the retrospective itself) and the one AAH-002's followed-content
check of 2026-11-29 added (its labelled chain sessions) and the one the MCP surfaces item of 2026-12-04 added
(the MCP audit's labelled corpus) and the one the persistence names of 2026-12-10 added (an attack tool's own
persistence commands, each with what AAH-004 names it) and the one the Git remote work of 2026-12-12 added (two
sessions in which a repository is copied to another server) and the one the behavior list of 2026-12-16 added (the
detection skill's reference to the downloadable list), less
the 1,525 files removed since: three under ruling D5, and 224 in the language-model part of D1, 48 in its DOCA part and 384 in its
security-examples part, all on 2026-10-24, and, on 2026-10-25, 96 in its digital fingerprinting part, 120 under
ruling D7, 331 under ruling D2, 59 under ruling D6 and 132 under ruling D4, and the thirteen golden drivers section
4.6a replaced with one, and 37 in the audit backlog of 2026-11-20: the upstream model material, data, environment
files and pages the rulings had left, and the two aarch64 requirement lists that went with the aarch64 environments, and on the same day the 51 left
after them: the upstream package code no ruling kept a reader for, its tests and fixtures, and two helper modules
whose only readers the D4 removals had taken, and, in the audit refactors of 2026-11-21, the two `host_frame.py`
modules that `column_assign.to_host_frame` replaced, and on the same day the nineteen files of `morpheus_dfp` that
D4 had kept, once the reuse evidence read the package from upstream history, and, on 2026-12-22, six files whose last
readers the D4 removals and the audit backlog had taken: `morpheus.utils.downloader` and the five data files of the
`dfencoder` distributed training test. Files added after 2026-12-16 are not itemized here: the manifest names each
one, and the total above counts them.

| Verdict | Files |
| --- | --- |
| `keep-dependency` | 451 |
| `keep` | 612 |
| `update` | 144 |

The audit marked 1,476 files for removal. 1,467 are upstream code the fork never touched, six are upstream
organization workflows the fork modified, and three were its own: `TC1FeatureStage`, its utility module and
its test, which `TC1ChangeStage` superseded. Those three are gone (D5, below), and so are the 224 files of the language-model part of D1, the 48 of its DOCA part, the
384 of its security-examples part and the 96 of its digital fingerprinting part, the 120 of D7, the 327 of D2, the 59 of
D6 and the 130 of D4. D2 kept one file the audit had marked, the SID validation set, which moved with the model. That
left 84 marked, and the audit backlog of 2026-11-20 removed them with the edits their rows named, so none is marked
now and the removal list is empty.

Between the passes, the second readers moved files in both directions:

| Pass 1 | Pass 2 | Files |
| --- | --- | --- |
| `keep` | `update` | 49 |
| `keep-dependency` | `remove` | 40 |
| `remove` | `keep-dependency` | 28 |
| `keep-dependency` | `update` | 24 |
| `keep` | `keep-dependency` | 7 |
| `update` | `remove` | 6 |
| `remove` | `update` | 5 |
| `update` | `keep-dependency` | 4 |
| `keep-dependency` | `keep` | 1 |
| `keep` | `remove` | 1 |

The largest single movement, `keep` to `update`, is the second readers finding stale counts, stale docstrings and
duplicated helpers in files the first readers had accepted. The movement out of `remove` is upstream test scaffolding
and fixtures whose dependent the first reader had not found: the HTTP server test behind the kept HTTP stages, the
fixture `test_file_source_stage_pipe` reads, the example data guide 1 runs on.

## The Rulings

Each ruling settles a question at least two readers answered differently, and each follows from the objective and
from evidence a reader recorded.

**D1. Upstream use cases go, with every edit their removal forces.** Language models and retrieval
(`python/morpheus_llm`, `examples/llm`, `tests/morpheus_llm`, the Milvus and `kinetica` fixtures), DOCA, ransomware and
AppShield, phishing, SID visualization, graph fraud detection, data loss prevention, log parsing, root cause, ABP
`nvsmi`, the upstream digital fingerprinting production example, the RabbitMQ and C++ developer guide examples, and
the `external/morpheus-visualizations` submodule. The edits that go with them are recorded on the kept files they
touch: CMake options, the documentation build, `conf.py`, `py_api.rst`, the stages page, the examples indexes,
`dependencies.yaml`, `.gitattributes`, `.gitmodules`, `tests/conftest.py` fixtures and the `_lib` bindings.

**D2. The Triton inference path goes; the two rules that need a model get a new approach.** R-B-L4-001 (the ABP
packet-capture booster) and R-B-L7-003 (the SID model) are the only design rules that need inference. The upstream
path cannot meet the objective: `TritonInferenceStage` resolves a model by name with no digest, dynamic batching
makes a score depend on what else was in the batch, `InferenceStage` imports cuDF so there is no CPU path, and CI can
run none of it. The inference stages, preprocessing, inference and response memories, add-scores,
add-classifications, filter-detections, their C++ and bindings, the mock Triton server, the Triton model repository
and the model containers all go. The two model artifacts the rules name are kept and moved, as `update`, into a fork
model inventory with a recorded digest and provenance: the ABP booster and its configuration, and the SID model with
its vocabulary, hash and labels.

**D3. The generic runtime stays, with its upstream tests.** The pipeline runtime, messages, configuration, the
command-line framework, and the source, sink and transform stages a deployment composes: file, in-memory, Kafka and
HTTP sources; monitor, serialize, deserialize, router, trigger, validation, write-to-file, write-to-Kafka and HTTP
sinks; linear and multi-processing stages. Elasticsearch stays as the design guide's fourth sink option. Stages that
exist only for a removed use case go with it.

**D4. Upstream DFP pieces stay as evidence, for now.** `examples/upstream_reuse` and its test import six
`morpheus_dfp` stages, three of its utilities, `MLFlowDriftStage`, `TimeSeriesStage`, the Azure, Duo and CloudTrail
sources and the MLflow writer controller. They are the measured evidence behind the guide's decision not to reuse
them, so they and the package files that build them are `keep-dependency`. The rest of `morpheus_dfp` and
`tests/morpheus_dfp` go. On 2026-11-21 the kept part went too: the runner now extracts `python/morpheus_dfp` from
upstream commit c6a3b56d with `git archive`, the test reads its two source checks from that commit with `git show`,
and the nineteen package files, the build option, the requirements file and the documentation target went with it.

**D5. The fork's superseded stage goes.** `TC1FeatureStage` and its utility module, with their test, command-line
entry, liveness entry, the comparison in the `TC1ChangeStage` test, the stages page line, the guide's citations and the
CPU tier line.

**D6. Upstream CI and organization automation go; the fork's CI stays.** CODEOWNERS, the bots, project automation,
`ci_pipe.yml`, `pr.yaml`, `ci/scripts/github`, `ci/release`, `ci/runner`, `ci/docker`, the Conda recipes other than
`morpheus-core`, and the upstream development container (`.devcontainer`), whose Triton and Kafka helpers serve the
removed paths. The C++ lint configuration stays because the core library stays.

**D7. Upstream documentation stays where it documents the kept framework.** The architecture and CPU-only pages,
developer guide 1 and its example, guide 9, the stages page, the API reference and the Sphinx build. Guides 2 to 8
and 10, the module and loader pages and the stubs of removed examples go, after guide 6's input schema narrative and
guide 2's constructor section move into the fork's documentation.

**D8. A stale fork file is `update`, never `remove`, unless something superseded it.** That covers stale counts and
docstrings, duplicated helpers, hand-kept lists a test could derive, and deployable modules that live in the test
tree.

**D9. Citations of removed upstream files become permalinks** at upstream commit c6a3b56d, so the provenance outlives
the file.

**D10. Settled in pass 2.** Filter-detections goes with D2, and guide 11's emit step points at `SiemWireStage`
instead. The data-loader stack goes. The SID labels move with the model. All thirteen corpus pipeline modules are
`update`, for one shared helper.

## Folder Structure

The tree today is the upstream tree, with the fork's work threaded through it. After the removals it becomes a
small framework with one application on top, and the structure should say so.

| Area | Files | Today | After the removals |
| --- | --- | --- | --- |
| `python/morpheus/morpheus/stages/telemetry`, `stages/lineage`, `utils` | 133 | The fork's stages and their trackers, mixed into the upstream package. | Unchanged in place: they are the product. The trackers that live inside stage files move to `utils`, so every tracker is one module with one test. |
| `python/morpheus/morpheus/_lib` | 196 | The upstream C++ core: messages, sources, the inference stack, DOCA, loaders. | The messages, I/O and the sources and sinks D3 keeps. 89 files go. |
| `python/morpheus_llm`, `python/morpheus_dfp` | 134 | Two upstream packages. | `morpheus_llm` goes. `morpheus_dfp` shrank to the D4 evidence and went on 2026-11-21, its source read from upstream history since. |
| `examples` | 641 | Fourteen upstream examples, five fork examples and the upstream shared data. | The five fork examples, guide 1's example and the data it reads. 507 files go. |
| `tests/morpheus/determinism` | 78 | Corpus builders, composed pipelines, harnesses, golden files, and three deployable modules. | Corpora and harnesses only. The compositions, sharding, resumable pipeline and host-frame helper move into the package. |
| `tests` (rest) | 585 | The upstream tests for every use case, the mock Triton server and its payloads. | The fork's stage and utility tests and the D3 runtime tests, every one in a CI tier. 368 files go. |
| `models` | 169 | The upstream model zoo, training scripts and datasets. | The Public Suffix List and what `upstream_reuse` reads. The two D2 models move to a fork model inventory. |
| `docs/source` | 108 | The upstream site with guides 11, 12 and this one added. | The kept framework pages and the fork's guides, built and checked in CI. |
| `ci`, `.github`, `conda`, `docker`, `.devcontainer`, `scripts` | 135 | The upstream release and organization automation beside the fork's CPU tiers. | The fork's CI, its lock file and overlay, the development image and the core recipe. |

Two structural needs come out of the folder view rather than any single file. Deployable code lives in the test
tree, so a deployment imports from `tests/`; and the examples import corpus modules from `tests/` through a path
insertion. Both are plan items below.

## Carrying Out the Removals

The removals land as one change per ruling, in this order, each with the `update` edits its records name:

1. **D5**, the smallest and entirely the fork's own. Done on 2026-10-24: three files removed, and the command line,
   CPU tier list, liveness registry, `TC1ChangeStage` and its test, the stages page, guides 11 and 12 and the stage
   counts edited with them.
2. **D1**, use case by use case. The language-model and retrieval part went first, on 2026-10-24: `morpheus_llm`, its
   examples, tests, fixtures, Conda recipe and CMake module, the RSS and `ArxivSource` stages that served it, the
   namespace migration script, and the LLM-only dependencies (regenerated with the pinned dependency file generator).
   The build options, documentation build, command line, test configuration, stages page and guide 11's citations were
   edited with it. DOCA went second, the same day: the GPUNetIO source and convert stages, their C++ and CUDA sources,
   `RawPacketMessage`, the DOCA and DPDK CMake modules, the example and its page, the optional-dependency installer, the
   `MORPHEUS_SUPPORT_DOCA` build option through the Docker, Conda and compile scripts, and the three dependencies only
   DOCA needed. Guide 11 cites the removed sources by permalink and states the layer 4 per-packet source as new work.
   The security examples went third, the same day: ransomware with `AppShieldSourceStage` and the AppShield data, graph
   fraud detection, data loss prevention with its GLiNER model and licence, log parsing, root cause, SID visualization
   and the ABP `nvsmi` example, with their models, training and validation scripts, datasets, Triton entries, tests and
   documentation stubs. Two pieces of that list wait for the ruling that owns their dependents: phishing, whose example
   guide 2 includes (D7) and whose tests and Triton mocks go with D2; and the ABP `nvsmi` model and its Triton entry,
   which the D2 Triton tests load. The upstream digital fingerprinting examples went fourth, on 2026-10-25: the
   production, demo and visualization examples and the `external/morpheus-visualizations` submodule, with their
   `.gitattributes`, `.gitignore` and `.gitmodules` entries, the `dfp_example` environment and its container dependency
   group, the `conf.py` path, the workspace analysis path, the release script's steps for them, the troubleshooting
   page's MLflow section and guide 1's Loki example. Guides 5 and 10, which describe that example, went with D7;
   `tests/morpheus_dfp` (D4) and `tests/benchmarks` (D1 and D2), which still name its paths, go with their rulings; and
   `fetch_example_data.py` waited for the dataset README that linked it; it went with the backlog of 2026-11-20 once no
   README linked it. The remaining examples follow.
3. **D2**, after the fork model inventory exists to receive the two models. Done on 2026-10-25. `models/inventory`
   holds both with each file's sha256, the settings the model was trained under and its upstream path and digest:
   the ABP booster converted from XGBoost's legacy binary format, which XGBoost 3 cannot read, to JSON with a
   220-row check that the conversion changed no margin, and the SID model as ONNX with its vocabulary, GPU hash
   table and labels. `TC4AbpScoreStage` and `TC7SidScoreStage` score them on the CPU, through XGBoost and through
   ONNX Runtime behind a WordPiece tokenizer that gives Hugging Face's ids, and both run in the CPU tiers; the lock
   file gains `xgboost` and `onnxruntime`, and the CPU workflow fetches the inventory's LFS objects. Then 327 files
   marked for removal went: the inference, preprocessing, add-scores, add-classifications and filter-detections
   stages with their messages, memories, C++ sources, bindings and tests, the mock Triton server and its payloads,
   the Triton model repository, the model containers and MLflow plugin, the benchmarks, the ABP packet-capture and
   NLP SI examples, the validation harness under `scripts/validation`, the kitchen-sink figure and the test data only
   the removed C++ tests read. Four rows not marked for removal went with them, each replaced or orphaned by the
   change: the ABP booster's original `.bst` and its Triton configuration, both superseded by the converted model,
   whose inventory record carries their digests; the SID model's PyTorch file, the same model the ONNX file is;
   and `FilterDetectionsController`, whose only users were the filter-detections stage and module (D10). The SID
   validation set, marked for removal, moved with the model instead, as its second reader proposed, because it is
   what the SID scorer's test holds the model to. The command line, the stages page, the CLI and getting-started
   pages, the models pages, the workspace file, `dependencies.yaml` and the generated environments, the release
   script, guide 11's model rules and guide 12's G48 were edited with it. `morpheus_dfp`'s inference pipe module, marked
   for removal under D4, loaded the filter-detections module and no longer imports; nothing kept imports it. The model-utils environment, the
   phishing and ABP `nvsmi` models, and their training and validation scripts were held back for D2's tests and are
   no longer: they go with D1's remainder.
4. **D7**, then **D6**. D7 went on 2026-10-25, ahead of D2 and D6 because nothing either of them needs is in it: guides
   2 to 8 and 10 with their images, the module and loader reference pages, and the developer-guide examples the guides
   include, which D1 had held back for them (phishing, RabbitMQ in Python and C++, the simple C++ stage and the Python
   modules), with their tests and `examples/CMakeLists.txt`. Guide 2's constructor and needed-columns section moved into
   guide 1 and guide 6's schema reference into guide 11 first. The documentation indexes, the `MORPHEUS_BUILD_EXAMPLES`
   option, the release and CMake CI scripts, the CPU-only page's example list, the pass-through test of the C++ example
   and the C++ test that quoted guide 3 were edited with it. The phishing tests and Triton mocks that are not the
   example's own still go with D2.

   D6 went on 2026-10-25, after D2: 59 files. They were CODEOWNERS for GitHub and GitLab, the
   ops and copy-PR bots, the project automation workflows, `ci_pipe.yml`, `pr.yaml` and the label workflow, and the
   CI scripts under `ci/scripts/github` with the local CI runner, its bootstrap, the style and version checks,
   `ci/runner` and `ci/docker`. Also `ci/release` with `update-version.sh`, the Conda recipes other than
   `morpheus-core` (`morpheus`, `morpheus-dfp`, `python-dbg`) with the debug-Python installer and the local channel,
   `docker/build_conda_packages.sh`, and the upstream development container (`.devcontainer`) with its documentation
   page. The fork's CI (`fork-cpu.yaml`, `gpu_conformance.sh`, `ci/scripts/cpu_env`), the `morpheus-core` recipe and
   the C++ lint scripts stay. Edited with it:
   - **`docker/Dockerfile`:** loses the debug-Python stage and the stage that built the removed `morpheus` package.
     Its documentation and runtime stages install `morpheus-core` from the stage that builds it.
   - **`run_conda_build.sh`:** gains the `morpheus-core` target that stage had always asked for and never had.
   - **`dependencies.yaml`:** its comments name the `morpheus-core` recipe.
   - **`contributing.md`:** loses the debug-Python and local CI sections.
   - **Devcontainer pages:** the example environment tables and the devcontainer known issue go with it.

   Three pieces D2 should have taken went too: the install of the Triton mock server in `docker/Dockerfile`, the Triton models
   container pull in the examples page, and the step in `contributing.md` that started the models container.
5. **D4**'s remainder, after the evidence is cited by permalink. Done on 2026-10-25: 132 files. The 76 rows that name
   D4 were not a cut that leaves the tree whole on their own, so they went with every other `remove` row that would
   otherwise have kept a reference to them:
   - **The rest of `morpheus_dfp` and `tests/morpheus_dfp`:** the modules, the file batcher, file-to-frame,
     preprocessing, visualization and S3 stages, and the utilities no evidence stage imports.
   - **The data-loader stack D10 names:** the C++ loaders, their registry, the `DataLoaderModule` and the
     `morpheus._lib.modules` binding with their C++ tests, the Python loaders, and the `DataLoaderRegistry` binding in
     `morpheus._lib.messages`.
   - **The module-based utilities only module pipelines used:** the file batcher, file-to-frame, control-message,
     monitor, serialize, write and MLflow writer modules, `MultiPortModulesStage`, and their tests.
   - **The DFP datasets and models no evidence reads:** the training and validation splits other than the three
     samples `examples/upstream_reuse` records, the two pickled models, and the column lists.

   Two `keep-dependency` rows went with them, `utils/loader_utils.py` and `utils/loader_ids.py`, whose only users
   were the loaders. What `examples/upstream_reuse` imports stayed until 2026-11-21, when the evidence began to read the package from
   upstream history: the six DFP stages,
   three utilities, `MLFlowDriftStage`, `TimeSeriesStage`, the Azure, Duo and CloudTrail sources and the MLflow
   writer controller. The core library's build list, the common and messages bindings, the C++ test helper and its
   CMake, `morpheus.modules` (down to the deserialize module `DeserializeStage` loads), `module_ids.py`, the stages
   page and the models README were edited with it. Guide 11 cites the removed DFP and loader files by permalink.

For each, the paths come from the removal list, selected by the ruling's directories, and the edits from the
`action` column of the rows that name the ruling. For the language-model part of D1, for example:

```bash
grep -E '^(python/morpheus_llm|examples/llm|tests/morpheus_llm)/' ci/artifacts/repository_audit_removals.txt \
    | git rm --pathspec-from-file=-
```

The audit test then fails until the manifest rows of the removed files are dropped and the guide's counts restated,
which is the point: the manifest describes the tree it sits in, not the tree it used to.

## Defects the Audit Found

Reading every file for purpose turned up defects that no test had caught. These three were reproduced, fixed and
given tests in this change:

- **`SiemWireStage` let a record with no event time through when composed in a pipeline.** The stage declared its
  time columns as needed columns, so the segment's source preallocated an absent anchor as an empty string, and the
  stage's presence check passed it. The SIEM then stamps such a record at index time, the quietest failure the stage
  exists to prevent. Calling the stage directly raised, which is what every test did. The stage no longer declares
  them, and a test now composes it behind a source.
- **`pseudonymize` raised on the missing marker of a pandas extension column, and gave one identifier two pseudonyms.**
  `pandas.NA` compared with itself raises, and a `string` or `Int64` column hands it out. An integer
  identifier widened to float by one missing row rendered as `5.0` instead of `5`, and hashed differently. Nulls are
  now tested with one helper shared by the minimization stage, the stack fingerprint and the user-agent parser, and a
  whole number renders as an integer whatever type carries it.
- **`TC6CertificateStage` and the fork's Zeek normalizer disagreed on what self-signed means.** The normalizer emits
  `self-signed-chain` for a self-signed root in the chain, which the stage did not count, and the stage counted
  OpenSSL's `unable to get local issuer certificate`, which is an issuer the verifier does not hold. A test now feeds
  every value the normalizer emits through the stage.

These were reported by a reader and recorded on their files for the change that touches them. The second and third
have been fixed since:

- The C++ deserializer treats a first `INT64` column named `id` as the index, which the Python reader does not.
- The Kafka sink's delivery callback reads the value of a message that may be `None`, and a failed produce is
  logged, not retried; the Kafka source commits a batch it has not yet parsed. *Fixed:* the callback takes a message
  of `None`, and the source commits after it parses.
- `TC7ServiceStage`'s window sums stop counting at their sample limit without saying so. *Fixed:* the row carries
  `service_clients_saturated`.
- The layer 3 corpus's `origin_hash` covers the source and destination only, while the collector contract says
  the flow tuple and its start.

## Updates Applied in This Change

Of the 148 `update` records, 61 are applied in full in this change, 8 in part, and one was checked and needs no
change; the manifest's `status` column says which. They do not wait for any removal:

- **Defects:** the three above, and two more found while applying the records. `TC4FlowStage` evicted the flow
  opened first at its bound rather than the least recently seen one its docstring promises, and stamped a record for
  a bin it had passed with the bin's ordinal where every other row carries nanoseconds.
- **Duplication:** the thirteen copies of the corpus collector and pipeline configuration are one module,
  `tests/morpheus/determinism/corpus_pipeline.py`. A host-score copy that dropped empty batches, and the lineage
  copy that sets the C++ switch, are parameters of it rather than silent differences. The Splunk field contract test
  finds every golden file by glob, and with it the host-score golden it had been missing.
- **Stale text:** docstrings in a dozen trackers and stages, counts in the corpus modules, harnesses, examples and
  Splunk app comments, the Splunk validation container pinned to 10.2.8, the release every recorded run used, and
  upstream citations turned into permalinks.
- **Fork metadata:** the issue forms and pull request template point at the fork, the repository helper derives
  owner and name from the remote, and the lock file's header names the channels its packages come from.
- **Documentation:** the glossary, known issues and troubleshooting pages carry the fork's entries, and two
  registered stages that had no command-line entry have one.

The other 78 waited for the removal they belonged to, which their record's `action` names; all are applied now, as the
`status` column says.

## Plan: New Approaches for What the Objective Needs

Every reader recorded what the objective needs that the file's area does not provide. Collected across both passes
and stripped of duplicates, these are the needs the current approach cannot meet by being edited, and the approach
that replaces it. Each item says how to know it is done.

1. **Score the two model rules on a digest-pinned committed model, on the CPU and the GPU alike.** R-B-L4-001 and
   R-B-L7-003 today depend on the Triton path D2 removes. The new approach is layer 5's: a model file committed with
   its manifest, loaded by digest, scored through the `Scorer` protocol in the stage that owns the features. The
   booster scores through a CPU XGBoost runtime; the SID model needs a CPU tokenizer over the kept vocabulary and an
   ONNX runtime. Done when both rules fire on a corpus plant in the CPU tier, with the digest in the determinism
   envelope. *Built on 2026-10-25, under ruling D2:* both models are scored on the CPU. R-B-L7-003 fires on its plant;
   R-B-L4-001 has no saved search, because its model scores every flow in the corpus above its threshold.
2. **A fork model inventory.** One directory and one manifest for every model the fork runs: the layer 5 session and
   host models, the ABP booster and the SID model, each with its digest, provenance (the upstream path and commit for
   the moved ones), input features and threshold. Done when a test refuses a model file the manifest does not name or
   whose digest differs. *Built on 2026-10-25:* `models/inventory` and its test.
3. **Pin every reference dataset in the determinism envelope.** The Public Suffix List and the time zone database
   change under a running pipeline and change its output. Record each one's digest in the envelope as the models'
   already are. Done when a changed list changes the envelope and a test says so. *Built under plan section 4.2:*
   `morpheus.utils.reference_data` reads the suffix list once per process for `query_entropy` and digests the
   same bytes, every scored row carries the digest as `reference_data` and the fingerprint folds it in, and
   `test_reference_data.py` adds one private rule to a copy of the list and finds a different column, a different
   fingerprint, the same `config_hash`, and a tunnel's registered domain moved. The time zone database turned out
   not to be one of these pipelines' datasets: no stage resolves a named zone, because TC-5 takes a fixed offset
   for exactly this reason, so instead of a digest it has a test that fails on the first module to import one.
4. **Ingest from Kafka and HTTP with provenance and without silent loss.** The kept sources drop the topic, partition
   and offset, the sink sends no message key, and a failed produce is logged and lost. Carry offset and partition
   into the lineage columns, key messages on `entity_key`, retry or route a failed produce to the quarantine stream,
   and put `TotalOrderStage` directly behind a multi-partition source. Done when the transport harness replays a
   two-partition topic in two orders and gets one output. *Built under plan section 4.4:* `KafkaSourceStage` takes
   `provenance`, which puts `kafka_topic`, `kafka_partition` and `kafka_offset` on every row, `parser_kwargs`, and
   `stop_at_end` for a replay; on its Python reader a batch is committed only after it is parsed and passed on, a
   line that is not a JSON object is kept in `raw_payload` for the envelope check to quarantine, and topics are
   subscribed in sorted rather than hash order. Sorting a batch was not enough on its own: which rows share a batch
   is the interleaving, so the new `PartitionMergeStage` sits directly behind the source and releases a row only
   once every partition has passed it in event time, dropping a redelivered offset. `SiemWireSinkStage` keys each
   message on `entity_key`, retries what the broker does not acknowledge, and puts what it still refuses on a
   quarantine topic or raises; the upstream `WriteToKafkaStage` no longer reads the value of a missing message in its
   delivery report or skips a refused one. `test_transport_harness.py` produces the transport sample onto two
   partitions keyed by source address, replays it alternating and one partition after the other, and gets one
   output carrying each packet's partition and offset and otherwise equal to the golden; without the merge the two
   orders differ. HTTP has no partition or offset to carry, and the HTTP server source answers a full queue with a
   503 rather than dropping the request, so the HTTP half of the item needed no change.
5. **Move deployable code out of the test tree.** The compositions, the shard split stage, the resumable pipeline
   and the host-frame helper are imported by deployments from `tests/`. Move them into the package, with the corpora
   and harnesses staying behind, and drop the path insertions. Done when nothing outside `tests/` imports from
   `tests/`. *Built under plan section 4.5:* each of the thirteen corpus modules was split by what its corpus
   builder alone reaches. The compositions, the resumable pipeline, the envelope check, the stamping, the host
   identity and host-frame helpers and the edge stream are `morpheus.compositions`, which finds the repository's
   files through `MORPHEUS_REPOSITORY` or the working directory rather than its own path. The shard split stage is
   `morpheus.stages.lineage.shard_split_stage`, registered as `shard-split`. The corpora are
   `examples/behavioral_analytics/corpora/`, where the tests and the tools that need them read them, and the old
   names under `tests/` are shims, so no harness changed. The segment runner imports only the package, and
   `test_nothing_imports_tests.py` reads every Python file outside `tests/` for a way back in. All thirteen goldens,
   the sample events, the input samples and the collector fixtures regenerated byte for byte. The split found what
   the item did not name: most compositions build their context -- the CMDB, the asset inventory and peer groups,
   the identity directory, host names and training baselines -- from the synthetic estate inside `run_pipeline`, so
   that data moved with them and the segment runner enriches real traffic with it. *Built under plan section
   4.5b:* the context is an input. `morpheus.compositions.estate_context.EstateContext` holds the identity, asset
   and application stores, the identity provider's 802.1X directory and the estate's other inputs by name (the
   router redundancy addresses, the VPN egress networks, the campaign's sites and management prefixes), and every
   composition that enriches takes one as a keyword with no default and raises `MissingContext`, naming the files
   it reads, when a store or input it needs is absent. The estate's records, actors, addresses and peer groups
   moved to the corpora, each of which builds its `context()`; the CMDB the layer 4, 6 and 7 corpora share is
   `corpora/application_context.py`. `BitemporalStore.to_records` is the inverse of `from_records`, so a corpus's
   stores are written as the `context:*` records a deployment receives and read back to the same versions. The
   segment runner reads them with `EstateContext.from_directory` from `--context`, or the input's `context/`
   directory, which `make_input_samples.py` now writes beside every enriching segment's sample, and a segment run
   without them stops before it delivers a record or writes a checkpoint. `test_estate_context.py` reads every
   module of the package for an address, a principal, a MAC or a written version and finds none. All thirteen
   goldens and the existing samples are unchanged.
6. **One copy of each helper.** The corpus collector and pipeline configuration are one module as of this change;
   three readers of `savedsearches.conf` and thirteen identical runner scripts remain. Done when each exists once
   and a test finds no second definition. *Built under plan section 4.6a:* `morpheus.utils.splunk_conf` is the one
   reader of the app's `.conf` files, folding Splunk's backslash continuations and refusing a duplicate stanza or
   key; the stamping, the clock-skew rules, the search-head runner (which the compose file now gives that one
   standard-library file) and the fourteen tests that parsed a `.conf` themselves -- in three spellings of the
   continuation rule -- read through it. `tests/morpheus/determinism/run_golden.py CORPUS OUT` is the one golden
   driver, its corpora read from the golden files rather than listed, and `golden.py` holds what every harness asks
   of its golden: the cross-restart run, the byte comparison, the batch split and the window permutation. The
   counting found forty definitions written more than once, most of them in tests; they are one each now: the
   compositions' rendering in `corpus_pipeline`, the null-as-false flag in `host_frame`, the by-value flag in
   `event_clock`, the stage tests' frame helpers in `tests/_utils/frames.py` and their shared data in
   `tests/_utils/samples.py`, and the corpora's collector envelope in `corpora/records.py`.
   `test_one_definition.py` reads every Python file the manifest marks as the fork's and finds no two top-level
   functions that mean the same thing -- the same body reading the same names, each resolved through the module's
   own constants and functions to what it imports, so a corpus's `at(day)` counted from another epoch is another
   function -- no `.conf` parser outside `splunk_conf`, and one golden driver. Every golden regenerated byte for byte.
7. **Derive what is counted by hand.** Stage counts, rule counts, golden file lists and number words in prose drift
   every time something is added; this audit found them in tests, docstrings, README files and the Splunk app's comments. Tests should read the count from the source of
   truth, and prose should say "every" rather than a number where it can. Done when no test keeps a hand list of
   files a glob could find. *Built under plan section 4.6b:* the two tests that named every composed corpus by hand
   -- one checking its list against the disk rather than reading it -- read the corpora from the golden files, and
   the context tests read the enriching segments from their samples and the compositions from the package. The
   search, sourcetype and lookup-job counts that tests stated as numbers (87, 20, 13, 9, 8) are read from the app's
   `.conf` files and `siem_sourcetypes`. Eight readers of a count a document spells out -- two parsers and six
   tables of the words written so far, one of them eighty-seven entries long -- are one, `tests/_utils/number_words.py`.
   Prose that stated the size of something that grows says "every" now: a README said fifty-seven stages when
   sixty-two shipped, and a docstring said nineteen sourcetype stanzas when there were twenty. Records of a past
   run keep the numbers they recorded. `test_derived_counts.py` reads every test the fork wrote and finds no literal
   listing a whole collection a glob finds, or all of one but one -- the corpora, segments, compositions, input
   classes, sourcetypes, indexes and saved searches -- and no table of number words.
8. **A base class for the telemetry stages, with an event-clock guard.** The stateful stages of TC-3 to TC-7 repeat
   the same column checks, state hooks and null-preserving assignments, and only `TC5SessionStage` refuses an event time far
   in the future. One base class carries the guard for all of them. Done when one far-future row cannot expire every
   window in any stage. *Built under plan section 4.3:* `TelemetryStage` carries the message handling, the column
   check, the host-only node and the clock, and all twenty-five TC-3 to TC-7 stages now derive from it, the
   stateful ones with `CheckpointMixin` before it. The plan's premise had aged: by then sixteen of these stages
   already guarded their clocks, and the gap was four layer 5 stages -- `TC5CadenceStage`, `TC5NoveltyStage`,
   `TC5RiskStage` and `TC5TravelStage` -- which kept histograms, windows and a last sighting on event time with no
   guard; one far-future record emptied every principal's ten-minute failure window in `TC5RiskStage`. All four
   are guarded now. `test_telemetry_base.py` inserts one row ten years ahead into every guarded stage's liveness
   corpus, at every layer, and finds no other row changed, with a negative control that loosens the clock and
   does find one; the five stages without a clock are listed with the reason each keeps no event-time state. Twelve
   of the thirteen goldens did not move; the estate golden's layer 5 rows now carry `clock_refused` as false rather
   than blank.
9. **Exercise the GPU path end to end in CI, or say on every run that it was not.** The runners force the CPU, and
   the C++ file source ignores the parser arguments the Python one honors. Add a GPU job when a runner exists, and
   until then make the conformance artifact's date part of the CI summary. Done when the GPU verdict is never older
   than the code it describes without saying so. *Built under plan section 4.8a:* every CI run says it.
   `ci/scripts/gpu_verdict.py` reads the newest conformance artifact and counts the commits since it that changed
   the GPU path -- the package and every test file the tiers run -- and puts the verdict, its date and device and
   that count in the run's summary, with a warning when the count is not zero or the history cannot reach the
   verdict. The conformance report now records the commit it ran at, so the count is exact from the next GPU run
   on; until then it counts from the artifact's time. Its first run said the GPU verdict of 2026-10-09 is 80
   GPU-path commits old. The run of 2026-11-19 records its commit, the tree of pull request #135, so the count
   is exact from there on; the run of 2027-01-01 is the newest. The GPU job waits for a runner with a card.
10. **Build and test what stays in C++.** No CI tier builds the C++ tests, and the CUDA utilities carry an
    architecture workaround. Done when the kept C++ tests run in a tier. *Built under plan section 4.8d:* the
    fork's C++ is compiled on every pull request and its tests run in two tiers. Until now nothing compiled it at
    all: CI installs the upstream package and lays the fork's Python over it. `ci/scripts/fork_cpp.sh` builds the
    core and its 57 tests from the fork's sources with CMake, and `ci/scripts/cpp_tests.py` runs them and names
    every test that did not run, with the reason.

    | Where | What builds | What runs |
    | --- | --- | --- |
    | The `cpp` job of `fork-cpu.yaml`, no GPU | Everything, the CUDA sources included, with the toolkit from Conda | The 24 tests that need no device |
    | The C++ tier of `gpu_conformance.sh`, on a card | Everything, for the card's own architecture | Every test; the suites that read `tests/tests_data` only where Git LFS has fetched it |

    The build environment is a third file key of `dependencies.yaml`, `cpu-build`, locked like the other two. The
    two things the October GPU builds needed by hand are settled in it and in the script: `gflags` 2.2 is pinned, and
    the build targets the card's own CUDA architecture when there is a card and the RAPIDS list when there is not,
    which the locked compilers build. The conformance artifact gains a `cpp_tests` section, and a C++ failure
    fails the verdict; `SKIP_CPP_TESTS=1` leaves the tier out on a machine without compilers, and the artifact says
    so. The first build found a defect the Python tiers could not: `morpheus._lib` still imported the `modules`
    binding that ruling D4 removed, so a build from the fork's sources could not import the package at all, and CI
    passed only because the installed upstream package still carried the compiled module. The import is gone and
    a test holds the package's imports to the bindings the build makes. The 33 device tests first ran on the card on
    2026-11-19, and all 57 passed.
11. **One environment definition.** `dependencies.yaml` and the CPU lock disagree on channels and pins. Generate the
    lock from the dependency file, or make the lock the only definition. Done when one regeneration produces both.
    *Built under plan section 4.8b:* the dependency file is the definition. Its `cpu-test` file key lists what the
    environment asks for, and `ci/scripts/cpu_env/make_lock.py` runs `rapids-dependency-file-generator`, which writes
    the request `conda/environments/cpu-test_arch-x86_64.yaml` with the repository's own channels, then solves the
    request with micromamba and writes the lock, the request's SHA-256 in its header. `test_cpu_lock.py` holds the
    three to each other without solving anything, so a request changed without a new lock fails a test. The first
    regeneration found three things the old lock had held only by the accident of when it was solved: the channel
    now solves `gflags` to 2.3, which the Arrow that `morpheus-core` 25.06 brings cannot load; with `gflags` pinned
    the solver moves Arrow from 15 to 17; and `pytest-benchmark`, whose option `pyproject.toml` passes to every
    run, is no longer brought in by anything. All three are now written in the definition, with their reasons. The
    regenerated lock keeps `morpheus-core`, cuDF, MRC, pandas, NumPy, pytest and Arrow at the versions the old one
    held, and the full tiers were run in the environment it installs before it was committed.
12. **Real-format fixtures for layers 1, 2 and 5, and one input-sample convention.** Layers 6 and 7 have them; the
    rest are synthetic only, and the input samples spell `schema_version` and `origin_hash` differently by class.
    Done when every class has a real-format fixture and the input contract test enforces one convention. *Built
    under plan section 4.7a:* the convention. Every class's `schema_version` is `<class>.v<major>`, the contract's
    own example and what ten of the seventeen enveloped classes already wrote; the layer 1, 2 and 5 classes and the
    lineage corpus wrote `TC-N/1.0.0`. Every `origin_hash` is the source's own identifier, readable: the GUID an
    identity provider gives a sign-in or session record, otherwise what the source observed the record as -- a port's
    poll as `device/port@time`, a MAC table entry as `switch/port/mac@time`, an accounting record as `session:action`.
    Six classes had written a hex digest the corpus invented and the device poller a counter. The seeded draw the
    digests came from is still taken, so every other value in those corpora keeps the stream it was planted with:
    the same plants, the same findings, new lineage identifiers. `test_input_contracts.py` holds every sample to the
    form and refuses a bare digest. The goldens, samples, fixtures and sample events regenerated, and the search-head
    run was recorded again over them. *Built under plan section 4.7b:* real-format fixtures for the six layer 1, 2
    and 5 classes. What two Telegraf SNMP pollers write through the JSON serializer carries `tc1` and `tc1_device`,
    one measurement per MIB table joined back into one record per port and per device each poll; a Q-BRIDGE-MIB
    walk with its bridge-port maps and a CISCO-MAC-NOTIFICATION-MIB trap carries `tc2_mac`; a capture of the ARP
    frames `tc2_arp`; and FreeRADIUS detail files the 802.1X exchanges of `tc2_auth`, each reply paired with the
    request it answers by user and receipt time, and the VPN accounting of `tc5_session`. Each normalizes back to
    its sample column for column, with three things named rather than invented: SNMP holds no configuration hash
    and no syslog rate, a capture numbers nothing and so cannot show the three ARP records the sensor lost, and the
    identity provider's own session records are another feed than RADIUS. Building it found the corpus naming a
    renamed port's polls by the old name in `origin_hash`, which no poller could; the origin is now the name the
    device reported, which moved 26 lineage identifiers in the telemetry and estate goldens; the search-head run recorded over the
    regenerated events returned the same rows for every search. *Built under plan section
    4.7c:* real-format fixtures for the last eight classes, so every class the contract names has one. The four
    event classes are a capture of TCP packets (`tc4`, the SYN fingerprint read as `TC4FlowStage` reads it, for a
    client SYN that carries options), a Kea DHCPv4 lease log (`tc3_dhcp`), osquery's `interface_details`
    snapshots (`tc7_host_inventory`) and Zeek `conn.log` joined to `ssl.log` (`tc7_service`); the network,
    transport and application segments run over them write what they write from the samples. The four context
    classes are the sources' change logs: a Workday report of worker events, which keeps when each took effect and
    when it was entered, merged by entry time with Entra ID's group-membership audit records (`tc0_identity`);
    ServiceNow's `sys_audit` history folded into versions of each CMDB item (`tc0_asset`, `tc0_application`); and
    NetBox's object changelog (`tc0_network`). ServiceNow, NetBox and Entra ID keep only when a change was
    entered, so `valid_from` is named in the test as not carried by them. NetBox has to record a device before its
    ports, so the corpus's network inventory now does too, which renumbered that inventory's `source_seq`; the search-head run recorded over the regenerated events returned
    the same rows for every search.
13. **Compose `EdgeEmitStage` and `PipelineHealthStage` in a runner.** Both are built and tested, and no runner used
    them when this was written. Done when a segment runner emits both streams. *Built:*
    `examples/behavioral_analytics/segment_runner.py` composes both. A run writes `morpheus:health`, and
    edge records for a segment that names its hops, as the network, transport, presentation and application segments do.
14. **Documentation the fork owns.** A contributor guide and a getting-started page for the fork's CPU path, the
    model inventory page, and the docs build, Vale and lint in the fork's CI. Done when a pull request that breaks the
    docs build fails CI. *Built under plan section 4.8c:* `docs/source/fork_getting_started.md` takes a reader
    from a clone to a running pipeline and passing tests on a CPU, and
    `docs/source/developer_guide/fork_contributing.md` covers the workflow, the checks, the tests that hold the
    repository to itself and how to regenerate recorded outputs; the model inventory page already stood as
    `models_and_datasets.md`. A `docs-and-lint` job in `fork-cpu.yaml` installs a documentation environment --
    defined as the `cpu-docs` file key of `dependencies.yaml` and locked by `make_lock.py`, as item 11 did for the
    test environment -- and runs two scripts. `ci/scripts/fork_lint.sh` holds the Python a change adds or modifies
    to yapf, isort and pylint's errors. `ci/scripts/fork_docs.sh` runs Vale over every tracked document, then
    `sphinx-build` directly, since the fork compiles nothing for CMake's documentation target to depend on, and
    fails on a build error or a link to a page or file that does not exist. Getting there took 27 terms added to
    Vale's vocabulary, which were 66 of its 74 errors, eight sentences Vale refused rewritten, and 24 links from the guides to files outside the
    documentation tree, which Sphinx cannot follow, written as repository URLs. The upstream configuration's other
    warnings, most from generated API pages, are counted and do not fail the build. The two styles Vale applies
    were downloaded at their newest release on every run until 2026-12-26, when they were committed under
    `ci/vale/styles`; `ci/vale/README.md` names their releases. A change was pushed on 2027-01-01 after the lint
    script alone had been run, and failed CI on two lines of prose. `ci/scripts/fork_before_push.sh` now runs both
    scripts in one command, the contributing page names it first, and a test holds it to the job's steps.
15. **A throughput baseline.** No benchmark measures the telemetry and lineage stages. Done when a benchmark tier
    records rows per second per stage and a change that halves it is visible. *Built under plan section 4.8a:*
    `ci/scripts/stage_throughput.py` runs every segment runner over its samples three times, times each telemetry
    and lineage stage's `on_data` (each layer 3 to 7 stage as itself, though it inherits the method), and keeps the
    fastest. A fixed pandas workload is timed in the same run, and throughput is rows per second times its
    seconds, so it moves with the stage and not with the runner. `fork-cpu.yaml` runs it in a job of its own, beside
    the tiers since 2027-01-01 and after them before, and puts
    the table in the run's summary; a stage measured for at least 10 ms that falls below half of
    `ci/artifacts/stage_throughput_baseline.json` is a warning. Two runs here differed by at most a quarter, so a
    halving stands well clear of the noise. It warns rather than fails, because a slower runner is not a slower
    stage, and normalizing is an estimate.
16. **Keep the fork's CI on.** No fork CI run was recorded from 2026-10-12 to 2026-10-24, because Actions was disabled
    for the repository, and the pull requests merged in that time were not checked by CI. Actions was re-enabled on
    2026-10-24 and the CPU tiers ran again on the audit branch. Done when every pull request shows a CPU tier result.
    The tiers were one job and one pytest run, 25 minutes of tests beside jobs that finished in five. Since
    2027-01-01 they run as legs beside each other. `ci/scripts/cpu_tier_legs.py` gives every test file to exactly
    one leg, balanced by the seconds recorded in `ci/artifacts/cpu_tier_seconds.json`, and a file with no recorded
    time still runs. The check named CPU tiers passes only when every leg succeeded, and
    `tests/morpheus/determinism/test_cpu_tier_legs.py` fails if a file is in no leg or in two, if the check
    could pass without a leg, or if a leg could pass with its tests failing. One job fetches the model's Git LFS
    files before the legs start, so a run that finds them in no cache downloads them once and not once a leg.
    With eight legs the run took seven and a half minutes, and one file set that: `test_campaign_harness.py` took
    five to six minutes in a leg by itself. Measured test by test, four fifths of it is one test, the sweep that
    runs the composition again with a batch for every row. The file is now split in two, the sweep and the rest,
    and the tiers run as nine legs. The table `SPLIT` in `cpu_tier_legs.py` names the file and the test, the pytest
    plugin `ci/scripts/cpu_env/tier_parts.py` keeps the part a leg is given, and the same test file fails if a test
    of the split file is in no part or in two. The other large files are not split: each is its own sweep for nine
    tenths of its time, so a part holding the sweep would be the file again.
    The sweep itself is shorter on a pull request since 2027-01-02. There `golden.fine_batches` cuts a corpus into
    batches of one to twenty-one rows, with single rows one after another and a single row for every pattern of
    nulls, and about a sixth as many messages. The full sweep, a batch for every row, runs on `main` after every
    merge, in a run started by hand, in the GPU conformance run, and wherever the tests are run without asking for
    the short one. A defect only the full sweep catches therefore shows after the merge and not before it.
    The tests also start git with none of the machine's own configuration, after a test
    that passed only where its author had a git identity failed on a runner, which has none.

## Keeping the Manifest Honest

`tests/morpheus/determinism/test_repository_audit.py` holds the manifest to the tree. Every tracked file must have
exactly one verdict with its purpose, why it is here and reason filled in; the removal list must be the manifest's
`remove` rows; no file marked `keep` or `keep-dependency` may import a file marked `remove`, so carrying out the
removals cannot break what stays; every `update` row that imports a file marked `remove` must say what to change;
no file that stays may import a `morpheus`, `morpheus_dfp` or `morpheus_llm` module the tree no longer has, so a
removal already carried out cannot leave a dangling import either; and the counts in this guide must be the
manifest's. A file added later fails the first check until it is given a
verdict, which is how the audit stays an audit rather than a snapshot.
