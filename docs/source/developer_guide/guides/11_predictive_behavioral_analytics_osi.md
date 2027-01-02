<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Predictive Behavioral Analytics Across OSI Layers 1-7

This guide describes how this fork of Morpheus watches a network from the cable up to the application, learns what
normal looks like at each level, and connects the evidence from every level into one account of one machine or one
person that a Security Information and Event Management (SIEM) system, Splunk, can search. It starts with the idea
in plain terms, then explains how to read the rest, and only then goes into the code, the data each layer needs, the
detection rules, the Splunk configuration and the controls that keep the output reproducible.

## In plain terms

### The problem

An intrusion rarely stays at one level of the network. Someone who splices a tap into a cable, impersonates the
network's gateway, signs in from an unusual place and then copies data out leaves a trace at each step, but each
trace lands in a different tool: the switches see ports and cables, a flow collector sees which addresses talk to
which, the identity provider sees sign-ins, and a web proxy sees requests. Each tool sees only its own slice.

Joining the slices is usually left to an analyst, matching IP addresses and timestamps by hand. That breaks in
ordinary ways. An address is handed to a different machine an hour later, two collectors' clocks disagree by a few
seconds, and a join that looked right on Monday gives a different answer when it is run again on Friday.

### What this fork builds

Three things, on top of the streaming engine and models that upstream Morpheus already provides:

1. **A view of normal behaviour for each thing on the network.** For every port, machine, user and service, the
   pipelines learn what is usual and score how far each new observation departs from it.
2. **A thread through the layers.** Every record gets stable identifiers, so the cable, the hardware (MAC)
   address, the IP address, the sign-in session and the web request that belong to one machine or one person can
   be followed in the SIEM as a single chain rather than re-joined by guesswork.
3. **Output that can be reproduced.** The same input always gives the same scores, identifiers and alerts, so an
   alert raised today can be re-derived and defended months later, for example in front of an auditor.

### What each layer contributes

The Open Systems Interconnection (OSI) model divides networking into seven layers. Each layer below is a separate
input to the system, with its own collector, its own features and its own detection rules. Part 2 calls each of these
a *telemetry class*, written TC-1 to TC-7.

| Layer | What is observed | Typical source | An example of something wrong |
|---|---|---|---|
| 1 Physical | Link state, optical light levels, error counters on each switch port | SNMP polls of switches | A tap spliced into a fibre makes the port lose light |
| 2 Data link | Which hardware address is on which port, ARP, 802.1X port sign-in | Switch MAC tables, ARP sensors, RADIUS | A device claims to be the gateway |
| 3 Network | Which IP addresses talk to which, how much and how often | NetFlow or IPFIX | A host calls out to the same outside address every few minutes |
| 4 Transport | Individual TCP packets and their ports | Packet capture | One source tries sixty ports in a minute |
| 5 Session | Sign-ins and sessions | Identity provider, VPN | One account signs in from two continents within an hour |
| 6 Presentation | Encrypted-connection handshakes and certificates | Zeek | An internal service presents a self-signed certificate |
| 7 Application | Web requests, DNS lookups, SaaS activity, processes | Proxy, DNS, SaaS audit log, EDR | Data leaves the network hidden in DNS lookups |

A further input, *context* (TC-0), says what everything is: who owns a machine, which department a person is in,
how critical an application is. It comes from the HR system, the directory, the CMDB and the network inventory, and
it lets a detection treat a finance server differently from a test laptop.

### What "predictive" means here

It does not mean forecasting attacks. It means watching trends rather than single events: a score that keeps rising
over consecutive windows, a measurement projected to cross a limit before it does, and a sequence of smaller warnings
across layers (a scan, then an unusual sign-in, then unusual data access) that precedes the attacker's objective.
The section [On the word "predictive"](#summary) below states exactly how far that claim goes and where it is still
a hypothesis.

### How the pieces fit together

```text
 Collectors (not part of Morpheus)    Morpheus pipelines, one per layer group        Splunk
 ---------------------------------    -------------------------------------------    ---------------------------
 switches, flow exporters,      -->   1 read and normalize each record          -->  one index per layer
 identity provider, proxies,          2 stamp it with stable identifiers              lookups that link the layers
 sensors, HR and CMDB                 3 group it into time windows                   saved searches (the rules)
                                      4 compute features and score them              chain assembly: risk summed
                                      5 send it to the SIEM                           across layers per entity
```

Each record goes through the same five steps in Morpheus. The identifiers stamped in step 2 are what make the
cross-layer chain possible: Splunk uses them, together with time-bounded lookups that answer questions like which machine held
an IP address at a given moment, to follow one entity from layer 1 to layer 7. Part 1 shows the architecture in full and
Part 4 shows the Splunk side down to its configuration files.

### A worked example

The repository's own test data includes this case. Someone taps the fibre to a desk. At layer 1 the port's received
light drops, and the rule R-D-L1-002 raises a risk score of 50 on that port. Shortly afterwards the workstation on that
port starts claiming the gateway's address, and at layer 2 the rule R-D-L2-003 raises 55. Neither score on its own is
alarming. Because both records carry identifiers that lead to the same port, Splunk's chain assembly search adds them
up on one chain, and the combined score is what an analyst sees. Without the shared identifiers they would be two
unrelated low-priority events in two different indexes.

## How to read this guide

You do not need to read it in order. Pick the part that matches what you are doing:

| Part | What it covers | Read it if you |
|---|---|---|
| [Summary](#summary) | The four design decisions that matter most, and what is built versus still design | want the short version |
| [Part 0: Codebase Analysis](#part-0-codebase-analysis) | How Morpheus works inside, and which of its parts this design reuses | will change the code |
| [Part 1: Reference Architecture](#part-1-reference-architecture-for-layers-1-7) | The deployment's shape and the pipeline every layer follows | are designing a deployment |
| [Part 2: Telemetry Class Requirements](#part-2-telemetry-class-requirements) | Exactly what each layer's collector must send | are connecting a data source |
| [Part 3: Detection Rule Recommendations](#part-3-detection-rule-recommendations) | Every detection rule, what it looks for and its thresholds | write or tune detections |
| [Part 4: Chaining Lineage in Splunk](#part-4-chaining-layer-1-7-lineage-in-splunk) | The identifiers, the Splunk configuration, and how to follow a chain | run the SIEM side |
| [Part 5: Preserving Determinism](#part-5-preserving-determinism-in-the-output) | Thirteen controls that keep the output reproducible | need results you can defend later |
| [Part 6: Gaps and Build List](#part-6-gaps-and-build-list) | What is built, what is not, and what to build next | want the project's status |
| [Appendix: Verification history](#appendix-verification-history) | Every GPU and Splunk validation run, and what each one found | want the evidence behind the status |

Terms used throughout:

- **Entity**: the thing being watched and scored: a switch port, a machine, a user, a service.
- **Telemetry class (TC-0 to TC-7)**: one kind of input record. TC-1 is layer 1, TC-2 is layer 2, up to TC-7; TC-0 is context.
- **Window**: a fixed slice of time, such as ten minutes, over which features are computed.
- **Binding**: a mapping that holds for a period, for example that an IP address belonged to one hardware address
  from 09:00 to 17:00. Bindings are how one layer's identifier is translated into the next.
- **Lineage identifier and chain**: the stable identifiers each record carries, and the linked sequence of records
  across layers that they produce for one entity.
- **Community ID**: a standard hash of a connection's addresses and ports, shared with tools such as Zeek and
  Suricata, so a connection can be matched across tools exactly.
- **Golden file**: a recorded output that a test compares a fresh run against, byte for byte, to prove the output has
  not changed.

## Summary

**The four decisions that matter.** If you read nothing else:

1. **Emit `community_id` on layers 3 and 4.** One field converts most cross-layer correlation from
   time-bounded approximate joins into equality joins, and makes Morpheus output joinable against Zeek,
   Suricata, and Elastic with no coordination. Implemented as
   {py:class}`~morpheus.stages.lineage.community_id_stage.CommunityIdStage`.
2. **Shard by entity hash instead of raising `pe_count`.** Intra-stage threading destroys output
   ordering; routing each entity to a fixed single-engine branch keeps N-way parallelism and gives
   total per-entity order. This is control 4 in Part 5 and the cheapest determinism win available.
3. **Sort before computing any cumulative feature.** `IncrementColumn` and `DistinctIncrementColumn`
   are order-dependent, so an unsorted batch silently produces different features and different scores.
   This is the most easily missed defect in the whole design, because the output stays plausible.
4. **Build layers 5 and 7 first, then the lineage substrate, then everything else.** The sequencing in
   Part 6 exists because the standalone detection value is concentrated at the top of the stack while
   the collection cost is concentrated at the bottom.

**The SIEM is Splunk.** Part 4 targets Splunk specifically and goes as far as the configuration stanzas,
rather than covering several SIEM products shallowly. The parts that are SIEM-independent (the
identifier ladder, the deterministic identifiers, `community_id`, the binding tables) are marked as such,
and
[If the SIEM is not Splunk](#if-the-siem-is-not-splunk) says what a port would have to change.

**What is built and what is still design.** The guide was written before any of it was built. Most of it now runs:

| Area | Status |
|---|---|
| Lineage substrate: stable identifiers, Community ID, binding resolution, window sealing | Built |
| Feature stages for every telemetry class from TC-0 to TC-7 | Built |
| Layer 5 scoring: a learned model for each user, a fallback for users with no history | Built |
| Host scoring: a learned model for each peer group of machines | Built; R-P-L3-009 reads its daily trajectory |
| Detection rules from Part 3 | Sixty-four of the sixty-five rules Part 3 specifies ship as saved searches, five of them chained across layers |
| Real-feed readers for every input class, from SNMP to the CMDB | Built, each tested against its sample |
| Reproducibility checks (control 13) over every composed pipeline | Built; run in CPU mode on every pull request, and in GPU mode on one machine |
| Rule R-B-L4-001 as a detection | Design: its model scores every flow in the corpus above its threshold |
| Sharding by entity | Built for layer 5 (`shards=N`); no other layer is composed with it |
| Hysteresis half of control 9, controls 10 and 11 as code | Design |
| Clock correction from `clock_source` and `clock_offset_ms` | The fields are checked and a record more than a second out is quarantined; subtracting the offset is design |

Two limits apply to everything built. GPU execution has been measured on one machine only and is not part of CI.
And the layer 5 models were trained on a fortnight of six test users: that proves the scoring path is reproducible,
not that it detects anything in a real estate. The [verification history](#appendix-verification-history) gives
every run and count behind this table.

**On the word "predictive."** Three of the four mechanisms in Part 1 are forward-looking in a defensible
sense: trajectory features over reconstruction error, the forecasts of `TC1ForecastStage` and `TC5DriftStage`, and
ordered cross-layer precursor chains all fire before an objective is reached rather than after. The
fourth, the premise that autoencoder reconstruction error rises during reconnaissance and staging, is
a **hypothesis, not a measured result**. It is plausible and widely assumed, but this document does not
establish it, and a deployment should validate the lead time against its own historical incidents before
anyone promises prediction to a stakeholder. Absent that validation, what is described here is anomaly
detection with a forward-looking read on its trend.

Every claim about Morpheus in the parts that follow is anchored to a file path in this repository. Where a
capability does not exist and must be built, the guide says so rather than implying the SDK already covers it.

**Contents**

- [In plain terms](#in-plain-terms)
- [How to read this guide](#how-to-read-this-guide)
- [Summary](#summary)
- [Part 0: Codebase Analysis](#part-0-codebase-analysis)
  - [Pass 1: Structure, Execution Model, and Type System](#pass-1-structure-execution-model-and-type-system)
  - [Pass 2: The Behavioral Analytics Substrate](#pass-2-the-behavioral-analytics-substrate)
  - [Pass 3: Determinism, Concurrency, and I/O Boundaries](#pass-3-determinism-concurrency-and-io-boundaries)
  - [Pass 4: What to Reuse, Measured](#pass-4-what-to-reuse-measured)
- [Part 1: Reference Architecture for Layers 1-7](#part-1-reference-architecture-for-layers-1-7)
- [Part 2: Telemetry Class Requirements](#part-2-telemetry-class-requirements)
- [Part 3: Detection Rule Recommendations](#part-3-detection-rule-recommendations)
- [Part 4: Chaining Layer 1-7 Lineage in Splunk](#part-4-chaining-layer-1-7-lineage-in-splunk)
- [Part 5: Preserving Determinism in the Output](#part-5-preserving-determinism-in-the-output)
- [Part 6: Gaps and Build List](#part-6-gaps-and-build-list)
- [Appendix: Verification history](#appendix-verification-history)

---

## Part 0: Codebase Analysis

### Pass 1: Structure, Execution Model, and Type System

#### Package topology

The repository ships one Python package plus a compiled core. Upstream shipped three; the table keeps the rows for
the parts this fork removed, because Part 0 reads them:

| Path | Contents |
| --- | --- |
| `python/morpheus/morpheus` | Core SDK: configuration, pipeline, stages, messages, modules, parsers, controllers, I/O |
| `python/morpheus/morpheus/_lib` | C++/CUDA core exposed through pybind11: messages, stages, tensors, cuDF interoperability |
| [`python/morpheus/morpheus/_lib/doca`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/_lib/doca) | Optional NVIDIA DOCA GPUNetIO path for line-rate packet capture directly into GPU memory; removed from this fork by the [repository audit](./13_repository_audit.md)'s ruling D1 |
| [`python/morpheus_dfp/morpheus_dfp`](https://github.com/nv-morpheus/Morpheus/tree/c6a3b56d/python/morpheus_dfp/morpheus_dfp) | Digital fingerprinting: per-entity behavioral modeling, the piece most relevant here; removed from this fork by ruling D4, with the parts it reuses under `python/morpheus/morpheus` |
| [`python/morpheus_llm/morpheus_llm`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_llm/morpheus_llm) | LLM engine nodes, vector database services, retrieval-augmented enrichment; removed from this fork by the [repository audit](./13_repository_audit.md)'s ruling D1 |

`docs/source/developer_guide/architecture.md` describes five conceptual layers: orchestration, pipeline,
stage, module, and node. The practical consequence is that all nodes inside a stage are guaranteed to run
in the same process on the same machine, which is what permits raw device pointers to move between nodes
without serialization.

#### Configuration

`python/morpheus/morpheus/config.py` defines `Config`, a dataclass that becomes immutable once
`freeze()` is called (which happens the first time it is handed to a pipeline or stage). `__setattr__`
raises `dataclasses.FrozenInstanceError` after freezing. The fields that matter for this design:

- `execution_mode`: `ExecutionMode.GPU` or `ExecutionMode.CPU`. Freezing reconciles this with the global
  `CppConfig` toggle, raising if they disagree.
- `pipeline_batch_size` (default 256) and `model_max_batch_size` (default 8). A warning is emitted when
  the former is smaller than the latter.
- `feature_length`: second-axis dimension of the tensor handed to the model. Sequence length for NLP,
  feature count for forest inference.
- `num_threads`, `edge_buffer_size` (default 128, must be a power of two greater than one).
- `class_labels`: index-to-label mapping. The upstream `AddClassificationsStage` read it, and went with the Triton
  path under the [repository audit](./13_repository_audit.md)'s ruling D2; `MLFlowDriftStage` still reads it.
- `ae: ConfigAutoEncoder`, which carries `userid_column_name`, `timestamp_column_name`,
  `feature_columns`, `feature_scaler`, `fallback_username` (default `generic_user`), and `use_generic_model`.
- `Config.save(filename)` and `Config.to_string()` serialize the whole object to JSON. Part 5 uses this
  as the basis for a configuration hash.

#### Pipeline construction and the MRC executor

`python/morpheus/morpheus/pipeline/pipeline.py` holds the build logic. Three lines determine the entire
runtime concurrency profile:

```python
mrc.Config.default_channel_size = self.edge_buffer_size
exec_options.topology.user_cpuset = f"0-{self._num_threads - 1}"
exec_options.engine_factories.default_engine_type = mrc.core.options.EngineType.Thread
```

Stages are built in `networkx.topological_sort` order per segment, with a fallback pass under reduced
constraints if the graph is cyclic. Segments are the unit of distribution: `add_segment_edge` connects
them through ingress and egress port pairs, which is the seam to use when splitting a seven-layer
deployment across processes or machines.

#### The stage contract

`python/morpheus/morpheus/pipeline/stage_base.py` defines what any custom stage must implement:

- `name` - the identifier used in logs and the CLI.
- `accepted_types()` - input type tuple.
- `compute_schema(schema: StageSchema)` - type inference. Output types are resolved at build time and
  the architecture document is explicit that returning a different type at runtime is undefined behavior.
- `supports_cpp_node()` and `supported_execution_modes()`.
- `_build(builder, input_nodes)` - node creation.
- `_needed_columns` - a dict of column name to `TypeId` consumed by `PreallocatorMixin`, which
  preallocates the column in the DataFrame so downstream writes do not trigger a reallocation. Any custom
  stage that adds lineage columns should declare them here.
  In CPU mode the message gets a new frame with the columns added, in one step for a small frame, and the frame the
  source was given keeps the columns it had.

For lighter work, `python/morpheus/morpheus/pipeline/stage_decorator.py` provides `@source` and `@stage`
decorators that wrap a plain generator or function into a full stage with inferred types.

#### Message model

`python/morpheus/morpheus/messages/control_message.py` defines `ControlMessage`, the primary in-flight
container. It carries five things:

1. `_payload: MessageMeta` - the DataFrame batch.
2. `_tensors: TensorMemory` - GPU tensors for inference input and output.
3. `_config["metadata"]` - a free-form dict, accessed through `set_metadata`/`get_metadata`/`list_metadata`.
4. `_tasks: dict[str, deque]` - work items such as `load`, `training`, `inference`, driving the
   control-message pipelines in the upstream `morpheus_dfp`.
5. `_timestamps: dict[str, datetime]` - accessed through `set_timestamp`, `get_timestamp`,
   `get_timestamps`, and `filter_timestamp(regex)`.

That fifth field is important and underused. It is a per-message, per-key timestamp map that survives the
whole pipeline, and it is the natural place to record stage-entry and stage-exit times for lineage without
polluting the DataFrame.

`python/morpheus/morpheus/messages/message_meta.py` wraps the DataFrame behind a mutex.
`mutable_dataframe()` is a context manager that acquires and releases that lock; `copy_ranges` produces a
new `MessageMeta` from selected row ranges while preserving order.

[`python/morpheus/morpheus/_lib/include/morpheus/messages/raw_packet.hpp`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/_lib/include/morpheus/messages/raw_packet.hpp)
defined `RawPacketMessage`, the GPU-resident packet buffer produced by the DOCA source. It went with the
DOCA path under ruling D1.

#### Stage inventory

Sources (`stages/input/`): `KafkaSourceStage`, `HttpServerSourceStage`, `HttpClientSourceStage`,
`FileSourceStage`, `RSSSourceStage`, [`DatabricksDeltaLakeSourceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/input/databricks_deltalake_source_stage.py),
[`ControlMessageKafkaSourceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/input/control_message_kafka_source_stage.py),
[`ControlMessageFileSourceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/input/control_message_file_source_stage.py), `AppShieldSourceStage`,
`InMemorySourceStage`, `InMemoryDataGenStage`, `ArxivSource`, and the autoencoder sources for CloudTrail, Duo, and
Azure. `RSSSourceStage` and `ArxivSource` served only the language-model use case and have since been removed; the
Databricks and control-message sources went in the audit backlog of 2026-11-20, as nothing the fork runs reads
from them; and
[`AppShieldSourceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/input/appshield_source_stage.py) went with the ransomware
use case.

Preprocess (`stages/preprocess/`): `DeserializeStage`,
[`PreprocessNLPStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/preprocess/preprocess_nlp_stage.py) (subword tokenization),
[`PreprocessFILStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/preprocess/preprocess_fil_stage.py), `DropNullStage`,
[`GroupByColumnStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/preprocess/group_by_column_stage.py) (removed in the audit backlog of 2026-11-20).

Inference (`stages/inference/`): [`TritonInferenceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/inference/triton_inference_stage.py),
[`PyTorchInferenceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/inference/pytorch_inference_stage.py),
[`IdentityInferenceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/inference/identity_inference_stage.py), over the shared
[`InferenceStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/inference/inference_stage.py) base.

Postprocess (`stages/postprocess/`): [`AddClassificationsStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/postprocess/add_classifications_stage.py),
[`AddScoresStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/postprocess/add_scores_stage.py),
[`FilterDetectionsStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/postprocess/filter_detections_stage.py), `SerializeStage`, `ValidationStage`, `MLFlowDriftStage`, `TimeSeriesStage`,
[`GenerateVizFramesStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/postprocess/generate_viz_frames_stage.py) (removed with the visualization
use case, in the audit backlog of 2026-11-20).

The two preprocessing stages, the inference directory and the three postprocessing stages linked above went with
the Triton path under ruling D2; each fork model now scores inside a stage of its own, from a committed file.

Output (`stages/output/`): `WriteToKafkaStage`, `WriteToElasticsearchStage`, `WriteToFileStage`,
[`WriteToDatabricksDeltaLakeStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/output/write_to_databricks_deltalake_stage.py) (removed in the audit
backlog of 2026-11-20), `HttpClientSinkStage`, `HttpServerSinkStage`, `CompareDataFrameStage`, `InMemorySinkStage`.

General (`stages/general/`): `MonitorStage`, `TriggerStage`,
[`BufferStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/general/buffer_stage.py) and [`DelayStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/general/delay_stage.py) (both
removed in the audit backlog of 2026-11-20), `RouterStage`, `MultiProcessingStage`, `LinearModulesStage`, and
[`MultiPortModulesStage`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/general/multi_port_modules_stage.py), which went with
the DFP module pipelines under the [repository audit](./13_repository_audit.md)'s ruling D4.

Lineage (`stages/lineage/`): `LineageStampStage`, `CommunityIdStage`, `EnvelopeStampStage`, `EnvelopeValidateStage`,
`CollectorSequenceStage`, `ChainAnchorStage`, `BindingResolverStage`, `EdgeEmitStage`, `WindowSealStage`,
`TotalOrderStage`, `DeterminismStampStage`, `PipelineHealthStage`, `PartitionMergeStage`, `ShardSplitStage` and
`MinimizationStage`. These were added to
support the design in Parts 2, 4 and 5 and are covered in detail there, beside the telemetry stages
under `stages/telemetry/` and the two SIEM stages under `stages/output/`, `SiemWireStage` and `SiemWireSinkStage`.

There is no Splunk sink. Delivery to Splunk goes through Kafka, HTTP Event Collector via
`HttpClientSinkStage`, or a file drop consumed by a forwarder. Part 4 covers the tradeoffs.

#### Modules

Modules are the composable sub-stage unit introduced in 23.03. They are registered with
`@register_module(NAME, NAMESPACE)` from `python/morpheus/morpheus/utils/module_utils.py` and loaded with
`builder.load_module(...)`. The DFP deployment in
[`python/morpheus_dfp/morpheus_dfp/modules/`](https://github.com/nv-morpheus/Morpheus/tree/c6a3b56d/python/morpheus_dfp/morpheus_dfp/modules) was the reference
example of nesting: `dfp_deployment` contains `dfp_training_pipe` and `dfp_inference_pipe`, each of which contains
`dfp_preproc`, `dfp_rolling_window`, `dfp_data_prep`, among others. Module identifiers lived in
[`python/morpheus_dfp/morpheus_dfp/utils/module_ids.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/utils/module_ids.py).
Ruling D4 removed those modules with the rest of `morpheus_dfp`; the reuse evidence reads the stages it measured
from the upstream commit, and the only module left in the tree is the one `DeserializeStage` loads.

---

### Pass 2: The Behavioral Analytics Substrate

#### The feature engineering DSL

`python/morpheus/morpheus/utils/column_info.py` is the most reusable asset in the repository for this
problem. It defines a declarative schema language that compiles to DataFrame operations:

| Class | Behavior |
| --- | --- |
| `ColumnInfo` | Pass-through with dtype enforcement |
| `RenameColumn` | Map an input column name to a canonical output name |
| `CustomColumn` | Arbitrary callable over the DataFrame |
| `BoolColumn` | Map string value sets to boolean (`true_values`, `false_values`) |
| `DateTimeColumn` | Parse to `datetime64[ns]` |
| `StringCatColumn` | Concatenate several columns with a separator |
| `StringJoinColumn` | Join a list-valued column |
| `IncrementColumn` | Per-group running count within a time period |
| `DistinctIncrementColumn` | Per-group count of **distinct** values seen so far |

`DataFrameInputSchema` bundles these with `json_columns` (nested JSON to flatten, handled by
`_json_flatten`) and `preserve_columns` (a regex of columns to carry through untouched). `process_dataframe`
applies the schema.

`IncrementColumn` and `DistinctIncrementColumn` are the behavioral primitives. `DistinctIncrementColumn`
in particular encodes "how many distinct values of this attribute has this entity used so far," which is
the novelty signal that most behavioral detections reduce to.
[`python/morpheus_dfp/morpheus_dfp/utils/schema_utils.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/utils/schema_utils.py)
used exactly this pattern for Azure and Duo:

```python
IncrementColumn(name="logcount", dtype=int,
                input_name=self._config.ae.timestamp_column_name,
                groupby_column=self._config.ae.userid_column_name),
DistinctIncrementColumn(name="locincrement", dtype=int, input_name="location"),
DistinctIncrementColumn(name="appincrement", dtype=int, input_name="appDisplayName"),
```

Note the ordering dependency: both are cumulative and therefore only well-defined given a total order on
rows. Part 5 treats this as a first-class determinism requirement.

#### Schema reference

A {py:class}`~morpheus.utils.column_info.DataFrameInputSchema` names every column the output `DataFrame` will
have. A column in the input that is in neither `column_info` nor `preserve_columns` does not appear in the output;
the exception is a JSON field listed in `json_columns`, which is flattened first, so `column_info` can read the keys
nested inside it. Flattening is its own step: `prep_dataframe` flattens the JSON columns and keeps only the columns the
schema reads, and `process_dataframe` then applies `column_info`. For a JSON field `event` holding an ISO 8601
`timestamp` key:

```python
from datetime import datetime

from morpheus.utils.column_info import DataFrameInputSchema
from morpheus.utils.column_info import DateTimeColumn
from morpheus.utils.column_info import process_dataframe
```
```python
schema = DataFrameInputSchema(json_columns=['event'],
                              column_info=[DateTimeColumn(name='timestamp', dtype=datetime, input_name='event.timestamp')])

df = process_dataframe(schema.prep_dataframe(df).df, schema)
```

The `event` field is flattened into `event.`-prefixed columns, and `event.timestamp` is parsed into a `datetime`
column named `timestamp`. When `name` and `input_name` are the same the column is overwritten; when they differ a new
one is created.

| Argument | Type | Description |
| -------- | ---- | ----------- |
| `json_columns` | `List[str]` | JSON columns to flatten with [`pandas.json_normalize`](https://pandas.pydata.org/docs/reference/api/pandas.json_normalize.html); a key `id` in a field `user` becomes the column `user.id`. Defaults to an empty `list`. |
| `column_info` | `List[ColumnInfo]` | One `ColumnInfo` per output column: renames, type conversions and computed columns. Defaults to an empty `list`. |
| `preserve_columns` | `List[str]` or `str` | Regular expressions naming input columns to carry through unchanged. Defaults to an empty `list`. |
| `row_filter` | `function` or `None` | Called last with the `DataFrame` as its only argument; returns a `DataFrame`. |

Every `ColumnInfo` takes `name` (the output column) and `dtype` (any type string or Python class
[pandas recognizes](https://pandas.pydata.org/docs/user_guide/basics.html#dtypes)). The subclasses add:

| Class | Subclass of | Further arguments |
| ----- | ----------- | ----------------- |
| `CustomColumn` | `ColumnInfo` | `process_column_fn`, called with the whole `DataFrame` and returning the new [`pandas.Series`](https://pandas.pydata.org/docs/reference/api/pandas.Series.html); `input_column_types`, the input columns and `dtype` strings it needs (naming them improves performance). |
| `RenameColumn` | `ColumnInfo` | `input_name`, the original column. |
| `BoolColumn` | `RenameColumn` | `true_values` and `false_values`, the strings read as true and false; `true_value` and `false_value`, what to store instead of `True` and `False` (for example `1` and `0`). |
| `DateTimeColumn` | `RenameColumn` | None. A value with a time-zone offset is converted to UTC; one without is taken as UTC. |
| `StringJoinColumn` | `RenameColumn` | `sep`, the separator a `list` value is joined with. |
| `StringCatColumn` | `ColumnInfo` | `input_columns`, the columns to concatenate; `sep`, the separator. |
| `IncrementColumn` | `DateTimeColumn` | `input_name` holds the timestamps; `groupby_column`, the column to count within; `period`, a [pandas offset string](https://pandas.pydata.org/docs/user_guide/timeseries.html#timeseries-offset-aliases) for the window, `D` by default. |
| `DistinctIncrementColumn` | `RenameColumn` | `groupby_column` (`username` by default), `period` (`D`) and `timestamp_column` (`timestamp`); the count rises only when the value in `input_name` changes. |

For example, five status strings mapped onto one boolean column:

```python
from morpheus.utils.column_info import BoolColumn
```
```python
field = BoolColumn(name="result",
                   dtype=bool,
                   input_name="result",
                   true_values=["OK", "SUCCESS"],
                   false_values=["DENIED", "CANCELED", "EXPIRED"])
```

#### Digital fingerprinting: The per-entity model pattern

DFP is the architectural template to generalize. The flow is:

```text
source -> dfp_preproc -> dfp_split_users -> dfp_rolling_window -> dfp_data_prep
       -> {dfp_training | dfp_inference} -> dfp_postprocessing -> filter -> serialize -> sink
```

`DFPSplitUsersStage` fans a mixed batch into one `ControlMessage` per entity, tagging
`message.set_metadata('user_id', ...)`.

`DFPRollingWindowStage` ([`python/morpheus_dfp/morpheus_dfp/stages/dfp_rolling_window_stage.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/stages/dfp_rolling_window_stage.py)) holds a
`CachedUserWindow` per entity and gates emission on three parameters:

- `min_history` - suppress entities with too little data.
- `min_increment` - suppress entities that have not accumulated enough new records since the last emission.
- `max_history` - either an integer row count or a `pandas.Timedelta` string, in which case only rows
  within `[latest_timestamp - max_history, latest_timestamp]` are retained.

[`python/morpheus_dfp/morpheus_dfp/utils/cached_user_window.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/utils/cached_user_window.py) adds two provenance columns on append:

```python
filtered_df["_row_hash"] = pd.util.hash_pandas_object(filtered_df, index=False)
filtered_df["_batch_id"] = self.batch_count
```

`_row_hash` is used to locate the boundary between already-seen and new rows, and `_batch_id` to select
rows newer than the last training batch. Both are excluded from the serialized output by
[`dfp_inference_pipe.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/modules/dfp_inference_pipe.py) (`"exclude": ['batch_count', 'origin_hash', '_row_hash', '_batch_id']`). For a
lineage-bearing pipeline, that exclusion list should be revisited: `origin_hash` and `_row_hash` are
exactly what a SIEM needs to tie a score back to a source record.

`origin_hash` itself was set in
[`python/morpheus/morpheus/controllers/file_to_df_controller.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/controllers/file_to_df_controller.py) and is a
hash of the source object set, which makes it a usable batch-level provenance token.

`DFPInferenceStage` resolves a per-entity model from MLflow through `ModelManager`/`ModelCache`
([`python/morpheus_dfp/morpheus_dfp/utils/model_cache.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/utils/model_cache.py)), using the format string `dfp-{user_id}` and
falling back to `fallback_user_ids=[self._fallback_user]`. It writes `model_version` into the payload as
`f"{model_cache.reg_model_name}:{model_cache.reg_model_version}"`. That single line is the seed of a
reproducibility envelope; Part 5 expands it.

#### The autoencoder and its output schema

`python/morpheus/morpheus/models/dfencoder/autoencoder.py` implements the tabular autoencoder. What
matters downstream is `get_results`, which returns a DataFrame with, for every feature `ft`:

- `ft` - the original value
- `ft_pred` - the reconstruction
- `ft_loss` - the raw reconstruction loss
- `ft_z_loss` - the loss scaled by a fitted loss scaler, optionally absolute

plus three aggregate columns:

- `max_abs_z` - maximum absolute scaled loss across features
- `mean_abs_z` - mean absolute scaled loss across features
- `z_loss_scaler_type` - `z`, `modz`, or a custom scaler label

This is a per-feature attribution vector for every scored row, not just a scalar anomaly score. It is the
difference between an alert that says "user is anomalous" and one that says "user is anomalous because
`locincrement` is 9.4 standard deviations out while every other feature is nominal." Detection rules in
Part 3 are written against these columns.

Scalers live in `python/morpheus/morpheus/models/dfencoder/scalers.py`: `StandardScaler`,
`GaussRankScaler`, `ModifiedScaler`, `NullScaler`. `preset_numerical_scaler_params` allows a fitted
scaler's attributes to be restored exactly rather than refitted, which matters for reproducibility.

#### Seasonality and the predictive angle

`python/morpheus/morpheus/stages/postprocess/timeseries_stage.py` is the one stage in core that is
genuinely predictive rather than reactive. It bins events per entity at a fixed `resolution`, computes a
periodogram over the binned signal (`to_periodogram`), filters by percentile, inverse-transforms, and
z-scores the residual (`fftAD`). Events whose residual exceeds `zscore_threshold` are flagged.

Two design details are worth copying. First, bin assignment is anchored to an absolute epoch:

```python
def calc_bin(obj, time0, resolution_sec):
    return round((round_seconds(obj) - time0).total_seconds()) // resolution_sec
```

Anchoring to a fixed `time0` rather than to the first observed event makes bin identity independent of
where a replay starts. Second, `hot_start` explicitly controls whether the stage will emit before its
window is satisfied, which is a deliberate choice between latency and stability.

#### Layer coverage already present in the repository

| Layer | What exists | Where |
| --- | --- | --- |
| 1-2 | GPU packet capture off a ConnectX NIC into device memory (removed) | [`stages/doca/doca_source_stage.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/doca/doca_source_stage.py), [`_lib/doca/`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/_lib/doca) |
| 3-4 | Flow assembly and TCP flag features (removed; `TC4FlowStage` computes them now) | [`examples/abp_pcap_detection/abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py) |
| 3 | IP arithmetic and classification | `parsers/ip.py` |
| 3-7 | Zeek log ingestion with typed headers | `parsers/zeek.py` |
| 5-7 | Authentication behavior modeling (removed) | `morpheus_dfp` with Duo and Azure schemas |
| 7 | Subword tokenization to transformer inference (removed; `morpheus.utils.wordpiece` produces the token ids on the CPU) | [`stages/preprocess/preprocess_nlp_stage.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/preprocess/preprocess_nlp_stage.py) |
| 7 | Named entity recognition over logs (removed) | [`examples/log_parsing/`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/log_parsing) |
| 7 | Sensitive information detection, phishing | [`models/inventory`](https://github.com/kj299/Morpheus/blob/main/models/inventory/README.md) (the SID model, moved), `models/phishing-models` (removed) |
| Host | Process, DLL, VAD, and handle snapshots (removed) | [`stages/input/appshield_source_stage.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/input/appshield_source_stage.py) |
| SIEM | Splunk notable event regex parsing (removed) | [`parsers/splunk_notable_parser.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/parsers/splunk_notable_parser.py) |

The PCAP example is the clearest template for layer 3-4 feature engineering. It derives thirteen features
from raw packet fields:

```python
self.features = ["ack", "psh", "rst", "syn", "fin", "ppm", "data_len", "bpp",
                 "all", "ackpush/all", "rst/all", "syn/all", "fin/all"]
```

It builds `flow_id` as `"src_ip:src_port=dst_ip:dst_port"`, rolls timestamps into 60-second bins
(`rollup_time`), aggregates per `(rollup_time, flow_id)`, then merges back to the original row count so
that every input message retains an output. The merge-back-and-sort-by-index pattern preserves input
order, which is the right instinct.

`AppShieldSourceStage` was the host-telemetry analogue: it read per-snapshot plugin output and stamped
`snapshot_id`, `timestamp`, `source`, and `plugin` onto every row, giving a natural composite key. It went
with the ransomware use case under the [repository audit](./13_repository_audit.md)'s ruling D1.

---

### Pass 3: Determinism, Concurrency, and I/O Boundaries

This pass asks a single question: if the same bytes enter the pipeline twice, what can make the output
differ?

#### Sources of nondeterminism

**Intra-stage parallelism.** `launch_options.pe_count` sets the number of processing engines for a node.
Grepping the repository:

| File | Setting |
| --- | --- |
| `stages/inference/inference_stage.py:271` (upstream; removed) | `pe_count = self._thread_count` (defaults to `config.num_threads`) |
| `stages/preprocess/preprocess_base_stage.py:67` (upstream; removed) | `pe_count = self._config.num_threads` |
| `stages/input/kafka_source_stage.py:344` | `pe_count = self._max_concurrent` |
| `stages/general/multi_processing_stage.py:162` | `pe_count = self._max_in_flight_messages` |
| `stages/general/router_stage.py:102` | `engines_per_pe = self._processing_engines` |
| [`stages/doca/doca_source_stage.py:98`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/stages/doca/doca_source_stage.py#L98) (removed) | `pe_count = 1` |
| [`morpheus_llm/stages/llm/llm_engine_stage.py:136`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_llm/morpheus_llm/stages/llm/llm_engine_stage.py#L136) (removed) | `pe_count = 1` |

Any node with `pe_count > 1` processes messages concurrently and emits them in completion order, not
arrival order. Upstream's DFP inference and preprocessing stages, removed here since, had their `pe_count`
lines commented out, which means they ran single-engine. That was a fortunate default and should be treated as a
requirement, not an accident.

**Buffered edges.** `edge_buffer_size` sets `mrc.Config.default_channel_size`. Buffers do not reorder
within a single edge, but combined with multiple engines they make interleaving across parallel paths
unpredictable.

**Batch composition.** (This and the two paragraphs after it describe upstream code the fork has removed; the hazards
are why the fork's own stages are built as they are.) `InferenceStage._build_single` splits an incoming message into batches of
`model_max_batch_size`, dispatches each with a future, and reassembles:

```python
batches = self._split_batches(message, self._max_batch_size)
...
for f in fut_list:
    f.result()
return output_message
```

Reassembly into a single output message preserves order within a message. But batch **boundaries** depend
on how many rows arrived together, which depends on upstream timing. If the model is not batch-invariant,
identical rows can score differently depending on who they were batched with. Triton's dynamic batching
amplified this, and is one of the reasons the audit's ruling D2 removed that path.

**Wall-clock reads.** `DFPPostprocessingStage._process_events` writes
`df['event_time'] = datetime.now().strftime('%Y-%m-%dT%H:%M:%SZ')`. This field varies between runs by
construction. `ElasticsearchController.refresh_client` uses a wall-clock refresh period, and
`DFPInferenceStage` caches models with `self._cache_timeout_sec = 600` and
`self._model_cache_size_max = 10`.

**Model resolution.** `ModelManager.load_user_model` resolves the latest registered MLflow version for
`dfp-{user_id}`, with fallback to `generic_user`. Two runs separated by a retraining event resolve
different models. The 600-second cache means even a single long run can switch models mid-stream.

**Training stochasticity.** `preprocess_training_data` defaults to `shuffle_rows_in_batch=True`, and the
training path sets `dataset.shuffle_batch_indices = True`. `GaussRankScaler` fitting depends on the
sample it sees. Torch and cuDNN kernel selection is nondeterministic unless constrained.

**Input enumeration order.** `fsspec.open_files(files)` in [`modules/file_batcher.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/modules/file_batcher.py) returns objects in
filesystem order, which is not guaranteed stable across object stores or listings.

**Sink concurrency.** `ElasticsearchController.parallel_bulk_write` uses
`elasticsearch.helpers.parallel_bulk`; `WriteToKafkaStage` produces asynchronously with a delivery
callback. Neither guarantees output ordering at the destination.

**Floating point.** GPU reductions in float32 are not associative. The upstream `AddScoresStage` and the autoencoder
loss aggregation can differ in the last bits between runs with different block scheduling. This is
irrelevant until a score sits within a few ULPs of a threshold, at which point it flips the decision.

#### What the codebase already gives you

- `python/morpheus/morpheus/utils/seed.py` provides `manual_seed(seed, cpu_only=False)`, seeding
  `random`, NumPy, Torch, CuPy, and all CUDA devices, and setting
  `torch.backends.cudnn.deterministic = True` with `benchmark = False`.
- `_row_hash` (`pd.util.hash_pandas_object`) and `origin_hash` gave row-level and batch-level provenance in upstream's
  DFP; the fork keeps `origin_hash` in its envelope and derives `event_uid` from it.
- `_batch_id` gave a monotonic per-entity batch ordinal there, and went with it.
- `ControlMessage.set_timestamp`/`filter_timestamp` gives per-message stage timing without touching the payload.
- `Config.freeze()` guarantees configuration immutability once the pipeline is built; `Config.save()`
  serializes it for hashing.
- [`FilterDetectionsController.filter_copy`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/controllers/filter_detections_controller.py)
  used `meta.copy_ranges(true_pairs)`, preserving relative order of surviving rows, where `filter_slice` split
  into multiple messages and changed downstream batching. It went with filter-detections under rulings D2 and
  D10.
- `compute_schema` fixes output types at build time, so column presence and dtype are static.
- `CompareDataFrameStage` and `ValidationStage` exist specifically for golden-file regression, and are
  the foundation of the replay harness in Part 5.

#### The honest summary

Morpheus is a high-throughput streaming inference framework with a strong per-entity behavioral modeling
subsystem and good provenance primitives that are currently used only internally. It is not, out of the
box, a deterministic system. Determinism is achievable, but it is a property you construct through
configuration discipline and a small number of custom stages, not one you inherit.

### Pass 4: What to Reuse, Measured

The three passes above read the upstream pieces; this one ran them. `morpheus_dfp`'s rolling window, training,
writer, inference and postprocessing stages, the identity-provider source stages, `MLFlowDriftStage` and
`TimeSeriesStage` are each named above as building blocks, and the fork built its own paths without recording why.
[`examples/upstream_reuse/evaluate.py`](../../../../examples/upstream_reuse/evaluate.py) drives each one over the
fork's own corpora, or over the upstream sample data where the question is what a source emits, and writes what
happened to `examples/upstream_reuse/artifacts/2026-10-10/upstream_reuse.json`.
`tests/morpheus/determinism/test_upstream_reuse.py` holds every number below to that artifact, and re-checks the
reasons that can be checked without a card, so a reason that stops being true fails a test rather than outliving
its decision.

The run was made without a card. The DFP stages import cuDF when their module loads and declare the GPU as their
only execution mode, and the drift and time-series stages compute with CuPy, so the runner stood pandas in for
cuDF and NumPy for CuPy and called the stages' own methods rather than a pipeline that would refuse them; the
artifact lists each substitution. Three of the defects below stopped the DFP path outright, and the runner
repaired each in place only to measure what came after it, recording each repair beside the defect. None of the
decisions rests on the substitutions: a GPU-only stage is a fact about the stage, and the rest are about what the
stages compute.

| Component | Decision | Measured reason |
| --- | --- | --- |
| `DFPSplitUsersStage` and `DFPRollingWindowStage` | Reject | A CPU-mode pipeline refuses them ("Unsupported execution mode"), and their modules fail to import without a CUDA driver. Over the scored week's 155 events, the upstream inference window emits 155 rows when the week arrives as one batch, 194 a day at a time and 807 an event at a time, scoring one event up to 15 times. One sign-in delivered after a later one raises `Invalid rolling window`, which ends a pipeline. The fork's trackers behind `TotalOrderStage` and `WindowSealStage` keep each entity's history instead. |
| `DFPTraining` and `DFPMLFlowModelWriterStage` | Reject the stages; reuse `AutoEncoder` | Training is not seeded: two runs over one principal's 40 rows give two different weight digests, and two runs after `manual_seed` give one. Under MLflow 3.16.0, the version the fork's CPU lock resolved then, the writer registers 0 of 6 trained models and logs the exception rather than raising it; with that repaired it registers each version at a path the model is not at. `train_dfencoder_models` seeds and calls the upstream `AutoEncoder`, which is the part worth reusing and is already reused. |
| `DFPInferenceStage` and its `ModelManager` | Reject; `TC5ScoreStage`, `ModelManifest` and `DfencoderScorer` stay | The writer names a model `dfp-alice@example_dot_com` and the reader looks up `dfp-alice@example.com`, so 0 of the 5 principals with a registered model is scored by it: all 155 rows are scored by `dfp-generic_user:1`, and no output column says a fallback was used. With the name repaired it resolves whatever is latest. After a second version is registered, the stage already running keeps version 1 for its 600-second cache while a new stage scores version 2, and the same row's `mean_abs_z` moves from 1.6076 to 1.402. Version 1 is trained unseeded, as shipped, so its figure differs on every run, 1.5406 and 1.3501 on two reruns; version 2 follows a seeded training in the same process and does not. Nothing in the stage can pin a version for a window. |
| `DFPPostprocessingStage` | Reject | It overwrites `event_time` with the clock time of detection. Two runs over the same two sign-ins from 1970 wrote two different times from 2026. |
| `AzureSourceStage`, `DuoSourceStage` and `CloudTrailSourceStage`, with their base `AutoencoderSourceStage` | Reject the stages; adopt the Azure field mapping for normalization (#66) | The Azure sample holds 3,239 sign-ins by 20 users and carries all 15 fields the fork's layer 5 stages read, with none of the 4 envelope fields a row needs for a lineage identity. As shipped the stage cannot derive its own features: its column renaming changes 0 of the 15 dotted column names under pandas 2.2.2, so its derivation raises `KeyError`. With that repaired, its location count resets each day for 14 of the 20 users, where the fork's counts are cumulative and the rules depend on that. The CloudTrail sample is an API audit log rather than a sign-in log and carries 5 of the 15. The tree holds no Duo sample, so its mapping is taken from its declared schema and is not measured. |
| `MLFlowDriftStage` | Reject as the health signal (#62) | GPU only. It reads a classifier's `probs` tensor, which no fork stage produces, and raises on the scored rows. Given the scores as that tensor, it logs 5 points at a pipeline batch size of 32 and 1 at 1024 over the same 155 rows, and the first points differ, 0.7381 against 0.7506, so the metric describes the batching. It writes to MLflow rather than to the row and names no model version. Model observability for the health sourcetype comes from `model_version` and `model_fallback_used`, which every scored row carries. |
| `TimeSeriesStage` | Reject as the forecast-residual mechanism | GPU only, and it reads nothing but the timestamp: over the failing optic's hour with a burst of polls added, its detections are identical with the receive levels flattened or reversed. At its defaults its window is 25 bins, and no value among 25 can sit more than 4.899 standard deviations from their mean, under its threshold of 8, so it can never flag anything; over the hour it ran 0 calculations, because it waits for twelve hours on either side. Widened to 81 bins it found an anomalous bin in 29 released messages and flagged 0 of them, because it writes `ts_anomaly` from the window's first rows by position rather than from the message's own. R-P-L1-004's per-port fit stays. |

What is reused is therefore narrower than the guide's first passes suggested, and it is the part that held up when
run: the `dfencoder` `AutoEncoder`, trained by the fork with a seed and pinned by a digest; `manual_seed`; and the
Azure sign-in fields as the target of normalization. Every defect above is in the upstream code and is recorded here as
found, not repaired in the fork; reporting them upstream is separate work.

---

## Part 1: Reference Architecture for Layers 1-7

### Shape of the deployment

Three tiers:

```text
Tier 1  Collectors            Tier 2  Morpheus                  Tier 3  SIEM
------------------            ---------------------------       ---------------
L1/L2 SNMP, LLDP, NAC   -->   segment_l12  ---\
L3/L4 NetFlow, IPFIX    -->   segment_l34  ----\
L5   auth, VPN, RDP     -->   segment_l5   -----+--> segment_fuse --> Kafka --> Splunk
L6   TLS, JA4, certs    -->   segment_l6   ----/                       |
L7   HTTP, DNS, SaaS    -->   segment_l7   ---/                        +--> graph store
Identity/asset context  -->   (enrichment lookups)                     +--> object store
```

Tier 1 is not Morpheus. Collectors normalize into a common envelope (Part 2) and publish to one Kafka
topic per telemetry class. Morpheus consumes with `KafkaSourceStage`.

Tier 2 is a Morpheus pipeline with one segment per layer group plus a fusion segment. Use
`add_segment_edge` rather than a single flat linear pipeline: segments are the natural isolation boundary,
they let each layer run at its own parallelism, and they let you restart one layer's processing without
disturbing the others.

Tier 3 receives two distinct streams: scored events, and lineage edges. Keeping them separate matters
because they have different volumes, different retention needs, and different acceleration strategies.

### Per-layer pipeline pattern

Every layer segment follows the same seven-step shape, which is the DFP pattern generalized beyond users:

1. **Ingest** - `KafkaSourceStage` or `HttpServerSourceStage`.
2. **Normalize** - a `DataFrameInputSchema` built from `column_info` primitives, applied through
   `process_dataframe`. This is where `json_columns` flattening and dtype enforcement happen. Status:
   {py:mod}`~morpheus.utils.collector_schemas` holds a reader for every input class but the layer 3 flows, among
   them the layer 5, 6 and 7 feeds (Microsoft
   Entra ID sign-in records, Zeek `ssl.log` with `x509.log`, `http.log` and `dns.log`, the Microsoft 365 unified audit
   log, Windows System Monitor events 1 and 7), and IPFIX flows reach layer 3 through `FlowRecordNormalizeStage`, which keeps the collector's sequence
   across a restart; `examples/behavioral_analytics/fixtures/` holds each feed's format and the test that it
   normalizes to the committed sample.
3. **Key and stamp** - a custom stage that computes the entity key, the deterministic `event_uid`, and
   the lineage identifiers (Part 4). Declare these in `_needed_columns`.
4. **Window** - `DFPRollingWindowStage` or an analogue, keyed on the layer's entity, with `max_history`
   expressed as a duration. Status: the analogue, because the upstream stage re-emits history depending on the
   batching and stops on a late row (Pass 4); the fork's trackers behind `TotalOrderStage` and `WindowSealStage`
   hold it.
5. **Feature derivation** - a second `DataFrameInputSchema` using `IncrementColumn` and
   `DistinctIncrementColumn` for novelty, plus `CustomColumn` for layer-specific ratios.
6. **Score** - `DFPInferenceStage` against a per-entity autoencoder, a shared model scored from a committed
   file, or `TimeSeriesStage` for periodicity. Layers with high entity cardinality and low per-entity
   volume should use a shared model with the entity as a categorical feature rather than one model per entity.
   Status: `TC5ScoreStage` with a pinned manifest scores in place of `DFPInferenceStage`, and `TimeSeriesStage`
   is not used, each for the reasons Pass 4 measured. The two shared models score from the model inventory in
   `TC4AbpScoreStage` and `TC7SidScoreStage`; `TritonInferenceStage`, the way upstream served one, went under the
   audit's ruling D2.
7. **Emit** - `SiemWireStage`, which renders each row as the SIEM event, then `SiemWireSinkStage`, which writes it to a
   file or a Kafka topic.

### Where "predictive" actually comes from

Behavioral analytics as usually deployed is retrospective: it scores an event that already happened.
Four mechanisms in this architecture make it forward-looking, in increasing order of ambition:

1. **Reconstruction error as a leading indicator.** An autoencoder trained on an entity's normal behavior
   starts producing elevated `mean_abs_z` during the reconnaissance and staging phases of an intrusion,
   before the action-on-objective. The signal exists earlier than any signature fires. Capturing it
   requires alerting on the *trajectory* of `mean_abs_z`, not a single crossing.
2. **Velocity and acceleration features.** For each entity, maintain the first and second differences of
   `mean_abs_z` across consecutive windows. A large positive second difference is drift becoming a spike.
   These are `CustomColumn` computations over the rolling window.
3. **Forecast residual.** `TimeSeriesStage` already computes the difference between an entity's observed
   binned activity and the reconstruction of its dominant periodic components. Feeding the forecast
   itself, not just the residual flag, into the SIEM lets you alert on "this entity is projected to exceed
   its envelope in the next window." Status: built twice, neither through `TimeSeriesStage`. For layer 1 optics,
   {py:class}`~morpheus.stages.telemetry.tc1_forecast_stage.TC1ForecastStage`'s linear extrapolation to the optic's
   floor, which R-P-L1-004 reads. For every other trajectory,
   {py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` fits a line through the current rising run
   and writes the next window's value and, given the level a rule fires at, the windows until it is reached; the
   DNS and HTTP trajectories carry the days to R-B-L7-001's and R-D-L7-005's floors. No fork stage uses
   `TimeSeriesStage`, and Pass 4 records why none should: it reads only timestamps, cannot reach its own threshold
   at its defaults, and flags the wrong rows when it does.
4. **Cross-layer precursor chains.** The highest-value predictive signal is ordinal: an entity that shows
   a layer 3 scanning pattern, then a layer 5 authentication anomaly, then a layer 7 data access anomaly,
   within a bounded interval. No single layer's score need cross a threshold for the chain to be alarming.
   This requires the lineage substrate in Part 4 and is where most of the detection value sits.

---

## Part 2: Telemetry Class Requirements

The **Required fields** each class lists below are the design's minimum. The columns the shipped readers and
pipelines take, with their types, units and which are required, are in the
[collector contract](https://github.com/kj299/Morpheus/blob/main/examples/behavioral_analytics/collector_contract.md),
which is rendered from `input_contracts.json` and is the list to build a collector against.

### The universal envelope

Every record from every layer must carry the same fourteen fields before it reaches Morpheus, except the three the
pipeline stamps (`ingest_time`, `event_uid`, `entity_key`) and `telemetry_class`, which the segment names. Collectors
that cannot produce them must be fixed at the collector, not patched in the pipeline; patching in the
pipeline is how lineage silently breaks.

| Field | Type | Requirement |
| --- | --- | --- |
| `schema_version` | string | `<class>.v<major>`, for example `tc1.v1`: the class the record is held to and the major version of its contract. Changing a field's meaning requires a major bump. |
| `telemetry_class` | string | The class, as the segment writes it: `tc1`, `tc2_mac`, `tc7_dns`. This guide's TC-0 to TC-7 are the families those classes belong to, and no record carries them. |
| `collector_id` | string | Stable identifier for the collecting agent or sensor. |
| `collector_seq` | uint64 | Strictly monotonic sequence per `collector_id`. This is the tiebreaker that makes ordering total. |
| `observed_time` | timestamp, UTC, nanoseconds | When the sensor saw the event. |
| `event_time` | RFC 3339 UTC string on the wire, nanoseconds in the pipeline | When the event occurred, if the source reports it. Defaults to `observed_time`. The two representations are one field at different points; see [The event time wire format](#the-event-time-wire-format). |
| `ingest_time` | timestamp, UTC | Set at the Morpheus source. Never used in a detection rule. |
| `clock_source` | enum | `ptp`, `ntp_disciplined`, `ntp_undisciplined`, `unsynchronized`. |
| `clock_offset_ms` | float | Last measured offset. Records above a configured bound are quarantined, not dropped. |
| `sampling_policy` | string | `full`, `1:N`, `adaptive:<params>`. Required for any rate-based feature to be interpretable. |
| `origin_hash` | string | What identifies the record at its source, as the source gives it and readable, for example a sign-in's GUID or `device/port@time`. Despite its name it is never a digest the collector invents. |
| `event_uid` | hex string | Deterministic per-event identity. Construction in Part 4. |
| `entity_key` | string | The primary behavioral subject for this telemetry class. |
| `site_id` / `tenant_id` | string | Physical and logical scoping. |

`entity_key` and `osi_layer` are stamped by
{py:class}`~morpheus.stages.lineage.envelope_stamp_stage.EnvelopeStampStage`, placed at the tail of each
class's segment. The layer is a constant for the class; the entity columns are named per class, because the
subject differs by layer -- a port at layer 1, a MAC at layer 2, a principal at layer 5. A row missing any
part of its key carries no key rather than a partial one, on the same rule
{py:mod}`~morpheus.utils.entity_key` applies everywhere else. Where a class already composes `entity_key`
for its own state, as the TC-1 stages do, the stage leaves it alone and stamps only the layer.

Two rules govern the envelope. First, `ingest_time` must never appear in a detection rule or a feature.
Second, when a field is unavailable it must be explicitly null with a reason code, never defaulted to a
plausible value; a defaulted value is indistinguishable from an observed one three months later during an
investigation.

The first rule needs a corollary the guide originally left out, and the omission was a real defect rather
than a wording gap. Trusting `event_time` in a rule is right; trusting it to drive a stage's own expiry is
not, because a stateful stage expires against it. A device whose clock is wrong by years reports a time
years ahead, and one such row drives the idle horizon past every open binding at once, closing all of them
and destroying the attribution for that window. The bound cannot be the wall clock: comparing event time
against the time of day would make a replay of last week's data expire everything on sight, and would make
one corpus produce different output depending on when it was run. The reference that keeps replay honest is
the stream's own progress, so a time further ahead of everything seen so far than any operational gap could
explain is refused, the row carries no per-entity features, and the stage reports how many it refused.
{py:mod}`~morpheus.utils.event_clock` implements this, and every stage that keeps event-time state takes `max_clock_skew_seconds`:
`TC1BindingStage`, `TC2BindingStage`, `TC2AuthStage` and `TC5SessionStage` from the start, since step 11
`TC1NormalizeStage`, `TC1RateStage`, `TC1OpticalStage`, `TC1ForecastStage`, `TC1FlapStage`, `TC1ChangeStage`,
`TC2CardinalityStage`, `TC2BaselineStage` and `TC2ArpStage`, since step 15 `TC1DeviceStage`, and since the repository
research pass of 2026-10-24 the stateful TC-3 to TC-7 stages and `WindowSealStage`, as every stateful stage added since does. All but the two binding
stages write `clock_refused` on the row they refused, which the pipeline's health record counts. The guard is a bound
on how far a row may run ahead of the rows believed before it, and the first row believed seeds it. The total order
ahead of these stages puts a row from a clock nobody set, reading 1970 or 1993, first of all, so a time from before
2001 holds the clock only until a later one arrives. A first row from a clock running *ahead* is not caught here but
by `EnvelopeValidateStage`, which quarantines a collector on the offset it reports.

The guard has a property worth knowing before it is tuned. Its reference is the stream's own progress, so a stream
that genuinely goes quiet for longer than the bound is refused when it resumes. Until 2026-12-26 it was refused from
then on, since only a believed row moves the reference. Now the reference follows once the refused times have moved
forward together sixty-four times, clearly outnumbering the rows that still fit the old one, and are no more than 400
days ahead. Those first sixty-four moments still carry no per-entity features, and a stream slower than that, a port
polled once a month under a one-day bound, waits as long as they take. The bound is therefore still a statement about
the longest real gap a class's stream can have, not about how wrong a clock can be, and a class with a long natural
silence needs a bound longer than it. A clock wrong by more than 400 days never moves the reference, however much its
collector sends.

**Validation, quarantine and health.** The envelope's two rules are enforced, not only stated.
{py:class}`~morpheus.stages.lineage.envelope_validate_stage.EnvelopeValidateStage`, at the head of each class's
segment, stamps `ingest_time` from the pipeline's own clock where the record has none; checks that every field
a collector owes (ten of those above, and `site_id` where the class has a site) is present, or null with a reason code in `envelope_null_reasons`, and marks a record that is neither
`envelope_valid=false` with the defects listed in `envelope_defects`; fills `event_time` from `observed_time` where
the source reports none; and takes a record out of the stream when its `clock_source` is `unsynchronized` or its
`|clock_offset_ms|` exceeds `max_offset_ms`, a second by default. A quarantined record is sent to
`morpheus:quarantine` with `quarantine_reason`, not dropped: its collector's clock is what is wrong, and once that
is fixed the record can be replayed. An envelope defect does not quarantine a record; it is still scored, and
counted.
{py:class}`~morpheus.stages.lineage.collector_sequence_stage.CollectorSequenceStage` checks `collector_seq` after
the total order, writing `collector_seq_gap` and `collector_seq_regressed`.
{py:class}`~morpheus.stages.lineage.pipeline_health_stage.PipelineHealthStage`, behind the sealer on its own
branch, writes one `morpheus:health` record per window, collector, class and tenant -- rows, refusals, keyless
and unpaired rows, abandoned exchanges, late rows, unresolved bindings, saturated counts, fallback scores, sequence
gaps, the largest sensor-to-pipeline lag and the reported offsets -- and measures the row count against the same
feed's own thirty-day peak. A row that arrives after its window sealed carries `window_complete=false` and goes to
`morpheus:late` rather than to the detections' index, and every detection's base search reads
`window_complete=true` but R-D-L2-004's and R-P-L3-005's. TC-0 context records carry `tenant_id` and no other envelope field: a context version is
dated by the source of record, not observed by a collector.

### TC-1: Physical

**Entity key:** `site_id:device_id:port_id`

**Sources:** SNMP interface tables, optical transceiver diagnostics, LLDP and CDP neighbor tables,
structured cabling and patch-panel inventory, out-of-band management controllers, and for physical
security, badge readers and rack door sensors.

**Required fields, as the stages read them:** `site_id`, `device_id` and `port_id` for the key; `admin_status`,
`oper_status`, `link_speed_bps`, `duplex`; `transceiver_serial`, `transceiver_type`, `optical_tx_dbm`,
`optical_rx_dbm`; the raw monotonic counters `crc_errors`, `symbol_errors`, `input_discards` and
`output_discards`, and the 64-bit octet counters `if_hc_in_octets` and `if_hc_out_octets`, with `uptime`
(`sysUpTime`, in hundredths of a second) and `if_last_change` beside them; `lldp_neighbor_chassis_id`,
`lldp_neighbor_port_id`; `poe_draw_watts`. Of these, `admin_status`, `duplex` and `poe_draw_watts` are required by
this design and read by no shipped stage yet. The octet counters are the 64-bit `ifHCInOctets` and
`ifHCOutOctets`, never the 32-bit `ifInOctets`, which wraps in under four seconds at ten gigabits and would leave
a five-minute poll measuring nothing.

Counters arrive as **raw monotonic totals with `sysUpTime` beside them**, not as deltas.
{py:class}`~morpheus.stages.telemetry.tc1_normalize_stage.TC1NormalizeStage` differences them in the pipeline
and emits `crc_errors_delta`, `symbol_errors_delta`, `input_discards_delta`, `output_discards_delta`, the two
octet deltas and `interval_seconds`, with `counter_wrapped`, `counter_reset` and `sample_out_of_order` flags that tell a 32-bit
wrap from a device reboot. A collector that subtracted first would be subtracted from twice. Differencing needs
the previous sample, which makes it stateful, and state at the collector is state to be replicated, aged,
and lost on restart; keeping it in the pipeline leaves the collector a stateless poller.

**Identity is anchored to what the hardware reports about itself.** The port key is `site_id:device_id:port_id`,
composed from the names the poller reports, and a name is configuration: an operator renames `Gi1/0/5` to
`uplink-core-2`, a switch is re-hostnamed when it moves rack. Given `port_anchor_column` (the `ifIndex`) and
`device_anchor_column` (the chassis serial), `TC1NormalizeStage` and `TC1BindingStage` key the port on the names
its anchors were first seen with, so a rename keeps the port's key, its counter history and its binding, and
`reported_entity_key` and `identity_renamed` carry the rename beside it. The telemetry corpus renames the failing
cable's port at minute thirty-five; with the anchor R-B-L1-005 fires on it from minute forty-five, and without it
the renamed port's error-rate history is not mature again before the hour ends and the rule never fires. Two limits
remain (gap G39, narrowed). An `ifIndex` that a device reassigns at boot merges two ports' histories, so the anchor
is for an estate that persists it and is not passed otherwise. And the layer 2 collectors report the name the
switch reports now, so after a rename their `port_key` meets layer 1's `reported_entity_key`, not its `entity_key`.
Placed here it also inherits the pipeline's determinism controls: the stage is single-engine and shards
by device (control 4), and it processes rows in the order given, flagging a sample that arrives out of
order rather than reporting the negative delta a naive subtraction would produce. A wrap and a reboot are
indistinguishable in the counter alone, so `sysUpTime` is what separates them; without it the stage emits
no delta rather than guessing, because either guess would read like a measurement.

**Behavioral features:** `DistinctIncrementColumn` over `transceiver_serial` per port catches hardware
substitution. `DistinctIncrementColumn` over `lldp_neighbor_chassis_id` catches topology change. Optical
power deviation from a per-port rolling baseline catches both degradation and physical tapping. Link
flap count per interval catches instability that often precedes a layer 2 loop. The error rate against the
port's own peak catches a cable or connector going bad, and traffic against the port's own peak and trough
catches a port moving what it never has, or losing whatever was on it.

The two novelty features ship as
{py:class}`~morpheus.stages.telemetry.tc1_change_stage.TC1ChangeStage`, described below. An earlier stage
counted distinct values per calendar period, and a change from the last poll before a period boundary to
the first poll after it read as one distinct value on each side and went undetected. Comparing each poll
with the port's previous value has no boundary to hide behind, so the period-bucketed stage was removed
on 2026-10-24 under the repository audit's ruling D5.

Optical power deviation ships as {py:class}`~morpheus.stages.telemetry.tc1_optical_stage.TC1OpticalStage`
over {py:mod}`~morpheus.utils.optical_baseline`. The baseline is the median of the port's own prior
readings inside a trailing window, which is the only reference that generalizes: an absolute threshold
loose enough not to alarm on a long span is loose enough to miss a tap on a short one. The median rather
than the mean because optical diagnostics report an occasional wild value, and prior readings rather
than all of them because a sample included in its own baseline damps the very step it should expose.

{py:class}`~morpheus.stages.telemetry.tc1_change_stage.TC1ChangeStage`, over
{py:mod}`~morpheus.utils.value_novelty`, is the answer to the period boundary above, and it is the one
to reach for when the question is whether an identifier changed. It holds the previous value per port
and compares, so there is no bucket for a change to fall across: a substitution is detected the moment
the new value arrives, whether the samples are a minute or a year apart. It reports two things
separately, because they are separately actionable. `<name>_changed` is whether the value differs from
the previous sample, which is the alerting signal. `<name>_first_seen` is whether the port has ever
reported that value before, which distinguishes an optic that has never been in this cage from one
rotated back in after maintenance. Both are null on a port's first sample, which establishes what
normal looks like rather than being an event, so a rule matching `== True` never fires on a port's
first appearance. Returning to a previous value counts as a change, deliberately: A to B to A is two
substitutions, and swapped out and swapped back is a more interesting sequence than simply changed.

The period-bucketed counts remain useful as a measure of how much churn a port saw inside a period, but
for change detection they are superseded. `changed` has no blind spot at all; the only bound left is on
`first_seen`, whose recall set is finite, so a value evicted after many others reads as first seen
again. That errs toward over-reporting novelty, which is the safe direction for a signal meant to
surface the unexplained.
Note that the baseline follows the link, so a step is a transient signal: once half the window has
rolled past the last pre-step reading the deviation returns to zero, because a median turns as soon as
half the retained samples sit on the new level. A degradation slower than the window is invisible
because the baseline drifts down with it. Catching that needs a commissioning value to
compare against, which is inventory context: the network kinds of TC-0, attached by
{py:class}`~morpheus.stages.telemetry.tc0_network_stage.TC0NetworkStage`, carry it, and R-D-L1-010 reads it.

Where the baseline asks how far the level sits from what it was,
{py:class}`~morpheus.stages.telemetry.tc1_forecast_stage.TC1ForecastStage` over
{py:mod}`~morpheus.utils.optical_forecast` asks where it is going: a line fitted through the port's readings
over a trailing week, its slope in decibels per day, and the day that line meets the floor the optic's data sheet
gives, supplied to the stage per transceiver type. It publishes a projection only where the readings sit on the
line, since a tap's step tilts a fitted line steeply and is reported `nonlinear` instead, and only where the
slope stands several of its own standard errors clear of flat, since a dozen readings of a healthy optic fit a
line whose slope is whatever the noise leaned. A replaced optic starts the port's history over. That is what
R-P-L1-004 reads, and it is the slow degradation the baseline cannot see.

Link flap counting ships as {py:class}`~morpheus.stages.telemetry.tc1_flap_stage.TC1FlapStage` over
{py:mod}`~morpheus.utils.link_flap`, and the reason it is not a status comparison is worth stating: a
port that drops and recovers inside one sixty-second polling gap shows the same `oper_status` at both
polls, so a diff calls the flapping port stable. `if_last_change` is what closes that, since the
device records the transition even though no poll saw it. Every count is consequently a lower bound,
because the device retains only the most recent transition and a port that flapped nine times between
polls still reports two. A floor is the right shape for this signal: an under-counted flapping port is
still flagged, whereas an interpolated estimate would put a number nobody measured in front of an
analyst. Devices report the field relative to their own uptime, so a Tier 1 collector has to normalize
it to an absolute time; a value that goes backwards is read as a device restart, which is counted as a
transition and labelled so a planned reboot can be excluded by rule rather than silently inflating the
count. R-D-L1-003 excludes it, and the `Device restart` report gathers the same labels beside the device's own
restart into one row per device, since a switch that restarts reports a reset on every port and is one event.

Rates ship as {py:class}`~morpheus.stages.telemetry.tc1_rate_stage.TC1RateStage`, after the normalize stage. A
delta is not a feature on its own: forty CRC errors is a quiet hour on one link and a failing cable on another, and
a delta over ninety seconds is not comparable with one over sixty. The stage divides each delta by the interval it
covers, giving `error_rate` (CRC and symbol errors a second), `discard_rate`, `bits_in_per_second`,
`bits_out_per_second`, their sum `bits_per_second`, and `utilization`, the busier direction against
`link_speed_bps`, since a full-duplex link carries its speed each way. Each port's rates are then measured against
its own history with {py:mod}`~morpheus.utils.bucket_peak`, the tracker the layer 2 and 3 baselines use: the
error rate against the highest five-minute peak the port has reached, as `error_rate_step`, which R-B-L1-005 reads;
the traffic against both its highest and its lowest period, because a port departs from itself in two directions,
which R-B-L1-007 reads. A port whose quietest period was zero never reads as silent, which is right for a desk port
that empties every night. Traffic has a time of day, so by default its history is kept per port per UTC hour
(`volume_seasonality="hour_of_day"`) and nine o'clock is measured against earlier mornings at nine; errors are not seasonal
and are measured against the whole history. Discards travel as context without a history, because they are
congestion as often as fault and a rule on them alone would page on every busy afternoon. A rate is null where the
delta does not measure the interval -- a reset, whose delta covers the uptime, or a sample out of order. A
restart therefore does not read as a burst on every port of the switch, and a null rate enters no history.

**A link has a key of its own.** The normalize stage writes `link_key`, the port's key and its LLDP neighbour's
chassis and port, joined with `|` in sorted order so a link is named the same whichever end describes it -- where
the neighbour's LLDP identity and its own port key are the same strings. They usually are not: LLDP reports a
chassis MAC or a system name and an interface description, and the poller names the same port by its own
host name, so each end of a link carries a key of its own and `Topology - LLDP adjacency` writes both to the
`lldp_adjacency` lookup. Resolving the two into one link needs the mapping from LLDP identity to poller name, which
is TC-0's to supply. A port with no neighbour carries a null link rather than a link to nobody.

**A switch or router is an entity of its own: the `tc1_device` sub-class.** A port key carries its device only
as the middle segment, so a restart surfaced once per port and a configuration push nowhere at all. The device's
own poll is keyed `site_id:device_id`, which is the port key with the port taken off, and carries `sys_uptime`
(`sysUpTime`, in hundredths of a second), `running_config_hash` (a digest of the running configuration -- not
`config_hash`, which is the pipeline's own provenance), `cpu_util`, `mem_util`, `route_count`, `bgp_peer_count`
and `syslog_rate`. {py:class}`~morpheus.stages.telemetry.tc1_device_stage.TC1DeviceStage` derives four things
from it. A restart, `device_rebooted`, read from the uptime alone exactly as the counter normalization reads it --
an uptime that went backwards, or advanced by less than the time between polls, unless the 32-bit `TimeTicks`
counter itself rolled over. The two therefore never disagree about whether a device came up. Restarts per period,
`device_reboots_in_bucket`, measured against the most any earlier period inside thirty days held with
{py:mod}`~morpheus.utils.bucket_peak`, and `device_reboot_rising_buckets`, how many periods in a row ending at this
one each held more restarts than the one before, which is the trajectory R-P-L1-009 reads. A configuration change,
`config_changed` and `config_first_seen` from {py:mod}`~morpheus.utils.value_novelty` as the port identifiers have
them, with `config_change_in_window` saying whether the change landed inside the estate's change window -- a pair
of UTC clock times the estate declares, null where it has declared none, which R-D-L1-008 reads. And
`route_count_delta`, the routing table's change since the device's last poll, which travels as context on the other
two and fires nothing of its own. The gauges are carried and not yet read by any rule. Device rows go on the
`morpheus:score:l1` stanza beside the port rows, as a second variant of its contract.

**Cadence:** 30 to 60 seconds for counters, event-driven for state transitions.
**Cardinality:** thousands to low tens of thousands of ports. Low enough for per-port models.
**Retention:** 13 months. Physical changes are investigated long after the fact.

**Honest note:** layer 1 rarely produces a standalone detection worth paging on. Its value is almost
entirely as a lineage anchor: it is the only layer that ties a MAC address to a physical location. Build
it for that, and treat any detection value as a bonus.

### TC-2: Data Link

**Entity key:** `mac_address`; `site_id:switch_id:port_id` for a port, and `site_id:vlan_id` for a VLAN

**Sources:** switch MAC address tables, 802.1X and RADIUS accounting, ARP tables, DHCP server leases,
wireless controller association logs, spanning-tree topology change notifications, NAC posture decisions.

**Required fields:** `mac_address`, `oui`, `vlan_id`, `switch_id`, `port_id`, `bind_start`, `bind_end`,
`dot1x_identity`, `dot1x_result`, `eap_method`, `auth_vlan_assigned`, `wireless_ssid`, `wireless_bssid`,
`wireless_rssi`, `stp_topology_change_count`, `arp_sender_ip`, `arp_sender_mac`, `arp_target_ip`,
`arp_operation`; and for the binding stage, the source's own word on a binding where it gives one -- a trap's
removal, an accounting stop, a DHCP release.

An earlier version of this section keyed a second entity on `site_id:switch_id:port_id:vlan_id`. No stage ever
stamped it and no rule read it: a port carries the same behaviour whichever VLAN a frame is tagged with, and what a
VLAN does is a property of the segment, not of one port's slice of it. It is gone, and the two keys above are what
the stages write -- `port_key` on every per-port count and `vlan_key` on every per-VLAN one. The four columns
remain what a MAC address is bound *to*, which is the binding stage's target rather than an entity with behaviour.

**Behavioral features:** count of distinct MAC addresses per port over a window catches unauthorized
hubs and switches. Count of distinct ports per MAC, `ports_per_mac`, is how many ports one address was seen
on inside the window; the ratio of gratuitous ARP replies to total ARP, `gratuitous_arp_ratio`, is the share
of one sender's ARP that was unprompted. Both are emitted and no shipped search reads either: R-D-L2-004
reads a MAC in two places from the closed bindings, and R-D-L2-003 reads the claimant count, as the
[Features without a rule](#features-without-a-rule) table in Part 6 records. Time-to-authorize distribution
per port catches 802.1X bypass attempts. OUI novelty per VLAN catches unmanaged device introduction.

The three cardinality features among those ship as
{py:class}`~morpheus.stages.telemetry.tc2_cardinality_stage.TC2CardinalityStage` over
{py:mod}`~morpheus.utils.distinct_window`, which is one primitive asked with the entity and the value
swapped around. Two details are worth knowing before writing a rule against them. The current sample is
counted inside its own window, so a threshold trips on the row that crosses it rather than the row
after. And each entity has a sample cap, because a MAC flood is simultaneously the condition the
per-port count exists to notice and the condition that would exhaust memory; when the cap binds, the
count becomes a lower bound and the row is marked saturated, so a floor is never mistaken for the
figure. The per-port counts key on `site_id:switch_id:port_id`, since an interface name alone repeats on
every switch in the estate, and the per-VLAN count on `vlan_key`, `site_id:vlan_id`, since VLAN 10 at one site is
not VLAN 10 at another; counted by the number alone, two sites' vendors pooled into one segment that exists
nowhere. `ouis_per_vlan` is measured against the VLAN's own history by the same
{py:class}`~morpheus.stages.telemetry.tc2_baseline_stage.TC2BaselineStage` that measures the per-port MAC count,
asked a second time with `entity_column="vlan_key"`, and R-B-L2-006 reads its step: a vendor the segment has never
carried. A third camera on the camera VLAN is a new device and not a new kind, and does not step.

The same novelty is kept per port as well, because a VLAN's history is a hundred desks' and a vendor new to one
desk is no news to the segment. `oui_first_seen_on_port` is whether the port has ever carried the vendor in
`mac_oui`, the first three octets of the address unless the collector supplied the OUI itself, from
{py:mod}`~morpheus.utils.value_novelty` with every MAC of one walk measured against the port as it stood before
that walk. It is null on a port's first walk, which establishes what the port carries rather than being an event,
and it is R-C-003's second step. The closed binding carries `oui` too, derived from the MAC where the walk did not
supply it, so a binding names the vendor of the device it bound.

Note that these three do not shard alike. Counts per port and per VLAN shard cleanly by switch, but
distinct ports per MAC needs every sighting of a MAC to reach one instance, which sharding by switch
breaks; run it unsharded or shard it by MAC.

The remaining two ship as {py:class}`~morpheus.stages.telemetry.tc2_arp_stage.TC2ArpStage` and
{py:class}`~morpheus.stages.telemetry.tc2_auth_stage.TC2AuthStage`.

ARP is scored as a *proportion* rather than a count ({py:mod}`~morpheus.utils.ratio_window`), because a
count of gratuitous replies mostly measures how chatty a host is. The share of one sender's ARP that is
gratuitous does not, and it is what separates a device announcing itself after a failover from one
flooding announcements to overwrite a neighbor's cache. No ratio is published until the window holds
`min_denominator` events, since one gratuitous packet out of one reads as 1.0 and means nothing. The
same stage computes the distinct MACs claiming each sender address, which is the condition R-D-L2-003
names; it marks rows whose sender is in the HSRP and VRRP exclusion list rather than dropping them, so
the exclusion is visible to the rule rather than silently applied.

**A correction to the field list above:** it previously omitted `arp_target_ip`. A gratuitous ARP is
defined by the sender and target protocol addresses being equal, so the feature this section asks for
was not computable from the fields it required. The field has been added.

Authorization timing ({py:mod}`~morpheus.utils.session_timer`) pairs each exchange's start with its
outcome per supplicant on a port, rather than per port. A port is routinely shared -- multi-domain seats
a phone and a workstation on one interface -- and pairing per port lets one device's outcome close
another device's exchange. Both tails of the distribution mean something: slow is a supplicant retrying, a RADIUS
server under load, or credentials being guessed, and very fast can be a replayed success. The most
useful case is neither tail, though. An outcome arriving with *no exchange in front of it* is what a
bypass looks like from the switch, since MAC authentication bypass and a device bridged behind an
already authorized supplicant both produce authorization without anybody authenticating; that row is
flagged `auth_unpaired` rather than left as a null elapsed time, which would read as missing data
instead of as an event. The attempt count travels with the timing, because a success after three
retries is not a first-time one and timing from the last attempt alone would hide the two before it.

The tails are measured against the port, not against a constant. `TC2AuthStage` keeps each port's timed exchanges
over a trailing thirty days with {py:mod}`~morpheus.utils.transfer_envelope`, the quantile tracker layer 4 uses,
and writes `auth_elapsed_p99`, the port's 99th percentile before this exchange, `auth_elapsed_ratio`, this
exchange's time against it, and `auth_elapsed_samples`. Below `baseline_min_samples` prior exchanges, a hundred by
default, the ratio is null: a distribution needs enough exchanges to have a tail. Below a hundred samples the 99th
percentile is the slowest exchange seen, so a ratio of two is twice the worst the port has done. R-B-L2-007 reads
the slow tail with three attempts or more, and R-B-L2-008 the fast one, a success in a tenth of the port's 99th
percentile or less; unpaired outcomes carry no elapsed time and are R-D-L2-005's. A desk port reauthenticating every fifteen
minutes reaches a hundred exchanges in about a day, so the rules are quiet for a port's first day by construction.

**Cadence:** event-driven, with a periodic full table snapshot every 5 minutes for reconciliation.
**Cardinality:** tens of thousands to low hundreds of thousands of MAC addresses.
**Retention:** 13 months for bindings, 90 days for raw ARP.

**Critical requirement:** every binding record must carry both `bind_start` and `bind_end`. A binding
without an end time cannot be used in a time-bounded join, which makes layer 2 unusable as a lineage hop.
Emit an explicit end record on expiry rather than relying on the next binding's start.

{py:class}`~morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage`, over
{py:mod}`~morpheus.utils.binding_closer`, is where that end comes from, because nothing upstream supplies
it: a switch MAC table reports what is bound now, accounting stops go missing, and releases are advisory. Eight things
end a binding and only the first two are facts. An **explicit** stop states the end. A **grant** states it in
advance: a DHCP server's acknowledgement hands an address to a MAC for a stated term, so the lease lasts until the
term runs out however long the client stays silent, a renewal extends it, and it ends `granted` when the term runs
out unrenewed -- unless a release ends it sooner, or the address is handed to another MAC, which ends it at the
earlier of the term and the new grant. A **displacement** means the key was seen elsewhere later, so the binding
ended somewhere between the two sightings. A **conflict** means the key was seen elsewhere *at the same instant*, so
neither sighting precedes the other and the two bindings overlap by one tick. Both of these carry `bind_gap_ns`, the
interval between the last sighting here and the sighting elsewhere, and that number rather than the reason is what
tells a spoofed or duplicated MAC from a device that moved: a conflict is the limiting case where the gap is zero,
and a cross-switch spoof is a displacement whose gap is shorter than any real move. Every other reason leaves the
gap null, because nothing was seen elsewhere to measure against. A **snapshot absence** means a reconciliation pass
over a scope no longer lists the key. An **idle timeout** is the backstop for the stop record that never arrived. An **eviction** ends the oldest binding when the stage holds
as many as it may, and a **drain** ends what is open when the stream stops; neither says anything about the network.
Every emitted record carries `bind_end_reason`, and `bind_end_observed` is true only for the first, so a rule that
will act on a binding can insist on an end somebody actually reported.

Three inputs let a source say so. With `grant_seconds_column`, a row carrying a positive term grants the binding
until its own time plus that many seconds, and the binding is not closed for silence before then: a lease is closed
from a DHCP server's acknowledgements and releases with `key_column="ip"`, `attribute_columns=["mac"]`,
`action_column="dhcp_message"` and `grant_seconds_column="lease_seconds"`, and an EDR agent's inventory report from
its MAC, host name and validity the same way. That is the lease stage the ladder's layer 2 to 3 rung lacked; it is
this stage configured for a source that states its terms, not a new one. With `action_column`, a row whose action is
one of `stop_values` -- `stop`, `removed`, `release`, `deleted` or `aged` by default -- closes the key's open
binding at that row's time as an explicit end. With `snapshot_scope_columns`, typically `["site_id", "switch_id"]`,
rows carrying no action are read as a full-table snapshot of that scope, and when the scope's next snapshot begins
every binding the previous one no longer listed is closed as a snapshot absence. Which source yields which reason:

| Source | End reasons it yields |
| --- | --- |
| A switch MAC table walked on a cadence | `snapshot_absent` in snapshot mode; `idle_timeout` without it |
| MAC notification traps, RADIUS accounting stops, DHCP releases | `explicit`, when they arrive |
| DHCP acknowledgements and inventory reports, with `grant_seconds_column` | `granted`, when a term runs out unrenewed |
| Any source, when the key is seen on another port | `displaced`, or `conflict` at the same instant |
| The end of a replay | `drained`, which says only that the stream stopped |

A snapshot is known to be complete only when the next one starts, so the last snapshot of a stream reconciles
nothing. The estate corpus feeds both: its MAC table is read as snapshots per switch, and a guest's removal arrives
as a `mac_action` of `removed`, so one binding ends `explicit` with `bind_end_observed` true and a printer that left
the table ends `snapshot_absent`. Gap G38 is closed for these two; a source that sends neither still yields only
inferred ends.

The binding target defaults to the port and VLAN a MAC is seen on, `site_id`, `switch_id`, `port_id` and
`vlan_id`, and every closed binding also carries `port_key` as `site_id:switch_id:port_id`. That string
is byte for byte the layer 1 `entity_key` that `TC1NormalizeStage` writes for the same port, which is
the join the ladder's first arrow depends on; `switch_id` here and `device_id` at layer 1 are one
identifier under two names, and nothing renames anything. Every telemetry stage composes its keys with
{py:mod}`~morpheus.utils.entity_key`, and a key with a missing part is null rather than a string with
`None` in it, so a collector that omits the site does not pool every port with no site under one
fabricated site. Rows with a null key pass through with their per-entity features null, and the stage logs how many.

Every stage, and no private copies. The rule is small enough to write out by hand, which is exactly the
danger: a local `str(value).strip()` looks equivalent and is not, and it fails by renaming an entity
rather than by raising. Two of its clauses cost something real. Rendering a whole number as an integer
whatever type carries it is what keeps VLAN 10 from becoming `10.0` in the one batch where an unrelated
row had no VLAN, forking the entity `ouis_per_vlan` counts by and restarting its OUI count, so a flood
could sit under the threshold depending on where the batch boundary fell. And recognising `pandas.NA` as
missing matters because a column that admits a gap yields it, and so does a device frame returning to
the host: a private copy that
tested only for `None` and NaN rendered a result the collector could not report as the literal string
`"<NA>"`, which `TC2AuthStage` then read as an outcome rather than the opening of an exchange. The
outcome closed an exchange that was never opened, `auth_unpaired` came back true on a quiet port, and
that is R-D-L2-005's firing condition -- a collector omitting one field raised an 802.1X bypass alert.
`tests/morpheus/utils/test_entity_key.py` asserts each site reaches the same answer as the shared rule,
so a copy reintroduced later fails there rather than in an analyst's queue.

Inferred ends are placed at the earliest time consistent with the observations rather than the latest,
which leaves gaps between consecutive bindings. That is the intended behavior: a gap resolves to nothing
and tells an analyst the answer is unknown, whereas stretching a binding to meet the next one has it
cover a period the device may already have left and returns a confident wrong answer. Because the
interval is half-open, an inferred end sits one tick past the last observation, which is the shortest
interval that actually contains what was seen; without that a key seen once would produce a zero-width
binding covering nothing at all.

Closed bindings are the honest unit for replay, and they have a cost for live work: a device plugged in
now is not resolvable until its binding closes, which by default is up to the idle timeout of "unknown"
during an incident. `emit_open_bindings` addresses that without compromising the record. The moment a
binding opens the stage emits one provisional record, `bind_provisional = true`, `bind_end_reason =
open`, with a null end; the consumer building a live table caps that open interval with an explicit
assumed duration (`open_end_duration_ns`, the source's own aging interval is the right value), and the
closed record that follows, carrying the same key and `bind_start`, supersedes it. One record per
binding rather than per sample, so a stable estate emits one row per device and then silence. The
stage never invents the end itself: a null end fails to load without a stated duration, which is the
guide's own rule that a soft join against an unbounded interval is a guess.

### TC-3: Network

**Entity key:** `src_ip`, and separately the directed pair `src_ip:dst_ip`

**Sources:** NetFlow v9, IPFIX, sFlow, VPC and cloud flow logs, firewall session logs, router ACL logs,
and for full fidelity, a per-packet capture source.

**Required fields:** `src_ip`, `dst_ip`, `exporter_id`, `ip_version`, `protocol`, `ip_ttl`, `ip_id`, `tos_dscp`,
`packet_count`, `byte_count`, `flow_start`, `flow_end`, `tcp_flags_union`, `direction`,
`ingress_interface`, `egress_interface`, `next_hop`, `bgp_as_src`, `bgp_as_dst`, `vrf`,
`fragmentation_flags`, `icmp_type`, `icmp_code`.

`exporter_id` names the device that metered the flow, as `exporter:observation_domain` for IPFIX and NetFlow v9.
The collector receives the flow; the exporter stamped its times, with its own clock, so a router whose clock
drifts moves its flows however well the collector keeps time, and the collector's `clock_offset_ms` says nothing
about it. Without the column the exporter's clock can be neither measured nor checked, and the same address
reported by two exporters cannot be told apart from two observations of one flow.

Four optional fields say what a translating device did: `nat_src_ip`, `nat_src_port`, `nat_dst_ip` and `nat_dst_port`,
the flow's ends as it left the device. {py:mod}`~morpheus.utils.ipfix` reads them from the post-translation elements a
firewall or router exports. An end the device left as it was is null, and a zero address or port in one of them means the
same.

**Behavioral features:** `parsers/ip.py` provides the classification primitives directly. Derive:
fan-out (distinct `dst_ip` per `src_ip` per window), fan-in, distinct destination port count, ratio of
`is_private` to `is_global` destinations, first-time-seen destination ASN via `DistinctIncrementColumn`,
byte-count asymmetry (`bytes_out / (bytes_in + 1)`), TTL variance per source (fingerprints an
interposed device), and inter-flow arrival regularity (a low coefficient of variation is the beaconing
signal).

Whether a destination is the estate's management network is a fact about the estate, not about the address, so
the reach stage takes it as a list: given `management_prefixes`, it writes `dst_is_management` on every flow, and
null without one rather than guessing that nothing is management. It is R-C-003's last step. The search head keeps
the same prefixes, with each one's VLAN and role, in the `vlan_designations` lookup, which the app ships with its
header only, as it ships `port_designations`.

**Count each connection once.** Every count above assumes one record per flow, with the end that opened it as the
source. Traffic between two parts of an estate crosses several routers and each exports it, and an exporter that does
not write both directions as one record reports each reply as a flow of its own. {py:class}`~morpheus.stages.telemetry.tc3_stitch_stage.TC3StitchStage`
settles both before any stage counts: `flow_duplicate` marks a record another exporter has already reported within two
seconds, or one a gateway has already reported from the other side of its translation, `flow_role` says whether the record's source opened the connection or answered it, and `flow_counted` is what
the counting stages read. No record is dropped. A record of one direction from a service port to an ephemeral one is
presumed a reply even when its request was never seen; a source whose presumed replies stay unanswered for a minute
more than five times loses that presumption, so a scan sent from port 53 is counted. It gets the presumption back as
requests arrive that match its replies, so a server is not taken for a scanner because an exporter missed a few.

**Say which way the traffic runs.** East/west traffic stays inside the estate and north/south traffic crosses its edge,
and the same feature means different things in each: four hundred destinations is a browser going north and a scan going
east. {py:class}`~morpheus.stages.telemetry.tc3_direction_stage.TC3DirectionStage` reads the estate's own list of
networks, each a `cidr` and the `zone` it is, longest prefix first, and writes `src_is_estate`, `dst_is_estate`,
`src_zone`, `dst_zone`, `crosses_zones` and `traffic_direction`: `east_west`, `north_south_out`, `north_south_in`, `external` when neither end
is the estate's, or `local` for multicast, broadcast, link-local and loopback. The direction is the connection's and
not the record's, so a reply reads the same as its request. The destination is the machine the connection reached and
not the address published for it: where a firewall forwards a port of a public address, `dst_reached_ip` and
`dst_reached_port` are the translated ones, and the zone, the direction and the destination's role in the asset inventory
are that machine's. Whether an address is *private* does not answer the
question: an estate's IPv6 and any public range it owns are not private, and a hotel's network is. Without a list the private ranges
stand in for one, and `direction_basis` says `private_ranges` on every row so a reader can tell.

`TC3ReachStage` takes the internal proportion from that answer, and also writes `dst_service_first_seen`: whether this
source has never before reached this zone on this protocol and port. A flow to the outside names no zone and is still
part of the source's history, so a laptop that has only browsed has an answer for its first remote desktop session. The
network's novelty, `dst_asn_first_seen`, is read from a repeat as well, because the router that knows the network is
often not the first to report the flow. The three
stages go in one order in {py:mod}`morpheus.compositions.flow_records`, which the network, campaign and host
compositions share.

Five limits. A feed that reports one direction per record carries no `bytes_in`, so it has no byte asymmetry and
R-D-L3-011 cannot tell an answered connection from a refused one unless another exporter on the path reports both. A
collector that sees only the replies of a busy server, and never a request, loses the presumption for that server after
five of them. The presumption rests on a list of ports servers are known by, so a client that opens connections from one
of those ports to a port that is not on the list reads as a server until its sixth goes unanswered. Two exporters whose
clocks disagree by more than two seconds report two flows. And a flow reported beyond a gateway first, then by a router
inside it that knows nothing of the translation, and only then by the gateway, is counted under both addresses, because
until the gateway reports there is nothing to say the first two are one.

**Cadence:** continuous. Flow records on the shorter of active timeout (60s) or natural flow end.
**Cardinality:** millions of addresses, billions of flows per day at enterprise scale. Model at the
subnet or asset-group level, not per IP, except for servers and named assets.
**Retention:** 90 days hot, 13 months in an object store.

**Sampling is the trap.** A 1:1000 sampled flow feed cannot support fan-out counting; the count is a
sample statistic with enormous variance at low true counts. Either collect unsampled at the aggregation
layer, or restrict layer 3 behavioral features to volume ratios that survive sampling, and say so
explicitly in the rule documentation.

### TC-4: Transport

**Entity key:** `flow_id` = `src_ip:src_port=dst_ip:dst_port` (the format already used in
[`abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py)), plus `community_id` for cross-tool joins.

**Sources:** the same as TC-3 with per-packet detail, plus Zeek `conn.log`, plus a per-packet
capture source. Status: `collector_schemas.packets` reads a packet capture file into this class; a collector that captures live
is the deployment's to supply. The upstream DOCA path never could feed it: its
`DocaConvertStage` emitted two columns, `src_ip` and the payload as `data`, so the destination, the ports,
the TCP flags and options, the MSS, the initial window, the timestamp and the length `TC4FlowStage` reads
never reached a DataFrame, and it built only against the DOCA SDK on native Linux with a ConnectX or
BlueField NIC. The [repository audit](./13_repository_audit.md)'s ruling D1 removed it.

**Required fields:** `src_port`, `dst_port`, `tcp_seq_initial`, `tcp_window_initial`, `tcp_options_order`,
`tcp_mss`, `retransmit_count`, `out_of_order_count`, `zero_window_count`, `rtt_estimate_ms`,
`handshake_duration_ms`, `connection_state`, `close_reason`, and the flag counters
`ack`, `psh`, `rst`, `syn`, `fin`.

**Behavioral features:** the thirteen features in [`abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py) are a validated starting
set and should be adopted as-is: the five flag sums, `ppm`, `data_len`, `bpp`, `all`, and the four ratios
`ackpush/all`, `rst/all`, `syn/all`, `fin/all`. Add: `syn` without matching `ack` per source (scanning),
`rst` ratio per destination (closed-port probing), handshake-duration distribution shift, and TCP options
ordering as a stack fingerprint, since an options order inconsistent with the claimed layer 7 user agent
is a strong proxy or tunneling indicator.

The stack fingerprint is built.
{py:class}`~morpheus.stages.telemetry.tc4_flow_stage.TC4FlowStage` reads `tcp_options_order`, `tcp_mss` and
`tcp_window_initial` off each SYN and writes `stack_fingerprint`, the three rendered `options|mss|window` as passive
fingerprinting has since p0f; `stack_os_family`, the stock Windows, Linux or Darwin stack whose option order it is,
read from the order alone because the segment size moves with the path and the window with tuning; and
`stack_fingerprint_first_seen`, which is true the first time a source presents a fingerprint. Option names are
normalized by {py:mod}`~morpheus.utils.stack_fingerprint`, so `sackOK` and `SACK_PERM` are one option. A packet that
is not a SYN carries no options and no fingerprint, rather than an empty one.

**Cadence:** continuous, aggregated into fixed bins. The PCAP example uses 60-second bins anchored with
an explicit rounding kernel; reuse that anchoring approach.
**Cardinality:** very high. Aggregate to `(rollup_time, flow_id)` before modeling, exactly as the example does.
**Retention:** 30 days for per-flow, 13 months for aggregates.

### TC-5: Session

**Entity key:** `user_principal`, plus `session_id`

**Sources:** identity providers (Entra ID, Okta), Kerberos KDC logs, RADIUS accounting, VPN
concentrators, RDP and SSH session logs, privileged access management, Duo and other MFA providers,
Windows security event logs.

**Required fields:** `session_id`, `user_principal`, `user_sid`, `auth_method`, `auth_result`,
`failure_reason`, `mfa_used`, `mfa_factor`, `mfa_result`, `source_ip`, `device_id`, `device_compliant`,
`session_start`, `session_end`, `session_duration_s`, `privilege_level`, `impersonated_principal`,
`conditional_access_result`, `token_lifetime_s`, `token_type`, `refresh_count`.

Twelve of these are read by a stage or a shipped search. Nine are specified and not yet read by anything:
`user_sid`, `auth_method`, `failure_reason`, `mfa_factor`, `device_compliant`, `impersonated_principal`,
`conditional_access_result`, `token_lifetime_s` and `refresh_count`. A collector should still carry them, and
an estate that leaves them out loses nothing any shipped rule depends on yet. `privilege_level` arrives from
the identity context rather than the event: it is a property of the principal, which TC-0 records with the
valid time a change in it needs, and `TC0EnrichStage` attaches it as `ctx_privilege_level`. A session arrives
either as one record carrying `session_start` and `session_end`, where the duration is a subtraction, or as
separate start and stop records `TC5SessionStage` pairs; both yield `session_duration_s`.

**Behavioral features:** this is where `morpheus_dfp` applies directly, and the Duo and Azure schemas in
[`schema_utils.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus_dfp/morpheus_dfp/utils/schema_utils.py) are the template. The proven set is `logcount` (`IncrementColumn` over timestamp grouped
by user), `locincrement` (`DistinctIncrementColumn` over a concatenated location), and `appincrement`.
Extend with: distinct source ASN per user per window, distinct device per user, hour-of-day and
day-of-week deviation from the user's own histogram, MFA-to-total-auth ratio, failure-then-success
sequences within a short window, and privilege escalation events per session.

**Cadence:** event-driven.
**Cardinality:** tens of thousands of users. This is the sweet spot for per-entity models; the DFP
`dfp-{user_id}` pattern works directly.
**Retention:** 13 months minimum, often longer for compliance.

**Requirement that is routinely missed:** `session_id` must be propagated into layer 7 application logs.
Without it, the session-to-request lineage hop degrades from an exact join to a time-and-IP heuristic,
which is where most cross-layer correlation projects quietly fail.

### TC-6: Presentation

**Entity key:** `ja4_client` fingerprint, plus `certificate_fingerprint_sha256`

**Sources:** TLS inspection points, Zeek `ssl.log` and `x509.log`, load balancer and reverse proxy logs,
certificate transparency feeds, and any decryption proxy.

**Required fields:** `tls_version`, `cipher_suite`, `ja4_client`, `ja4s_server`, `ja3_client` (legacy,
for compatibility with existing content), `sni`, `alpn`, `certificate_subject`, `certificate_issuer`,
`certificate_fingerprint_sha256`, `certificate_not_before`, `certificate_not_after`,
`certificate_chain_depth`, `validation_result`, `ocsp_status`, `session_resumed`, `early_data_used`,
`content_encoding`, `content_type_declared`, `content_type_detected`.

**Behavioral features:** `DistinctIncrementColumn` over `ja4_client` per source IP catches a new TLS
stack appearing on a known host, which is one of the highest-signal, lowest-volume detections available.
Certificate issuer novelty per destination catches interception. The mismatch between
`content_type_declared` and `content_type_detected` catches tunneling. Cipher suite downgrade relative to
the pair's own history catches active attack. Self-signed certificate rate per source, and
`certificate_not_after - certificate_not_before` distribution, catch attacker-generated infrastructure.

A destination is the address and the server name together. One address fronting several names -- a shared
host, a reverse proxy, a content delivery edge -- legitimately presents one certificate authority per name, so an
issuer reference kept per address would see several authorities from the start and could never establish one.
{py:class}`~morpheus.stages.telemetry.tc6_certificate_stage.TC6CertificateStage` therefore keys its reference on
`dst_ip:sni`, the name in lower case, where the handshake carries `sni`, and on `dst_ip` alone where it does not, and
writes the key as `tls_destination_key`; an explicit `key_columns` replaces that rule.

**Cadence:** per-connection.
**Cardinality:** thousands of distinct JA4 fingerprints in a typical enterprise, which is very tractable.
**Retention:** 13 months for fingerprints, 90 days for full handshake detail.

**Note:** layer 6 is where the OSI model fits real networks worst, and it is worth being honest about
that in the design rather than forcing it. What is being modeled here is the encoding and cryptographic
negotiation surface. That is genuinely useful and genuinely distinct from both layer 5 and layer 7, so
the class earns its place even though the mapping is loose.

### TC-7: Application

**Entity key:** varies by sub-class. As built: `src_ip`, the querying client, for DNS and HTTP;
`user_principal` for SaaS; `hostname` for endpoint; and `service_key` for a service, which is `sni:dst_port` where
the connection names the server it wanted and `dst_ip:dst_port` where it does not. A name is the service a client
asked for, and one reverse proxy fronts many of them on one address and port; an address is all an unnamed
connection says, and two ports on one server are two services. `service_key_source` says which was used. As
designed and not built: `service_account` for API and `process_guid` for endpoint processes.

**Sources:** HTTP proxies and WAFs, DNS resolvers, SaaS audit APIs (Microsoft 365, Salesforce,
Workday), database audit logs, API gateways, email security gateways, and EDR process telemetry.

**Required fields:** for HTTP: `http_method`, `url_path`, `url_query`, `user_agent`, `referrer`,
`status_code`, `request_bytes`, `response_bytes`, `duration_ms`, `trace_id`, `span_id`. For DNS:
`query_name`, `query_type`, `response_code`, `answer_count`, `answer_ttl`, `resolved_ips`. For SaaS:
`operation`, `target_object`, `target_object_type`, `record_count`, `result`, `client_app`. For
endpoint: `process_guid`, `parent_process_guid`, `image_path`, `command_line_hash`, `integrity_level`,
`signature_status`.

**Behavioral features:** DNS query name entropy and label-length distribution for tunneling and domain
generation algorithms. `DistinctIncrementColumn` over `target_object_type` per principal for data access
novelty. Record-count-per-operation deviation from the principal's baseline for bulk extraction. Ratio of
`4xx` to `2xx` per client for enumeration (`5xx` is about the server and is excluded; see R-D-L7-005). User agent novelty per principal. Process ancestry
novelty using the parent-child pair as a categorical. Upstream shipped two pretrained models usable
here: the sensitive-information model, kept in the fork's [model inventory](https://github.com/kj299/Morpheus/blob/main/models/inventory/README.md), and `phishing-models`, which this fork does not carry. The log parsing and
ransomware models, and `AppShieldSourceStage`, which Part 0 named as the host-telemetry analogue, were removed
with their use cases under the [repository audit](./13_repository_audit.md)'s ruling D1. This fork composes none
of the rest, R-B-L7-003 reads the SID model's findings in request bodies (see Part 6), and the endpoint class reads EDR process records
(gap G69, closed by the removal).

What is built beyond the tunnelling and enumeration measurements: every DNS and HTTP client is measured against its
own busiest day. {py:class}`~morpheus.stages.telemetry.tc7_dns_stage.TC7DnsStage` keeps per client the daily peak of
`dns_subdomains_per_domain` and of `dns_domains_per_client`, the distinct registered domains it asked for in the
window, and {py:class}`~morpheus.stages.telemetry.tc7_http_stage.TC7HttpStage` the daily peak of
`http_distinct_paths`, each over thirty days, publishing `*_baseline`, `*_baseline_days`, `*_baseline_mature` --
true from the seventh day -- and `*_ratio`, the value over that peak. The DNS stage reads `response_code` into
`dns_nxdomain_ratio`, the share of a client's answers in the window that were NXDOMAIN, held null below twenty
queries so two failed lookups are not a failure rate of one. The HTTP stage reads `user_agent` into
`http_ua_family` and `http_ua_os`, by {py:mod}`~morpheus.utils.user_agent`'s token tables, and
`http_ua_family_first_seen` per client; user agent novelty is per client rather than per principal, because a proxy
log carries the address and not the person. A service is measured by
{py:class}`~morpheus.stages.telemetry.tc7_service_stage.TC7ServiceStage`: its connections, bytes and distinct
clients in the window, each client fingerprint the service has not seen before, and its distinct clients against
its own busiest day as `service_clients_baseline` and `service_clients_ratio`. The service's application context is
attached from the TC-0 application kind below, on `dst_ip:dst_port`.

**Cadence:** continuous, very high volume.
**Cardinality:** highest of any layer.
**Retention:** 90 days hot, 13 months cold, with sensitive-data findings retained longer.

### TC-0: Identity and Asset Context

Not an OSI layer, but without it the layers cannot be joined into anything meaningful.

**Contents:** user-to-manager and user-to-department mappings, employment status and start and end dates,
group and role membership with effective dates, asset inventory with owner and criticality and data
classification, service account to owning-team mapping, and the CMDB application-to-server mapping.

**Requirement:** every record must be **bitemporal**, carrying both the valid-time interval (when the
fact was true in the world) and the transaction-time interval (when the system learned it). Point-in-time
correctness in an investigation depends on it: "was this user in the Finance group on March 3rd" is a
different question from "is this user in the Finance group," and a non-bitemporal CMDB can only answer the
second.

**Cadence:** daily full snapshot plus event-driven deltas.
**Retention:** as long as the joins need, which is at least as long as the longest-retained index it is used
to interpret. An earlier draft of this document called that period indefinite, which was a recommendation it
had no business making: this is employment history, reporting lines and start and end dates, and it is the one
dataset here that is unambiguously personal data about identifiable people under every regime that has a
word for it. It is also the smallest and most valuable dataset in the architecture, which is an argument for
keeping it accurate rather than for keeping it forever. Set the period against the retention of what it
interprets, and ask counsel rather than this document.

The profile, group-membership, asset and application parts of this are built. The application kind is the
application-to-server mapping a CMDB holds, keyed on the server's `address:port` because that is what a connection carries,
and it holds the service-account-to-owning-team mapping as two of an application's attributes, `service_account`
and `owning_team`, beside its name, criticality and data classification: a connection to a server's port resolves to
the application that answered, the team that owns it and the identity it runs as in one lookup. A service account
that is not an application's is not held; as a principal it is the identity kind's. {py:mod}`~morpheus.utils.bitemporal`
holds the facts, {py:class}`~morpheus.stages.telemetry.tc0_identity_stage.TC0IdentityStage`,
{py:class}`~morpheus.stages.telemetry.tc0_asset_stage.TC0AssetStage` and
{py:class}`~morpheus.stages.telemetry.tc0_application_stage.TC0ApplicationStage` produce `context:identity`,
`context:asset` and `context:application`, and {py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage` attaches the context
to an event at the event's own time. `tests/morpheus/determinism/test_context_harness.py` runs the composition
under control 13 and asserts, case by case, where the two views must differ and where they must agree: a leaver
recorded six days late, a department corrected three weeks after the fact, a database reclassified two days
before the inventory said so, and beside them a move recorded on time, where they must not differ at all. The
store never deletes and never edits: a correction is a new version recorded later, and a retraction is a version
saying a fact did not hold over the interval it names, because a later version covering only part of an earlier
one would otherwise leave the rest of it standing. The retention period stays unset, for the reason given above.

Five decisions the text above leaves open are made in the code.

- **Transaction time is the instant each version was recorded, and its end is derived rather than stored.** A
  version stops being current, for a given valid instant, when a later-recorded version covers that instant.
  Storing the end would mean rewriting a record whenever something later superseded part of it, which is the
  mutation an append-only log exists to avoid, and the end would still be per instant rather than per record,
  because a correction usually covers only part of what it corrects. Every as-known-at question filters on the
  recorded instant, so nothing is lost.
- **The recorded instant comes from the source, and a record without one is refused.** Stamping the moment the
  record reached the pipeline would make every as-known-at answer depend on when the pipeline ran, and a replay
  would disagree with the original.
- **A daily snapshot is diffed, not appended.** A full export restates everything, and recording it daily would
  bury every real change under a copy of the directory. The store records only what differs from what it knew at
  the snapshot's instant, and an entity the snapshot omits is retracted from the snapshot onward -- not from some
  earlier date the export never stated.
- **Group membership is one fact per principal and group, each with its own dates**, because that is how
  directories hold it and because the condition R-P-L7-006 depends on -- a role assignment that has not changed
  -- is then a question about intervals.
- **The join defaults to what was known at the event's time.** With everything the store holds, a correction
  recorded next week would change what an enrichment of this week's events said, and a detection would be
  credited with knowledge it could not have had. The latest view is a parameter, for investigation.

An asset's peer group, which R-B-L7-004 compares against, is read from the inventory rather than computed. A group
derived by clustering hosts on their behaviour would move when the behaviour it is meant to judge moves.

### TC-P: Platform

**Entity key:** `collector_id:telemetry_class:tenant_id`

**Sources:** the pipeline itself. A platform -- an identity provider, a SaaS tenant, a flow collector, the
pipeline -- emits no telemetry of its own here; its behaviour is the shape of the telemetry it delivers.
{py:class}`~morpheus.stages.lineage.pipeline_health_stage.PipelineHealthStage` derives one record per sealed window
from the scored rows, and `EnvelopeValidateStage` contributes the records it quarantined.

**Required fields:** `window_id`, `collector_id`, `telemetry_class`, `tenant_id`, `rows`, the refusal counts
(`envelope_invalid`, `clock_refused`), `late`, `seq_gap`, `seq_regressed`, `max_ingest_lag_seconds`, the reported
offsets (`clock_offset_ms_min`, `_median`, `_max`), and the baseline columns `rows_baseline_max`,
`rows_baseline_buckets`, `rows_baseline_mature` and `rows_step`. A count whose column no stage wrote is null rather
than zero: "nothing was unpaired" and "nothing here can be unpaired" are different answers.

**Behavioral features:** the row count against the same collector, class and tenant's thirty-day peak, from the
same {py:mod}`~morpheus.utils.bucket_peak` tracker a port's MAC count uses; the refusal rate; the sequence gaps; the
lag from sensor to pipeline. Every score sourcetype carries `tenant_id` and `collector_id` as required columns, so
the key is on every row a platform search groups.

**What it detects.** Five reports ship. `Pipeline health - refusal rate` is the share of a collector's records the
pipeline refused or quarantined; `Collector health` a collector that skipped or repeated sequence numbers,
reported an offset beyond a second, or delivered late; `Pipeline health - stage counts` what the stages themselves
could not do -- keyless rows, unpaired or abandoned exchanges, unclassified actions, samples out of order, saturated
counts and fallback scores -- by collector, class and tenant, the seven counts no search read until plan section
3.7; `Late arrivals by class` what reached the pipeline after its
window sealed; and `Platform baseline step` a feed whose volume held at twice its own peak for two consecutive
windows. One window over is a burst, and a burst is what the detections are for; a platform step -- a tenant
onboarding, a collector double-sending, an export schedule changing -- holds into the next window. The SaaS
corpus plants a second tenant whose sync exports twice as often for its last two days, and the step fires on
that tenant alone; the layer 5 corpus's identity provider doubles for one hour and does not.

**Cadence:** one record per sealed window per key. **Cardinality:** collectors times classes times tenants --
hundreds, not millions. **Retention:** as long as the events the records describe.

---

## Part 3: Detection Rule Recommendations

### Rule taxonomy

Organize rules into four families and hold them to different standards:

| Family | Basis | Precision expectation | Response |
| --- | --- | --- | --- |
| **R-D** Deterministic | Exact conditions on observed fields | Very high | Alert directly |
| **R-B** Behavioral | Autoencoder `z_loss` columns | Moderate | Risk contribution, alert only on strong signal |
| **R-P** Predictive | Trajectory and forecast residual | Low individually | Risk contribution and watchlist placement |
| **R-C** Chained | Ordered multi-layer sequence | High when the chain is specific | Alert directly, high priority |

The mistake to avoid is treating R-B output as R-D output. An autoencoder score is a statement about
how unusual something is, not about whether it is malicious. Rules should say so in their metadata,
and the SOC's runbook should reflect it.

### On the numbers in this section

The thresholds below are of two kinds, and the difference matters.

A few are **conventional**: the 900 km/h impossible-travel speed and the `4xx`-to-`2xx` enumeration
ratio are widely used starting points that transfer between environments. Most of the rest are
**placeholders**. Values such as `max_abs_z >= 6.0`, DNS entropy above 4.0 bits per character, or a
beaconing coefficient of variation below 0.15 are stated to make each rule concrete and testable, not
because they are correct for any particular estate. They are the right *shape*; the values must be
derived from a baseline period in your own data before the rule goes live.

Treat a threshold copied from this document straight into production as an untuned rule, and expect it
to behave accordingly. The `hysteresis` field exists partly so that the first tuning pass does not
have to be perfect.

The app makes both halves of that checkable. `lookups/rule_thresholds.csv` lists every threshold the
detections compare against -- seventy-two over the sixty-four rules -- with its operator and value as the search
writes them and its kind: `conventional`, `placeholder`, `gate` (a floor on how much evidence a judgement needs),
`window` (a time a chain's steps must fall within) or `definition` (a number the condition is made of, such as
more than one MAC claiming an address). A placeholder that a scored event carries also names its field,
sourcetype, class and quantile, and `validate/derive_thresholds.py` reads a baseline period of the estate's
exported events and proposes each such value at its quantile by nearest rank, beside the shipped one; it
proposes and never edits. Every detection looks its rule's `thresholds_hash` up from `rule_metadata.csv` into
the risk record it writes, so two notables fired under different thresholds differ in a field, and
{py:mod}`~morpheus.utils.rule_thresholds` computes the digest through the same canonical rendering as
`config_hash`. A test holds the searches, the registry and the digests together, so a retune changes all
three or fails.

### Rule specification format

Every rule carries the same metadata block, regardless of which SIEM executes it:

```yaml
rule_id: R-B-L5-001
family: behavioral
telemetry_class: TC-5
osi_layer: 5
entity_key: user_principal
inputs: [mean_abs_z, max_abs_z, locincrement_z_loss, model_version, config_hash]
window: PT1H
threshold: {metric: max_abs_z, operator: ">=", value: 6.0, hysteresis: 0.5}
suppression: {key: user_principal, duration: PT6H}
determinism_tier: D1
attack_mapping: [T1078, T1078.004]
false_positive_notes: >
  Fires on first day back from extended leave and on legitimate relocation.
  Suppress with an HR leave-status lookup, not with a threshold increase.
```

`determinism_tier` and `hysteresis` are the unusual entries. Both are explained in Part 5.

### Layer 1 and 2

**R-D-L1-001 - Transceiver substitution.** `transceiver_serial` changes on a port whose `oper_status`
did not transition to down. Near-zero false positive rate outside of maintenance windows. Suppress by
change ticket, not by threshold.

Ships as a saved search over `transceiver_serial_changed` from
{py:class}`~morpheus.stages.telemetry.tc1_change_stage.TC1ChangeStage` and `link_flaps` from
{py:class}`~morpheus.stages.telemetry.tc1_flap_stage.TC1FlapStage`. "Did not transition to down" is read from
the flap count rather than from `oper_status` alone, because the transition a replacement causes is usually over
before the next poll: pulling an optic takes the link down and seating the new one brings it back, and a poller on
a minute cadence sees "up" both sides. The device's own `ifLastChange` records the drop anyway, and the flap stage
counts it, so a serial that changes on a poll with `link_flaps = 0` is a change the port cannot physically have
produced, while one that changes with the transition recorded is a swap. The harness corpus carries one of each:
the optic swap planted for the `binding_l1` lookup changes its serial with `ifLastChange` unmoved and is the
detection, and a second swap, whose link dropped between the two polls, is the control the rule must stay quiet
on. The search carries the serial from the port's preceding poll onto the notable, so it names both optics. On a
collector that does not report `ifLastChange`, a swap made inside one polling gap and no transition at all are
indistinguishable, and the rule fires on every quick swap; that is the maintenance-window qualification above.
A device restart is excluded by the same reading and needs no clause of its own: the restart is itself a
transition, which the flap stage counts into `link_flaps` and labels `link_flap_device_reset`, so a serial that
reads differently on the poll after a reboot, from an inventory the device rebuilt as it came up, has a non-zero
flap count and is not a substitution. That holds where the collector reports `ifLastChange`; without it a reboot
reaches the flap stage only through the uptime going backwards.

**R-D-L1-002 - Optical tap step.** `optical_rx_dbm_deviation` at least a decibel below the port's own median, on
a baseline of at least ten readings, while `optical_tx_dbm_deviation` stays within half a decibel and the serial
did not change. A passive tap takes a fixed share of the light, so the received level steps down and stays there
while the transmitter is unchanged; a failing optic slides, a dirty connector drifts, and a replaced optic changes
serial. Ships as a saved search over {py:class}`~morpheus.stages.telemetry.tc1_optical_stage.TC1OpticalStage`
output, one notable per port carrying the deepest deviation. The harness corpus plants a three-decibel tap,
which fires on every poll from the step to the end of the corpus, and its controls: the failing optic's median slides with it
and never reads more than 0.867 dB under, and both swaps change serial. The transmit condition rules out the
port's own optic failing, which tends to move both readings. What it cannot rule out is the far end's laser
weakening, which only that end's transmit reading shows; the adjacency lookup is how to find which port that is.
Tier D1.

**R-D-L1-003 - Link flap instability.** `link_flaps_in_window` of ten or more, excluding transitions labelled
`link_flap_device_reset`. A link that drops and recovers every few minutes is a failing cable, a duplex fight or
a loop forming, and a restart is a transition on every port of a switch at once, which the report below gathers
instead. The count is a floor, for the reason the flap stage gives, so the rule fires late rather than falsely.
The corpus plants a link flapping in every polling gap from the half hour, which reaches ten on its fifth flapping
poll; a single flap, the swaps, the re-patch and the insertion each count two. Tier D1.

**Device restart.** Not a rule and writes no risk: one row per device per window. The device's own poll is the
authority, `device_rebooted` from the `tc1_device` sub-class, and the `counter_reset` and `link_flap_device_reset`
flags its ports raise on the first poll after it comes back are gathered beside it as the ports that reported it,
under a `device_key` the search composes from the site and the device for port rows, which carry none. An estate
that polls only its ports therefore still gets one row per device. Without it a restart is one flag per port, each
read on its own as a fault; with it, a restart is one event, and an unplanned one is a question for the change
calendar. The corpus restarts a second switch at the half hour, which is one row with its three ports, and a third
switch in a storm, which is a row for each of the three periods it restarted in.

**R-B-L1-005 - Error rate step.** `error_rate_step` above 0.1 errors a second, on a mature baseline: the port is
running more CRC and symbol errors than in any five-minute period of its own history. Ships over
{py:class}`~morpheus.stages.telemetry.tc1_rate_stage.TC1RateStage`. A behavioural rule measured against the
entity's own history rather than a model, which is why it is R-B and not R-D: the number it reads is relative.
The corpus plants a port whose errors climb by thirty more each minute; every other port stays within 0.0167 a
second of its record, and the restarted switch's ports carry no rate on the poll whose delta covers the uptime.
`discard_rate` travels on the notable as context and has no rule of its own, because discards are congestion as
often as fault. Tier D1.

**R-D-L1-006 - LLDP neighbor change.** `lldp_neighbor_chassis_id_changed` and `_first_seen` both true on a
non-null neighbour: the port now reports a neighbour it has never had. A re-patch moves a port to a switch it was
never cabled to, and an inserted device -- a bridge, a tap with its own management, a rogue switch -- appears as
a chassis the estate has never seen. The notable carries the previous neighbour and the port's `link_key`. The
non-null condition is what a restart needs: a switch coming back reports no neighbour for a poll and then its old
one, two changes and nothing new. The corpus plants a re-patch to another distribution switch and an insertion
whose chassis is a MAC address; neither restart port fires. Rotating back to a neighbour the port has had before is
a change but not a first sighting and does not fire, which is the maintenance case. Tier D1.

**R-B-L1-007 - Interface volume departure.** `bits_per_second` above twice the port's highest five-minute period,
or below a tenth of its lowest where that was not zero, on a mature baseline. The first is a port moving something
it never has, which on an access port is exfiltration or a host turned server; the second is a port that has
always carried something and now carries nothing with its link up, which is a removed device or a silenced
service. Measured per UTC hour by default, so an overnight backup is measured against overnights. The two factors
are placeholders, stated in the search as `surge_factor` and `silence_factor`. The corpus plants one of each,
which fire for the five polls before the next period's peak and trough join the history. Tier D1.

**R-D-L1-008 - Configuration change outside the change window.** `config_changed` true and
`config_change_in_window` false on a device's poll: its running configuration changed when the estate said nobody
would be changing anything. Unauthorized access to a switch's management plane changes its configuration, and so
does an engineer working outside the calendar; the rule does not tell them apart, which is the analyst's question
and the reason the notable carries whether the configuration is one the device has run before. The window is the
estate's to declare, as a pair of UTC clock times that may wrap midnight, and without one the column is null and
the rule fires on nothing. The corpus pushes one switch's configuration inside the first ten minutes of the hour,
which is the window, and changes it again at forty minutes, which fires; nothing else changes. Tier D1.

**R-P-L1-009 - Reboot-rate trajectory.** `device_reboot_rising_buckets` of three or more on a mature baseline: a
device that restarted more often in each of three successive periods than in the one before. A failing supply, a
process crashing sooner after each start or a watchdog firing ever earlier all get worse before the device stops,
and the trajectory is visible before the outage is. One restart is the report above's, however unplanned; two in a
row with more each time is still within what maintenance produces. The corpus restarts a switch once, then twice,
then three times in three five-minute periods, which fires on the third period's third restart, beside the second
switch's single restart, which reaches a run of one. Tier D1.

**R-D-L1-010 - Optical level below commissioning.** A port's receive light 1.5 dB or more below the level its link
was commissioned at, as the network inventory records it. {py:class}`~morpheus.stages.telemetry.tc0_network_stage.TC0NetworkStage`
writes the inventory's port, device and VLAN records as bitemporal versions on `context:network`, keyed as the
telemetry keys each object, and `TC0EnrichStage` joins each kind onto the rows that name it at the row's own time:
`ctx_port_*` on a port's poll, `ctx_device_*` on a device's, `ctx_vlan_*` on a MAC table row. R-D-L1-002 reads the
light against the port's own median, which follows a slow decline down; the commissioning level does not move, so this
rule reads a loss however slowly it went, and a tap's step as well. An optic replaced on purpose is recommissioned,
which is a second version of the port's record from the moment the inventory knew of it; the poll on which a new optic
appears is excluded as a new optic. A port the inventory never recorded carries no level and is not read, rather than
read against a guess. The corpus records every port but one at `-7 dBm`: the tap fires from minute forty and the failing
optic from minute thirty-nine until it is replaced, which is the port the tap rule cannot see, and the recommissioned
record applies from the poll after the swap, because the inventory recorded the swap a minute late. Tier D1.

**Topology - LLDP adjacency.** Not a rule: a lookup refresh writing one row per `link_key` to `lldp_adjacency`,
with the neighbour on the far end and when the link was first and last seen, merged with what the lookup already
holds so a second run writes the same rows. It is the record an investigation into R-D-L1-006 reads to see what a
port was cabled to before.

**R-D-L2-001 - MAC address count exceeded on an access port.** More than one non-voice MAC observed on
a port designated as single-host. Classic unauthorized-switch detection. Ships as a saved search over
`macs_per_port` from `TC2CardinalityStage`, firing once per MAC new to the window, against a
`port_designations` lookup the app ships header-only: a designation list is a fact about one estate, so
until the inventory populates it the rule fires on nothing.

**R-B-L2-002 - Port-to-MAC binding novelty.** `DistinctIncrementColumn` over `mac_address` grouped by
`port_id` produces a step change relative to the port's 30-day baseline. Catches the same condition as
R-D-L2-001 without requiring an accurate port designation database, at the cost of precision.

Ships as a saved search over `macs_per_port_step` from
{py:class}`~morpheus.stages.telemetry.tc2_baseline_stage.TC2BaselineStage`, which keeps, per port, the peak the
hourly distinct-MAC count reached in each hour of the last thirty days and measures the current count against the
highest of them: positive only when the port has never, in any hour of its history, carried this many. The history
is of periods rather than rows, so it is bounded by time however many devices sit behind a trunk, and the open
period never raises the reference it is measured against, so every row of a period sees the same baseline whichever
batch carried it. A port the estate has only just met has no baseline and stays quiet, which is the case R-D-L2-001
and its designation list exist for. On the harness corpus it fires on the same two ports R-D-L2-001 does -- the hub,
four above the one address its port had carried in every earlier snapshot, and the spoofed address on a second
port, one above that port's record -- and once each, since the next snapshot's baseline has absorbed the step.

**R-D-L2-003 - ARP anomaly.** A `arp_sender_ip` maps to more than one `arp_sender_mac` within a
5-minute window, excluding known HSRP and VRRP virtual addresses. Explicitly maintain the exclusion list;
this rule is unusable without it. `TC2ArpStage` emits the count as `macs_claiming_sender_ip` and marks
excluded senders rather than dropping them, so the exclusion list lives once, in pipeline configuration,
and the saved search that ships for this rule reads the mark rather than holding a copy. The harness
corpus carries a VRRP pair that legitimately shares an address, on the list, so the exclusion path is
exercised rather than assumed.

**R-D-L2-004 - MAC in two places at once.** A closed binding whose end means the key turned up
somewhere else -- `bind_end_reason` of `conflict` or `displaced` -- with `bind_gap_ns` below a threshold:
the two sightings are closer together than the device could have moved between them. This is the direct
form of the spoofing signal that R-B-L2-002 approximates statistically, and it needs no designation list
and no baseline. Tier D1. Ships as a saved search in the Splunk app, reading the raw closed-binding
records.

**The gap is the rule, and this is a correction.** The rule originally read `bind_end_reason = conflict`
alone. A conflict is emitted only when the two sightings carry the *identical nanosecond*, which is
produced by a single switch reporting one MAC on two ports in one snapshot and by essentially nothing
else: an estate polls its switches in sequence, so the sightings that make up a cross-switch spoof are
seconds apart and close the binding as `displaced`, which the rule did not read. As written it would
have fired on a real network approximately never, and the corpus could not have revealed that because it
carried a single switch. It now carries a second, walked two seconds after the first.

What separates a spoof from a device that simply moved is not the reason but the interval: a roaming
device is absent from the first port for however long the move took, while a MAC claimed in two places
at once is not absent at all. `bind_gap_ns` is that interval, null on every close that does not mean the
key was seen elsewhere -- null rather than zero, since zero is the strongest possible evidence of a
spoof and a binding that merely went quiet must not report it. The threshold is a placeholder to tune
against the time one sweep of the estate takes, not against the poll cadence; the corpus plants one
spoof inside it and one legitimate move outside it, so both directions are asserted.

**R-D-L2-005 - Authorization without authentication.** `auth_unpaired = true` from `TC2AuthStage`: an
802.1X outcome arrived on a port with no exchange in front of it. From the switch this is what MAC
authentication bypass looks like, and also what a device bridged behind an already authorized
supplicant looks like. Near-zero false positives where every port runs 802.1X **and the source reports
which device each exchange belongs to**: pairing exchanges per port alone inverts the rule in both
directions on a shared port, reporting the second legitimate supplicant as unauthenticated while a real
bypass takes the pending slot of the device it is bridged behind and reads as an ordinary session.
`TC2AuthStage` pairs per supplicant for that reason, and falls back to the port only when no supplicant
is reported. On ports where MAB is configured deliberately, suppress by port designation rather than by
loosening the rule. Tier D1. Ships as a saved search in the Splunk app.

**R-B-L2-006 - New vendor on a VLAN.** `ouis_per_vlan_step` above zero on a mature baseline, on the first sighting
of a MAC in the window: the segment, keyed `site_id:vlan_id`, now carries more vendors than in any hour of its
history. A camera VLAN that has only ever carried one camera maker and now carries a single-board computer is the
case; a new camera of the same make is a new device and not a new kind and does not step. The notable carries the
new OUIs, MACs and ports. The corpus plants that computer on its camera VLAN, and the hub on the desk VLAN fires
too, since its MACs are of a vendor that VLAN never carried; that is R-B-L2-002's hub seen from the segment.
Tier D1.

**R-B-L2-007 - Slow 802.1X authorization.** `auth_elapsed_ratio` of two or more with three attempts or more: an
exchange twice as slow as the port's 99th percentile after retries. One slow exchange is a loaded RADIUS server;
a slow exchange after retries is a supplicant failing, or credentials being tried. The corpus plants it on a lab
bench reauthenticating every two minutes, which has the twenty prior exchanges the harness asks for; the desk
ports, reauthenticating every fifteen minutes, never have them inside the hour. Tier D1.

**R-B-L2-008 - Instant 802.1X authorization.** `auth_elapsed_ratio` of a tenth or less: a success in a tenth of
the port's 99th percentile, which below a hundred exchanges is a tenth of the slowest it has taken. That is what a replayed success or a cached credential the
infrastructure should not hold looks like. A bypass has no exchange at all and is R-D-L2-005's. The corpus plants
it on the second bench, accepted in the second it was asked, where every exchange before it took four. Tier D1.

These eighteen, R-D-L1-001, 002, 003, 006, 008 and 010, R-B-L1-005 and 007, R-P-L1-004 and 009, R-B-L2-002, 006, 007
and 008, and R-D-L2-001, 003, 004 and 005, are the layer 1 and 2 rules in this part that exist as code rather than
as specification; the layer 3 to 7 and chained rules that ship are recorded in their own sections below. The nine
layer 1 rules before R-D-L1-010, R-B-L2-002, 006, 007 and 008, and R-D-L2-004 and 005 read columns the shipped stages produce and
depend on nothing outside the pipeline; R-D-L1-010 reads the network inventory the estate supplies, and reads nothing on
a port the inventory never recorded; R-D-L2-001 and 003 depend on a list the
estate owns, and each ships with the hook for that list: R-D-L2-001 fires on nothing until it is populated, while
R-D-L2-003 fires on every first-hop redundancy address until its exclusion list is supplied. R-B-L2-002 reads the
designation list too, only to leave trunk and LAG-member ports out, and measures every port without it. All
the predicates are asserted in Python over the determinism harness's planted corpus: R-D-L1-001 fires
exactly once and R-D-L2-004 and 005 twice each, once per spoof and once per bypass, R-P-L1-004 on the one failing
optic, R-B-L2-002 once each on the hub and the spoofed port, 001 once per offending MAC, and 003 on the flooded
gateway and not on the redundancy pair; R-D-L1-002, 003 and R-B-L1-005 each on the one port planted for it,
R-D-L1-006 on the re-patch and the insertion, R-B-L1-007 on the surge and the silence, R-D-L1-008 on the change
outside the window and not the push inside it, R-P-L1-009 on the storm and not the single restart, R-D-L1-010 on the port that departs from its inventory record, R-B-L2-006 on
the two VLANs, and R-B-L2-007 and 008 each on one bench's exchange, with every control beside them quiet. R-D-L1-008
fires on nothing in an estate that has declared no change window, which is the honest answer to a question it was
not given; it shares that shape with R-D-L2-001's designation list, though it depends on no lookup.

**R-P-L1-004 - Optical degradation forecast.** Linear extrapolation of `optical_rx_dbm` per port
projects a crossing of the transceiver's minimum receive threshold within 14 days. This is an operations
rule, not a security rule, but it costs nothing once the telemetry class exists and it earns the layer 1
pipeline its budget.

Ships as a saved search over `optical_rx_dbm_forecast_status` and `optical_rx_dbm_days_to_floor` from
{py:class}`~morpheus.stages.telemetry.tc1_forecast_stage.TC1ForecastStage`, which fits the line and declines
to project it where the readings are not on it or the slope is within the noise; the search is the fourteen-day
threshold and nothing more, one row per port, hourly and a watchlist like R-P-L3-005. The floor is the optic's
own, looked up per `transceiver_type` from a mapping the deployment supplies, because a 10GBASE-LR receiver and
a 1000BASE-LX one stop working five decibels apart. The harness corpus plants a failing optic whose level slides
a few hundredths of a decibel every poll until a swap replaces it, and the fitted line gives it hours, which
fires; the tap's three-decibel step on another port is reported as a step rather than a trend, the steady ports'
jitter is not significant, and the replacement optic begins a history of its own. None of those projects
anything.

### Layer 3

**R-B-L3-001 - Fan-out expansion.** `DistinctIncrementColumn` over `dst_ip` grouped by `src_ip`,
compared against the source's own 14-day distribution. Alert when the current window exceeds the 99.5th
percentile **and** the destinations are predominantly internal **and** the source is one of the estate's own **and** it is
not on the scanner allowlist. All four conditions are required; the first alone produces unusable volume, and an estate's
public range is swept from the internet every day.

**R-B-L3-002 - Beaconing.** Coefficient of variation of inter-flow arrival time for a
`(src_ip, dst_ip)` pair below 0.15 over at least 12 intervals, with per-flow byte counts in a narrow band.
Feed the binned series to `TimeSeriesStage`; the periodogram approach in `fftAD` detects this directly
and more robustly than a variance threshold, because it survives jitter. Status: not as shipped upstream, which
Pass 4 measured writing its flag onto the wrong rows; the beacon rule is the coefficient of variation below.

**R-D-L3-003 - Reserved-range egress.** Traffic to `is_reserved` or `is_multicast` destinations
crossing an internet egress point, using `parsers/ip.py` classification. Low volume, high signal.

**R-B-L3-004 - TTL fingerprint shift.** Distribution of `ip_ttl` for a given `src_ip` shifts by more
than one hop-equivalent. Indicates an interposed device or spoofing. As shipped it wants three shifted flows from one
exporter, because one flow that three routers report is still one flow.

**R-P-L3-005 - Fan-out trajectory.** Second difference of the per-source distinct-destination count
positive across three consecutive windows while the first difference is also positive. This fires during
the expansion phase of a scan rather than at its peak. It is a watchlist rule, not an alert rule. As shipped it
reads the behavior summary's five-minute rows, so its consecutive windows are consecutive bins, and it takes the
value two rows back in a second `streamstats` pass: in one pass, `last(previous_destinations)` reads a field the
same command is creating, which Splunk treats as null on every row, and the rule could not fire until a search
head showed it.

**R-B-L3-006 - Fan-in onto a workstation.** The same arithmetic as R-B-L3-001 pointed the other way: the
distinct sources reaching a destination in the hour, against the most that destination has been reached by in any
hour of its own fourteen days. Alert when the count exceeds that **and** is at least ten **and** the asset
inventory records the destination as a workstation. A server taking on clients is a deployment; a workstation
taking on clients is something staging on it or reaching into it. The count is taken at the address a record names, so a
connection a firewall forwarded is left to R-D-L3-011: its count is of everyone who reached the public address.

**R-B-L3-007 - First-contact upload.** A source's first flow to an autonomous system it has never reached, more
lopsided than any hour of its own fourteen days and at least ten bytes out for each byte back. Neither half is a
finding alone -- a first contact is every new website and a lopsided flow is every nightly backup -- and together
they are the shape exfiltration has at this layer.

**R-D-L3-008 - Port sweep.** One of the estate's hosts reaching twenty-five or more distinct destination ports inside the
estate within the hour. The vertical shape of a scan, where R-B-L3-001 is the horizontal one, and the layer 3 view of
what R-D-L4-002 sees at layer 4 when the SYN packets go unanswered; this sees it whether or not they were. Internal only,
because media and peer-to-peer clients legitimately spread across port ranges on external relays; inside is what the
estate's own list of networks says, so a sweep over its IPv6 is seen and one of somebody else's private range is not.

**R-P-L3-009 - Host drift trajectory.** A host's daily mean reconstruction error against its peer group's
model -- the `mean_abs_z` that {py:class}`~morpheus.stages.telemetry.tc5_score_stage.TC5ScoreStage` writes on
the host frame {py:class}`~morpheus.stages.telemetry.entity_frame_stage.EntityFrameStage` builds from an hour of
the host's flows, handshakes and process starts -- rising across four consecutive daily windows by more than 1.5
of the host's own day-to-day deviations. R-P-L5-006 asked of a machine, and without that rule's two ceilings: no
rule reads a host's score level, so there is no composite rule to hand a loud day to, and the host scores are
uncalibrated where the fortnight never varied a feature, so a drifting workstation's daily mean runs into the
hundreds and its acceleration into the tens, which either ceiling would read as not a trajectory. It should
never page. It places the host on the `host_watchlist` KV Store lookup, keyed on host, rule and day so a re-run
overwrites and expiring thirty days after the day that put the host there, and R-B-L7-004 reads that lookup and
raises a watched host's process-ancestry notables by 15. The rows it reads are the host segment's, on
`morpheus:score:host`: one per host per hour, with the day's trajectory stamped on every hour of the day, so the
search deduplicates on host and day. It fires from the fifth rising day, because the fourth is the first that
meets both conditions and the last the drift stage does not yet call mature; the seeded corpus's drifting
workstation is reported on the last three of its seven scored days and no other host on any.

**R-B-L3-010 - First administration across zones.** A source's first use of an administrative service -- SSH, RPC,
SMB, remote desktop, WinRM or VNC -- toward a zone of the estate other than its own, where it has at least a day of history
and has never reached that service there. East/west, and what lateral movement looks like at this layer when it is one
connection rather than a scan: R-B-L3-001 needs fifty destinations and this needs one. An administrator's workstation is
quiet because its history holds the service, and a new machine is quiet because it has no history. It needs zones, so
it returns nothing in an estate that has listed no networks. `dst_service_first_seen` is true once per zone and service,
so the row names the first server reached and the analyst reads the source's next flows for the rest.

**R-D-L3-011 - Answered inbound connection to a workstation.** A connection from outside the estate to a host the asset
inventory calls a workstation, which sent something back. North/south, inward. The unanswered half is the background every address on
the internet sees, and is not reported; the answered half is a machine nobody meant to publish. The host is the one the
connection reached, so a port a firewall forwards to a workstation is reported on the workstation, even where the firewall's
record is the only one there is and the public address it names is on nobody's list.

All eleven of these are built and ship as saved searches. The features all but the ninth read come from
{py:class}`~morpheus.stages.telemetry.tc3_stitch_stage.TC3StitchStage`,
{py:class}`~morpheus.stages.telemetry.tc3_direction_stage.TC3DirectionStage`,
{py:class}`~morpheus.stages.telemetry.tc3_cardinality_stage.TC3CardinalityStage`,
{py:class}`~morpheus.stages.telemetry.tc3_reach_stage.TC3ReachStage`,
{py:class}`~morpheus.stages.telemetry.tc3_baseline_stage.TC3BaselineStage`,
{py:class}`~morpheus.stages.telemetry.tc3_beacon_stage.TC3BeaconStage` and
{py:class}`~morpheus.stages.telemetry.tc3_ttl_stage.TC3TtlStage`, with the destination's role from the TC-0 asset
inventory, and each of the ten is asserted over the seeded corpus in `tests/morpheus/determinism/test_network_harness.py`
together with the case beside it that must stay quiet; the ninth reads the host segment, and
`test_host_score_harness.py` asserts its trajectory on the drifting workstation alone. The corpus holds fourteen days of ordinary history before
its four scored hours, which is what a rule measuring a host against its own fortnight needs and what the harness
asserts is quiet.

Four departures from the text above are deliberate and recorded where they are made. R-P-L3-005 tests that the count
rises in each of three consecutive windows, not that its second difference is positive: a steady climb fires it.
R-B-L3-002 ships as a
coefficient of variation over inter-arrival times and sizes ({py:mod}`~morpheus.utils.arrival_regularity`,
`TC3BeaconStage`) rather than through `TimeSeriesStage`; the periodogram path in `fftAD` exists upstream in
`morpheus.stages.postprocess.timeseries_stage` and is not applied to the beacon rule. R-B-L3-001's baseline is
the most the source reached in any hour of its fourteen days rather than the 99.5th percentile of those hours:
over three hundred and thirty-six hours the two differ by at most the busiest hour, and the maximum is what
`TC3BaselineStage` keeps in constant memory per hour. The rule shipped for a time against a literal fifty, which
fired on every Monday morning of the corpus's DHCP server and on none of the steps a quiet workstation could take
below it; the literal stays as a floor beneath the step, so a host whose fortnight was three addresses an hour is
not a scan at five. A host the estate has not seen for a day of active hours has no baseline, and the three
baseline rules are quiet on it. R-B-L3-004 fires on a shift of one hop rather than on more than one, because one
hop is what a single interposed device costs and the stricter reading would miss it.

### Layer 4

**R-B-L4-001 - Anomalous flow profile.** Direct application of the shipped `abp-pcap-xgb` model over
the thirteen features in [`abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py), flagged above a tuned threshold.

**R-D-L4-002 - SYN without completion.** `syn/all` above 0.9 with `ack` near zero across more than 50
distinct destination ports from one source in a 60-second bin. Deterministic port scan.

**R-D-L4-003 - RST ratio.** `rst/all` above 0.8 from a single destination across many sources indicates
a service outage; from a single source across many destinations indicates closed-port enumeration.
Distinguish by the fan-out direction; the two conditions need different responses.

**R-B-L4-004 - Stack fingerprint mismatch.** `tcp_options_order` for a flow is inconsistent with the
operating system implied by the layer 7 `user_agent` on the same `flow_id`. Requires the layer 4 to layer 7
lineage hop from Part 4. High signal for proxying, tunneling, and user agent spoofing.

**R-B-L4-005 - Transfer envelope breach.** `bpp` and total `data_len` for an
`(src_ip, dst_ip, dst_port)` triple exceeding the triple's own 30-day 99th percentile by more than 3x.
Baseline per triple, not globally; global thresholds on transfer volume are useless in a heterogeneous
environment.

Four of these five ship as saved searches, reading
{py:class}`~morpheus.stages.telemetry.tc4_flow_stage.TC4FlowStage` and
{py:class}`~morpheus.stages.telemetry.tc4_envelope_stage.TC4EnvelopeStage`, and each is asserted over the
seeded corpus in `tests/morpheus/determinism/test_transport_harness.py` together with the case beside it
that must stay quiet. The one that does not ship is recorded here rather than left to be discovered.
R-B-L4-001 is the shipped `abp-pcap-xgb` model, which upstream served from a Triton endpoint. The
[model inventory](https://github.com/kj299/Morpheus/blob/main/models/inventory/README.md) holds it converted to XGBoost's JSON format beside the digest of the upstream file, and
{py:class}`~morpheus.stages.telemetry.tc4_abp_score_stage.TC4AbpScoreStage` scores it on the CPU over the
thirteen features under the names it was trained on: `MODEL_FEATURES` maps each one to the column carrying it,
so the stage builds the model's input frame from the mapping rather than from a second copy of the list. Each
row carries `abp_score`, `abp_anomalous` above the threshold of 0.5 that the upstream configuration set, and
`abp_model_version`. No saved search reads the score yet, so the rule is a score rather than a detection.

Four departures from the text above are deliberate, and each is recorded where it is made. **R-B-L4-004 joins on
the machine, not the flow.** The stack is read off the SYN at layer 4 and the claim off the request at layer 7,
and no stage links a request to the `flow_id` that carried it; what the two layers do share is `host_key`, the
machine each row's source address resolved to. The search groups each host's stack families at layer 4 and its
claimed operating systems at layer 7, maps a claim to the stack its operating system ships -- Windows to Windows,
macOS and iOS to Darwin, Linux, Android and ChromeOS to Linux -- and reports a host whose stack is not the one
its browser claims, with `stack_fingerprint_first_seen` saying whether the stack is new to it. A user agent naming
no operating system, curl's for one, is no claim and contradicts nothing. The transport corpus's control is a host
running the same browser over a Windows stack throughout; the host the rule finds starts presenting a Linux stack
in its second hour under the same Windows browser. R-D-L4-003's
threshold is 0.5 rather than 0.8, because a connection refused with RST+ACK puts exactly two flags on the
flow that carries the refusal: nothing a sweep or an outage produces can reach 0.8, so the rule as written
would never fire on either condition it names. Its "many" is ten, a number the prose does not give.
R-B-L4-005 fires on either `bpp` or `data_len` rather than on both, because a bulk transfer arriving as a
thousand ordinary-sized packets leaves `bpp` exactly where it has always been -- which is the common shape
and the one that requiring both would miss.

Three departures from [`abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py) are corrections rather than preferences, and they are
the reason this layer took a stage of its own rather than a call into the example. The rollup is a running
total per flow per bin instead of a group within whatever message the stream happened to be chunked into,
which is the defect determinism control 5 exists to catch and the same one the layer 5 scoring adapter was
found to have. The bin is floored and half-open, anchored on the epoch like every other window in this
fork, rather than labelled by its end -- a layer 4 bin that closed the other side of a boundary would
disagree with every other layer about which side an event fell on, for exactly the events most likely to
be on a boundary. And a search summarizing a bin divides the counts' maxima rather than aggregating a
ratio column: the counts rise monotonically through a bin, a running ratio does not, and
`max(flow_syn_ratio)` over an ordinary handshake is 1.0 -- the port scan's figure exactly, read off the
one packet where the only flag yet seen was the SYN.

### Layer 5

**R-B-L5-001 - Composite authentication anomaly.** `max_abs_z` at or above 6.0 from the per-user DFP
model, with `mean_abs_z` at or above 2.0. Requiring both suppresses the common case where a single
feature spikes for a benign reason.

The saved search reads only rows whose `model_fallback_used` is false. A reconstruction error is a
statement about a principal only when the model behind it was fitted to that principal, and a score from a
population fallback crossing these thresholds would be an alert about the population. Until step 8 every
composed corpus scored under the reference arithmetic's fallback and the search returned nothing. Each
principal of the session corpus now has a model trained on a fortnight before the week it scores, and the
search returns 42 rows: twenty for the account used one afternoon from Amsterdam, on a device and to
applications it had never used -- twelve that afternoon and eight more back in London, because the
`*increment` features are cumulative and stay raised until a model is trained on a window that includes it --
and the rest the week's planted departures. The two principals whose week repeats their fortnight never
appear, and the joiner's population scores cross neither threshold, so the validation package's count without
the gate is the same 42. The thresholds read as departure from the fortnight and nothing finer: the
upstream loss scaler standardizes each feature's error against the errors seen in training, and where the
fortnight never varied a feature that spread is a rounding residue, so any change scores in the thousands. A
floor on the spread, or a longer and more varied training window, is what calibration needs.

**R-B-L5-002 - Location novelty anomaly.** `locincrement_z_loss` at or above 4.0. Note that `locincrement` is
cumulative-distinct, so it rises permanently after a legitimate relocation; the z-score handles this
correctly because the loss scaler is fit per user, but the rule should still carry a 7-day suppression
after a confirmed benign relocation. It ships gated on `model_fallback_used=false` for the same reason as
R-B-L5-001, and returns 28 rows from the three principals who reached somewhere new in the scored week. The
loss on `locincrement` is that feature's reconstruction error given all ten, not a flag for a new place, so a
traveller's sign-in from London at an hour he had never used fires it before he flies. R-D-L5-008 asks the
deterministic form of the question and misses the Amsterdam afternoon: its first sign-in there failed and
carried the first-seen flags, and R-D-L5-008 reads successes only.

**R-D-L5-003 - Impossible travel.** Two successful authentications for one principal from locations
whose great-circle distance divided by the elapsed time exceeds 900 km/h. Exclude authentications from
known VPN egress ranges, and exclude token refreshes, which carry the original location.

**R-D-L5-004 - Multi-factor fatigue.** More than 5 MFA challenges for one principal within 10 minutes with at
least 4 denials followed by an approval. The trailing approval is what makes this actionable rather than
merely noisy.

**R-B-L5-005 - Session duration anomaly.** `session_duration_s` beyond the principal's own 99th
percentile, weighted by `privilege_level`. Only meaningful for interactive sessions; exclude service
accounts, whose duration distribution is bimodal and uninformative.

The saved search reads `session_duration_ratio > 1.0` on rows whose `session_duration_mature` is true,
excludes `ctx_account_type="service"`, and sets the severity from `ctx_privilege_level`: 70 for an
administrator, 55 for elevated, 40 otherwise. `TC5SessionStage` measures every timed session against the
principal's own prior sessions over thirty days, by nearest rank, and publishes no baseline below a sample
floor -- a hundred by default, where a 99th percentile stops being the longest session ever seen. The
measurement covers every principal and the exclusion lives in the rule, so whether a service account belongs
in it is answered from the identity context rather than baked into the stage. A principal the directory has
never heard of is kept rather than exempted. On the reference corpus it fires on one office worker's
eleven-hour day against four of eight; the service account's longest night would fire too, and the exclusion
is what keeps it quiet.

**R-P-L5-006 - Drift trajectory.** `mean_abs_z` increasing monotonically across four consecutive daily
windows with a total increase above 1.5 standard deviations, without any single window crossing the
R-B-L5-001 threshold. This is the flagship predictive rule for insider risk. It should never page; it
should place the principal on a watchlist and raise the sensitivity of layer 7 rules for that principal.
In the app the watchlist is the `principal_watchlist` KV Store lookup: the search writes an entry per
firing, keyed on principal, rule and day so a re-run overwrites, expiring thirty days after the day that
put the principal there; R-P-L7-006 writes the same lookup; and R-B-L7-002 reads it and raises a watched
principal's severity by 15, capped at 100. The watchlist changes how loudly an export is reported and
never whether it fires, so a trajectory that is arithmetic rather than behaviour can cost an analyst
attention but cannot invent an alert.

The trajectory this reads is built: {py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage`
emits `drift_rising_windows`, `drift_total_rise` and `drift_rise_sigmas` -- the quantity this rule
thresholds at 1.5 -- alongside the velocity and acceleration this document names as its second predictive mechanism.
The trajectory is wired into the composed layer 5 pipeline: a second `WindowSealStage` behind the hourly
one seals the scored events into days, with its columns prefixed `day_` so the hourly windows keep their
identity, and the drift stage reduces each complete day to one observation per principal -- the mean of the
day's per-event scores -- and stamps it on every row of the day. The saved search `R-P-L5-006 - Drift
trajectory` reads those columns and deduplicates on principal and day. Under the reference arithmetic, without
a condition on its shape, it fired on three principals, none of them behaviour: two climb for six straight
days because the reference scorer's parameters are frozen while `logcount` and the `*increment` features
are cumulative, and the third has a run of four whose first three rises are hundredths and whose fourth is
the planted multi-factor burst -- a spike the rule's letter admits because the day's mean stays under 2.0.
`drift_acceleration` separates the two shapes, and the search now reads it: it keeps a rise only while
`|drift_acceleration|` is under 0.1. The burst accelerates by 0.81 and leaves; the climbs accelerate by
hundredths and stay, documented as arithmetic. Under the learned models it fires on the same two principals,
on the scored week's last three days, for a different reason that is no more behaviour: their week repeats
their fortnight, their cadence features keep moving after training ends, and a daily rise of hundredths reads
as several of a day-to-day spread that is nearly zero. The principals whose week departs all cross the mean
ceiling and leave. That is the decision this rule's text implies -- drift is
the slow climb no single day gives away, and a spike is R-D-L5-004's and R-B-L5-001's to report -- and it
is a starting value, not a calibrated one. Three of the definitions are load-bearing and easy to get wrong in a way that reads
plausibly: a gap in the windows restarts the run rather than extending it, the standard deviation is
taken over prior windows only so a rise cannot inflate its own denominator, and a score that has never
varied yields no rise in sigmas rather than an infinite one. Note also where the run begins: the count is
of windows, so four rising windows are three increases, because a rise is measured from the window before it.

The three deterministic rules below read the per-principal baselines the layer 5 stages already compute.
Each is the cheapest detection at this layer, because the baseline is the principal's own and the stage
has done the work; each was asserted in the corpus as a feature before it became a rule.

**R-D-L5-007 - Off-hours authentication.** A successful authentication at an hour of the day the
principal's own history holds no sign-in at (`hour_unseen`), once that history is mature
(`cadence_mature`). The histogram is per principal, so a service account that signs in at 03:00 every
night is ordinary at 03:00 and an office worker signing in at 03:00 for the first time is not. Refused
attempts are excluded; a run of them at an odd hour is R-D-L5-004's or R-D-L5-009's.

**R-D-L5-008 - New authentication location or device.** A successful authentication from a location
(`location_first_seen`) or a device (`device_first_seen`) the principal has never used, once their
history is mature. Below maturity every place is new because nothing is old yet. `logcount` is not a
history gate: it counts the trailing day's sign-ins. The set is cumulative, so a legitimate relocation
fires once, on the day it happens -- which R-B-L5-002's model-based form cannot promise.

**R-D-L5-009 - Failed authentication run ending in success.** A successful authentication immediately
after at least three consecutive failures for the same principal (`auth_failed_then_succeeded`,
`consecutive_auth_failures`). The success is what makes it actionable. Two failures and a success is
what most of an estate does on a Monday and stays below the threshold. A run that is also a run of
multi-factor denials fires this and R-D-L5-004 both, which is correct: one reads the password and the
other the factor.

### Layer 6

**R-B-L6-001 - New TLS client fingerprint.** A `ja4_client` value not previously observed for a
`src_ip` in 30 days, where the host is a managed endpoint. Low volume, high signal, and one of the best
value-for-effort rules in the whole set.

**R-D-L6-002 - Certificate issuer anomaly.** A `certificate_issuer` for a known destination that
differs from the destination's established issuer. Detects interception, including well-intentioned
interception that broke a policy. The destination is `tls_destination_key`, the address and the server name
together, so an interception of one of two names a shared address fronts is its own notable; keyed on the address
alone, that host has presented two authorities from the start and the rule's single-issuer gate never opens on it.
The presentation corpus plants that case beside its counterfactual.

**R-D-L6-003 - Self-signed to external destination.** `validation_result` is self-signed and the
destination is `is_global`. Almost always either a misconfiguration or attacker infrastructure.

**R-B-L6-004 - Cipher downgrade.** Negotiated `cipher_suite` strength for a `(src_ip, dst_ip)` pair is
below the pair's historical minimum. Requires an explicit strength ordering table maintained alongside
the rule.

**R-D-L6-005 - Content type mismatch.** `content_type_declared` differs from `content_type_detected`
in a way that crosses a category boundary, for example declared `image/png` and detected as an archive.
Strong tunneling indicator.

**R-P-L6-006 - Client stack trajectory.** A host's count of distinct `ja4_client` values -- the
`ja4_client_distinct` {py:class}`~morpheus.stages.telemetry.tc6_fingerprint_stage.TC6FingerprintStage`
keeps -- rising across four consecutive daily windows by more than 1.5 of the host's own day-to-day
deviations. R-B-L6-001 reports each new stack a settled managed host presents as its own notable, and an
analyst closes them one at a time; a host that has acquired a stack every day for a week is one story, and
this is the rule that tells it. The count is a running total, so a daily
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` measures each day by its largest value,
over daily windows a second `WindowSealStage` seals behind the hourly one, and the search deduplicates on host
and day. No ceiling and no managed-host gate: the count is not a model score, and a device nobody manages
acquiring a stack a day is the trajectory too. It should never page. It places the host on the `host_watchlist`
lookup R-P-L3-009 writes, under the machine the host resolved to or its address where it resolved to none, and
R-B-L7-004 reads that lookup. It fires from the fifth rising day, the first the drift stage calls mature; the
presentation corpus's creeping workstation is reported on the last three of its seven days, the host that
acquires two stacks and stops is not, and R-B-L6-001 reports the creeper's six acquisitions one at a time.

All six of these are built and ship as saved searches, reading
{py:class}`~morpheus.stages.telemetry.tc6_fingerprint_stage.TC6FingerprintStage`,
{py:class}`~morpheus.stages.telemetry.tc6_certificate_stage.TC6CertificateStage`,
{py:class}`~morpheus.stages.telemetry.tc6_cipher_stage.TC6CipherStage` and
{py:class}`~morpheus.stages.telemetry.tc6_content_stage.TC6ContentStage`, the sixth through a daily
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage`, and each is asserted over the
seeded corpus in `tests/morpheus/determinism/test_presentation_harness.py` together with the case beside
it that must stay quiet. R-B-L6-001 is gated on the host being a managed endpoint, which the shipped rule had
dropped for want of a TC-0 join at this layer (gap G76): the composed pipeline now enriches each handshake's source
from the asset inventory, and the rule requires `ctx_found`, so a personal device with as settled a history and as
new a stack as the managed endpoint stays quiet, and is the corpus's control. The inventory is looked up on the
machine the source address resolved to through the DHCP leases and the EDR inventory, `host_key`, not on the
address, which names a host only for as long as its lease does; the personal device holds a lease and runs no EDR
agent, so it resolves to no machine. R-B-L6-001 is as cheap as this section claims: the layer rides collection points
layers 3 and 4 already established, and four of its first five rules reuse primitives the fork had before layer
6 existed.

Two judgement tables ship beside the rules, because two of them cannot be written without one.
{py:mod}`~morpheus.utils.cipher_strength` orders suites into six tiers -- there is no field in a handshake
that says how strong a suite is -- and {py:mod}`~morpheus.utils.media_type` maps types to the coarse
categories R-D-L6-005's "crosses a category boundary" depends on. **Both report what they could not place
rather than guessing at it.** A default rank would either manufacture a downgrade for every suite the
table has not heard of or hide a real one; a default category would do the same for content. An
unrecognized value therefore gets no verdict, the rule declines, and a coverage search counts what fell
outside both tables. A table that silently covers everything is worse than one that says where it ends -- and the
failure it prevents is specific: an inspection point emitting OpenSSL short names rather than IANA ones
puts its entire cipher feed outside the ordering, which reads as a rule that never fires.

Three departures from the text above are deliberate. R-B-L6-001 requires the host to have a settled
handshake history rather than reading novelty alone, for a reason the corpus supplied and the prose had
not: every fingerprint is new to a host the estate has just started seeing, so novelty alone reports a
laptop back from repair identically to a host whose TLS stack changed underneath it. R-D-L6-002 fires
only where the destination has presented exactly one authority until now, which removes the delivery
hosts legitimately sitting behind four and makes the rule self-silencing on a genuine authority
migration -- one notable, and then the destination has demonstrably presented two. And R-B-L6-004 takes
each pair's *minimum* rather than its mode, because a pair that negotiates a strong suite nine times in
ten has a mode the tenth routine negotiation sits below.

One departure from Part 2's entity key is recorded where it is made. TC-6's key is given there as
`ja4_client` plus `certificate_fingerprint_sha256`, and both are carried on every row because both are
what an analyst pivots on; neither is what the envelope seals on. A JA4 fingerprint is a property of a
TLS stack, so thousands of unrelated hosts running one browser build share it, and a chain rooted on it
would merge them into a single entity while `Behavior summary - per-layer scores` aggregated the estate's
browser population. The host is what acquires a stack, gets intercepted and gets downgraded, so the host
is the sealing entity -- which is also what makes R-C-002 expressible.

### Layer 7

**R-B-L7-001 - DNS tunneling.** Query name entropy above 4.0 bits per character with mean label length
above 30 and more than 100 distinct subdomains under one registered domain in an hour. All three
conditions; entropy alone flags every content delivery network.

**R-B-L7-002 - Bulk data access.** `record_count` for a principal's SaaS operation exceeding the
principal's own 30-day 99th percentile by more than 5x, weighted by the target object's data
classification from TC-0.

**R-B-L7-003 - Sensitive data in transit.** The shipped SID model over request bodies at
an egress point, each of its ten labels present above its threshold. Response bodies are not collected or scored.

**R-B-L7-004 - Process ancestry novelty.** A `(parent_image_path, image_path)` pair not seen on the
host or in its peer group in 30 days, weighted by `integrity_level` and by the host's criticality in the asset
inventory. Peer-group comparison matters: per-host novelty alone is dominated by long-tail legitimate software.

**R-D-L7-005 - Enumeration.** Ratio of 4xx to 2xx responses above 0.7 with more than 200 distinct
`url_path` values from one client in 10 minutes.

**R-B-L7-007 - Service reached by new clients.** A service reached in an hour by at least ten distinct clients,
at least twice its own busiest day, at least one of them on client software the service has never seen. A
service's first week is its own change and is not measured. Severity 50.

**R-B-L7-008 - Domain generation.** A client asking for more than 50 distinct registered domains in an hour, more
than half of them answered NXDOMAIN, and at least twice its own busiest day. A domain generation algorithm walks a
list of names of which only the few its operator registered resolve, so breadth and failure together are its shape.
Severity 55.

**R-P-L7-006 - Access breadth trajectory.** Distinct `target_object_type` count per principal
increasing across consecutive weekly windows while the principal's role assignment in TC-0 is unchanged.
Classic slow-burn insider indicator, invisible to any single-window rule.

**R-P-L7-009 - Subdomain count trajectory.** A DNS client's busiest domain -- the most distinct subdomains
under one registered domain in an hour, `dns_subdomains_per_domain` -- rising across four consecutive daily
windows by more than 1.5 of the client's own day-to-day deviations, under R-B-L7-001's floor. That rule reads
a hundred in an hour and twice the client's busiest day, and a tunnel that moves a few more chunks each day
than the day before reaches neither: every day becomes the busiest day the next is measured against. The
trajectory reads the rise itself, through a daily
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` over the DNS class alone, each day
measured by its largest value because the count is running within the hour. It should never page; it places
the client's machine on the `host_watchlist` lookup, which R-B-L7-004 reads. The application corpus's slow
tunnel clears every literal R-B-L7-001 reads but the count on all eight of its days and is a tenth above its
busiest day on the last, and is reported from its fifth day.

**R-P-L7-010 - Path count trajectory.** An HTTP client's busiest ten minutes of distinct paths,
`http_distinct_paths`, rising across four consecutive daily windows by more than 1.5 of the client's own day-to-day
deviations, under R-D-L7-005's floor of two hundred paths and twice the client's busiest day. It is R-P-L7-009's
shape asked of the HTTP class: probing paced to stay under a literal makes every day the busiest day the next is
measured against. The application corpus's slow enumerator requests forty paths on its first morning and ten more
each morning after, never reaching a hundred and eleven, and is reported from its fifth day. Watchlist, never a
page: it writes `host_watchlist`.

**R-P-L7-011 - Process breadth trajectory.** The distinct `(parent_image_path, image_path)` pairs a host starts in a
day, rising across four consecutive daily windows by more than 1.5 of the host's own deviations. R-B-L7-004 reads a
pair nobody in the host's peer group has run; a host that takes up, one a day, tools its peers run every day starts
no such pair, and its breadth is what moves. A daily
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` with `aggregate="distinct"` counts the pairs.
The endpoint corpus's second build server takes up its peer's five tool pairs over five days and is reported on the
last three. It writes `host_watchlist`, which R-B-L7-004 reads, so the build server's novel `curl` nine days later
is raised by the watchlist's fifteen: the predictive rule changes how loudly a later detection speaks rather than
paging on its own.

**Each trajectory is also projected.** Every daily and weekly trajectory now carries
`drift_trend_per_window`, the least-squares slope through the current rising run, and `drift_forecast_next`, the
value that line gives the next window, from a run of three windows on. Where a rule fires at a known level, the drift
stage is given it as `ceiling` and writes `drift_windows_to_ceiling`, the windows the line takes to reach it: the slow
tunnel is eight days from R-B-L7-001's hundred on its last day, and the slow enumerator nine from R-D-L7-005's two
hundred. R-P-L7-009 and R-P-L7-010 carry both figures on the rows they write. This is the forecast Part 1 names as
the third predictive mechanism, for every trajectory rather than only for a port's receive light; no rule thresholds
it yet.

All eleven are built and ship as saved searches. Six read the client and service measurements: R-B-L7-001,
R-B-L7-008 and R-P-L7-009, reading {py:class}`~morpheus.stages.telemetry.tc7_dns_stage.TC7DnsStage`, the last
through a daily {py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage`; R-D-L7-005 and R-P-L7-010,
reading {py:class}`~morpheus.stages.telemetry.tc7_http_stage.TC7HttpStage`, the second through the same daily
drift; and R-B-L7-007, reading
{py:class}`~morpheus.stages.telemetry.tc7_service_stage.TC7ServiceStage`. All six are asserted over the seeded
corpus in `tests/morpheus/determinism/test_application_harness.py`, and every condition in each rule has a benign
case beside it that the condition alone keeps quiet: a content delivery network whose labels are random but short, a
tenant domain with random labels but too few of them, a reputation agent whose file-hash lookups clear every literal
and are no busier than its every day, a crawler past two hundred paths that mostly succeeds, a broken client refused
on a handful of paths, an authorized scanner as refused as an enumerator and as busy as its every day, a browser
reaching seventy domains that all resolve, a link checker finding most of sixty domains dead as it does daily, a
second service on the payroll service's address and port that grows as much on familiar browsers, a metrics port
that gains a client fingerprint and no clients, a CI server that gains a tool and too few clients, and a service on
its first day.

**R-B-L7-001 and R-D-L7-005 now measure a client against itself, with the literal as a floor.** Their prior form
compared the literals alone -- more than 100 qualifying subdomains in an hour, more than 200 distinct paths in
ten minutes -- and the text above calls those placeholders. Each now also requires
`(<column>_baseline_mature=false OR <column>_ratio>=2)`: a client with a week of history must be at least twice its
own busiest day, and a client without one is held to the literal alone, as before. The literal stays, because a
ratio over a quiet client's history fires on a dozen paths. R-B-L7-001 also groups by hour, `window_id`, as well as
domain, because over a week the reputation agent's every day clears the literal, and a rule evaluated over all of
them would sum seven ordinary days into one notable.

Two more are built on the TC-0 context store: R-B-L7-002 and R-P-L7-006, reading
{py:class}`~morpheus.stages.telemetry.tc7_saas_stage.TC7SaasStage` after
{py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage` has attached the principal's group
memberships and the target object's data classification, and a weekly
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` has measured the trajectory. Both are asserted
in `tests/morpheus/determinism/test_saas_harness.py` with the same one-control-per-condition discipline: a principal
whose large exports are routine, one exporting just under five times their normal, a newcomer with no baseline and a
denied export for the first; a rise with a role change in the middle, a rise of two weeks and a principal who has
always reached everything for the second. A third reads the same store: R-B-L7-004, reading
{py:class}`~morpheus.stages.telemetry.tc7_endpoint_stage.TC7EndpointStage` after
{py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage` has attached the host's peer group, asserted
in `tests/morpheus/determinism/test_endpoint_harness.py` beside a compile the host has never run and its peer runs
every day, an editor installed under another user's profile, a pair the host ran the week before, and a machine
four days old. Its severity is the integrity weight scaled by the inventory's criticality -- half again for a host
called high, half for one called low -- and the host's owner rides on the notable. A host is keyed with
{py:func}`~morpheus.utils.entity_key.normalize_hostname`, so an EDR that starts spelling `fin-01` as `FIN-01`
partway through the corpus, as an agent upgrade does, leaves one host with one history, which the harness asserts.
R-P-L7-011 reads the same pairs as a trajectory: a daily
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` over the number of distinct pairs each host
starts in a day, new to it or not.
R-B-L7-003 reads a model rather than a threshold:
{py:class}`~morpheus.stages.telemetry.tc7_sid_score_stage.TC7SidScoreStage` scores R-B-L7-003's model on the CPU
from the [model inventory](https://github.com/kj299/Morpheus/blob/main/models/inventory/README.md), reading a body longer than the model's 256 tokens in windows every 64 tokens as
upstream recorded, and writes each label's probability, `sid_labels` and `sid_model_version`. Over the 2,000
payloads of the validation set the model shipped with, it decides 19,982 of the 20,000 labels correctly. Under plan
section 4.1 it runs in the HTTP class over `request_body`, the request body a content-inspecting proxy records, which
Zeek's `http.log` does not carry and the input contract therefore lists as optional; the search fires on a row whose
`sid_labels` is not empty and names what was found, never the body. The corpus's leaker posts a government
identifier, a password and a cloud key, one notable each, and an ordinary client posts a search and two orders to
the same endpoint, which the model reads and finds clean.

Three decisions the text above leaves open are made here. **Entropy is measured below the registered domain.**
Ordinary names score 3.0 to 3.7 bits per character as whole names but 0 to 2.3 once the registered domain is
removed, while a tunnel's encoded labels score above 4 either way, so the narrower measurement widens the margin
the 4.0 threshold sits in. The registered domain is found by the full Public Suffix List algorithm over the list
Morpheus already bundles, because the loader in [`url_parser.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/python/morpheus/morpheus/parsers/url_parser.py), since removed, treated wildcard and exception rules as
literal names. **The distinct subdomain count is taken among qualifying queries.** Counting across all of a
domain's traffic lets a SaaS domain with a hundred ordinary names and one random name satisfy all three
conditions on different queries; the search counts distinct subdomains only among the queries that clear the
entropy and length conditions. And **the enumeration ratio is evaluated as a multiplication**, 4xx above 0.7
times 2xx, because the ratio is undefined for a client that has never received a success, and that client is
the enumerator most worth reporting.

Five more decisions come with the SaaS rules. **The baseline is the principal's and the operation's together.** An
analyst reads a few records at a time all day and exports thousands once a month; a baseline pooling the two calls
every export a breach or excuses every bulk read, and the corpus's planted exporter, who queries thousands of records
all month, would be under twice their pooled normal. **No baseline below a hundred priors**, as at layer 4, because
by nearest rank the 99th percentile of fewer is simply the largest value ever seen. **The classification weights
the notable rather than gating it**: the trigger is the text above, five times the principal's own 99th percentile,
and the target's classification sets the severity -- 75 restricted, 60 confidential, 40 internal, 20 public -- with
an object the inventory has never heard of firing at 40, flagged, rather than dropped. **A week is Monday to Monday
UTC, and "increasing across consecutive weekly windows" is four weeks**, three rises in a row, measured by the same
trajectory stage as R-P-L5-006 and, like it, a watchlist rather than a page, written to the same
`principal_watchlist` lookup that R-B-L7-002 reads. And **the role is the principal's
group memberships as the store recorded them at each operation's time.** That has a consequence the corpus makes
visible rather than hides: a role change recorded after the rise is not known during it, and the rule watchlists a
principal whose role did change, because on every week of the rise nothing said it had. Asked with everything
recorded since, the rule would stay quiet; the harness asserts both answers, and the event-time one is what ships,
because a rule that revises its own past alerts as the directory catches up cannot be replayed.

A failed operation enters neither measurement: a denied export read no records, and a type the principal was
refused is not a type they reached.

Five more come with the endpoint rule. **Novel means new to the host and to its peer group together**, the group
being the one the inventory gave the host when the process ran, and a pair is remembered under that group, so a host
that moves brings no history with it. A pair routine in another group is no excuse: the corpus's build servers
render documentation through Word and PowerShell every day, and a finance workstation doing it once fires. **A host
with no peer group is judged on its own history** and carries `endpoint_host_only`, rather than being dropped or
compared as though it had peers. **The warm-up belongs to whatever the comparison is made against**: seven days of
the peer group's history, or of the host's when it has no group, so a new laptop in an established group is judged
from its first process and a machine nobody has classified is not judged for a week. **Paths are compared as the same
software would be**, case-folded, with the folder under a per-user profile collapsed, so an editor installed per
user is one pair across the estate rather than one per person. And **the integrity level sets the severity** rather
than gating the alert -- 70 system, 55 high, 40 medium, 25 low -- with a level nobody recognizes firing at 40 and
the column left empty, as an unclassified SaaS object does. Processes an EDR logs in the same second are judged
against what came before that second, never against each other, so the answer does not depend on which of them the
log lists first.

One departure from Part 2's entity key is recorded where it is made. TC-7 gives `hostname` as the key for DNS;
both stages seal on the querying client, `src_ip`, because that is the address a resolver log carries and the
one the lower layers' chains are rooted on. The registered domain is the rule's grouping key rather than the
sealing entity, for the reason the layer 6 fingerprint is: one tunnel domain is queried by whichever hosts are
compromised, and sealing on it would merge them.

A second is the endpoint key. TC-7 gives `process_guid`, but a process GUID names one process: keyed on it, every
pair would be the first its entity had produced. The rule's own words name the entity -- a pair not seen on the host -- and
the endpoint stage keys and seals on `hostname`. The rule also reads `parent_image_path` and `hostname`, which the
endpoint fields listed in Part 2 do not include; an EDR that reports only the parent's GUID needs the parent's image
joined from the parent's own record before this stage.

### Cross-layer chained rules

These are the reason to build the lineage substrate at all. Each is expressed as an ordered sequence with
a bounded interval, joined on the lineage identifiers from Part 4.

**R-C-001 - Lateral movement chain.** Within 30 minutes, on one lineage chain: layer 3 fan-out
expansion (R-P-L3-005) on a source, then a layer 5 successful authentication to a new destination server
for the same `user_principal` bound to that source, then a layer 7 process creation with a novel
ancestry on that destination. No individual step needs to breach its own threshold.

**R-C-002 - TLS anomaly precedes beaconing** (command and control establishment). Layer 6 new client fingerprint (R-B-L6-001) on a host,
followed within 60 minutes by layer 3 beaconing (R-B-L3-002) from the same host to the destination that
the new fingerprint was used against.

**R-C-003 - Physical compromise chain.** Layer 1 transceiver substitution or a new port link event,
then a layer 2 binding of a novel OUI to that port, then a layer 3 flow from the resulting IP to a
management VLAN, all within 4 hours. This chain is the only reason the layer 1 pipeline pays for itself
and it justifies the whole TC-1 collection effort.

Ships as a saved search joined on the identifiers rather than on a lineage: the port's layer 1 event --
`transceiver_serial_changed` or `link_flaps` above zero -- is joined on the port to a layer 2 walk where
`oui_first_seen_on_port` is true, and the walk's MAC to a layer 3 flow with `dst_is_management` true, which the flow
carries from the DHCP lease that gave the device its address. Each step may precede the one before it by the
two-minute join tolerance the other chains allow, and the last must land within four hours of the first. The
`vlan_designations` lookup names the management VLAN the destination sits in. One risk record per port and MAC.

**R-C-004 - Staged exfiltration.** Layer 7 bulk data access (R-B-L7-002) by a principal, then within
2 hours a layer 4 transfer envelope breach (R-B-L4-005) from a host bound to that principal's active
session, then a layer 6 connection to a destination whose certificate issuer is novel for the
environment.

**R-C-005 - Credential replay across the stack.** One `user_principal` authenticating successfully at
layer 5 from two `src_ip` values that resolve, through the layer 2 binding table, to two different
physical `port_id` values in different `site_id` values, within a window shorter than physical travel
time. This is impossible travel with physical-layer corroboration, and it is far stronger than the
geolocation version because it does not depend on IP geolocation accuracy.

All five chains are asserted in
`tests/morpheus/determinism/test_campaign_harness.py`, over a corpus written as one estate seen by a collector at every layer
-- `tests/morpheus/determinism/campaign_pipeline.py` -- where an attacker completes all three steps and seven others
each fall one step short: the process before the login, the last step thirty-five minutes after the first, a login to
the principal's own server, a login from another address, a busy host's flat fan-out, a server running only its
routine, and the whole sequence onto a finance workstation rather than a server. The attacker reaches twenty-five new addresses, half what R-B-L3-001 fires on, which is what "no individual
step needs to breach its own threshold" means in practice. R-C-004's attacker exports, breaches and connects in that
order inside two hours; four others do all three with one relation broken -- the breach from an address another
principal's session held, the breach twenty minutes after logging off, the corporate issuer on the last connection,
and the export last rather than first. Every one of their exports and breaches is an R-B-L7-002 or R-B-L4-005 notable
on its own, which is the case for the chain: the single-layer rules see five identical exfiltrations and cannot say
which one was the principal who had just taken the data.

R-C-002 is asserted there too, rewritten to read events: a settled host's new stack to a destination and, fourteen
minutes later, its beacon there maturing, beside a beacon already running an hour before, a beacon to another
address, one maturing after sixty-seven minutes, and a host with five handshakes behind it.

R-C-005 is asserted there as well, on a principal who signs in at headquarters and, twenty minutes later, in Edinburgh, 534 km away.
Five others fall one step short: two ports at headquarters, the same journey in three hours, a second address no
lease names, a lease that had ended an hour before the sign-in, and a refused second attempt. Unlike the other four
it is **joined in the pipeline, not in the search**. The ladder above the rule is the identifier ladder: the
sign-in's `source_ip` goes to a workstation through the estate's DHCP leases, supplied the way the estate
harness supplies its directory, and the workstation to a `port_key` and `site_id` through the MAC bindings
{py:class}`~morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage` closes from the switches, both hops by
{py:class}`~morpheus.stages.lineage.binding_resolver_stage.BindingResolverStage` at the sign-in's own time. A
lease that has ended resolves nothing, which is the control that shows the binding is time-bounded rather than
remembered. **The window "shorter than physical travel time" is the impossible-travel speed**, R-D-L5-003's
900 km/h, measured between the sites rather than between geolocations:
{py:class}`~morpheus.stages.telemetry.tc5_travel_stage.TC5TravelStage` gained `location_column` and `locations`,
the estate's own record of where its sites are, and `column_prefix`, so the site journey is written to
`site_travel_*` beside the geolocation-based one rather than over it. The search reads only the sign-ins the stage
measured or anchored on, and carries the anchor forward so the notable names both ports. Its inverse is the
second sign-in made at a shared workstation the asset inventory names as one, at the principal's request.

R-C-003 is asserted there too, on a single-board computer plugged into a desk port at headquarters: the port's
link drops for the swap, the next walk of the switch's MAC table finds a vendor the port has never carried, the
device asks the DHCP server for an address, and a quarter of an hour later it opens SSH to the switches'
management interface. Three others each fall one step short: a laptop of the fleet's own vendor plugged in the same
way, which is no new vendor; a printer of a new vendor that only ever prints, which reaches no management address;
and a second single-board computer that reaches the management network from a desk whose link never drops, because
it sits behind the desk's own switch. Each control is shown quiet because of its one missing condition and nothing
else: drop that condition from the rule and it fires on the control as well. The port polls and the table walks
come from the same poller, as SNMP is deployed, and the flows reach the port by the MAC the lease recorded, so the
chain needs no lineage identifier spanning three layers. The rogue host is not invisible to the single-layer
rules -- its port's MAC count steps for R-B-L2-002 and its vendor is new to the VLAN for R-B-L2-006 -- but neither
can say that the device went on to reach the management network, and the printer steps both of them as well.

Six decisions come with R-C-001. **Layer 3 seals hourly.** The rule's "previous hour" is `window_id + 1`, which is
an hour only because every layer 3 corpus seals at 3600 seconds where `WindowSealStage` defaults to 300; the stanza
states the dependency, `tests/morpheus/determinism/test_first_detections.py` pins both corpora to it, and a
deployment sealing layer 3 at another period changes the join. **It reads the scored events, not other rules' notables.** R-C-002 first
correlated notables, which exist only once the detections have run and written them, and never returned a row
anywhere this fork could test; R-C-001 writes its steps' conditions into its own search and fires on pipeline output
alone, and R-C-002 now does the same. **Its steps are joined on values, not
on the lineage identifiers**, which is a departure from the text above: the three layers are sealed on three
different entities -- a source address, a principal, a host -- and no lineage chain holds all three. The flow's
`src_ip` is joined to the login's `source_ip`, and the login's target to the process's host on the keys both
pipelines render with {py:func}`~morpheus.utils.entity_key.normalize_hostname` -- `target_host_key` on the login,
`endpoint_host` on the process. A directory's `SRV-DB-02` and the endpoint agent's `srv-db-02` join without the search
folding case itself; each step's `lineage_id` is carried on the notable as evidence. **The target is a server
because the inventory says so**: the process step requires `ctx_device_role=server` from the TC-0 enrichment, and
a principal who does every step onto a finance workstation is the corpus's control. **The first step is a rise above
the source's own previous hour**, not R-P-L3-005, whose trajectory runs over hourly windows for hours and cannot sit
inside a thirty-minute chain. And **the login needs a field layer 5 did not have**: an identity provider's sign-in
names the client device and the application, not the host logged into, so
{py:class}`~morpheus.stages.telemetry.tc5_novelty_stage.TC5NoveltyStage` gained an optional target host column and
writes whether the principal had logged into that host before. `morpheus:score:l5` now accepts the two shapes a
sign-in and a host login have, the way `morpheus:score:l7` accepts its sub-classes.

R-C-004 adds two. **A session binds a transfer only while it is open**: the transfer's source address must be one a
session of the principal came from, and the session must have started before the transfer and not yet ended, because
an address outlives its session and the next person on it is not the principal. **"Novel for the environment" is its
own column**, `cert_issuer_new_to_estate`, kept by
{py:class}`~morpheus.stages.telemetry.tc6_certificate_stage.TC6CertificateStage` over the whole estate's handshakes
for thirty days and silent for the estate's first week. The per-destination reference R-D-L6-002 reads cannot answer
the question, because a destination seen for the first time has no reference and every issuer it presents is equally
unremarkable to it. The text leaves the third step's host and window open; the rule takes the breach's address and
the same two hours.

### Rule governance

Three requirements that are usually skipped and always regretted:

1. **Every rule carries its inverse.** For each rule, define what evidence would prove a firing benign.
   Without it, tuning becomes threshold inflation.
2. **Behavioral rules are versioned with their model.** A rule that references `max_abs_z` is meaningless
   without the model version that produced it. The rule's `inputs` list includes `model_version` for this
   reason, and the SIEM must store it.
3. **Chained rules declare their join tolerance.** `R-C-001` joins across four telemetry classes with
   different clock disciplines. The rule must state its tolerance window explicitly, and the tolerance
   must be at least twice the worst `clock_offset_ms` among the classes it joins.

R-C-001 declares 120 seconds, twice an assumed worst offset of sixty seconds, since nothing in this fork measures
`clock_offset_ms` yet: a step may precede the one it follows by up to that much and still count as after it, and the
harness moves the attacker's process one minute and then three minutes ahead of the login to show the boundary. Its
inverse is a change ticket for the target host covering the login, raised for the principal. R-C-004 declares the
same tolerance; its inverse is the issuer found among the estate's approved vendors, or the transfer matched to a
scheduled job on the host.

---

## Part 4: Chaining Layer 1-7 Lineage in Splunk

This is the hardest part of the design and the part that determines whether the rest of it produces
anything usable.

This part targets Splunk specifically, down to the configuration stanzas. The identifier ladder, the
hard-versus-soft join distinction, and the deterministic identifier construction that open the part are
SIEM-independent and port to any SIEM product; everything from [Splunk implementation](#splunk-implementation)
onward is Splunk-specific and is meant to be read as something to deploy rather than as an illustration.

### The identifier ladder

Cross-layer lineage works because each layer shares at least one identifier with the layer above and the
layer below. Written out, the ladder is:

```text
L1  site_id : device_id : port_id
              |
              |  switch MAC table + LLDP, time-bounded
              v
L2  mac_address  ------------------- vlan_id
              |
              |  DHCP lease or ARP binding, time-bounded
              v
L3  ip_address
              |
              |  5-tuple containment, time-bounded
              v
L4  flow_id = src_ip:src_port=dst_ip:dst_port     (also: community_id)
              |
              |  session-to-flow: source IP + time containment, or explicit session_id
              v
L5  session_id : user_principal
              |
              |  TLS handshake within the flow
              v
L6  ja4_client : certificate_fingerprint
              |
              |  request within the session; trace_id if instrumented
              v
L7  trace_id : request_id : operation
```

Two rungs run beside the ladder rather than along it, and this fork builds both:

```text
host      L3 ip_address --(DHCP lease)--> L2 mac_address --(EDR inventory)--> host_key
identity  L5 user_principal --(directory)--> dot1x_identity --(802.1X supplicant binding)--> L1/L2 port_key
```

The **host rung** is what makes one machine one entity at every layer. A flow, a packet, a handshake and a DNS
query name a host by its source address, and a process by the name its EDR agent reports. The address resolves
through the DHCP server's leases to the interface that held it and through the EDR agent's inventory to the
machine, which every layer then carries as `host_key`: the inventory's normalized host name, the same key
{py:class}`~morpheus.stages.telemetry.tc7_endpoint_stage.TC7EndpointStage` writes for a process. Both bindings are
closed by {py:class}`~morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage` from the servers' own records, a
lease held for the term the server granted, and
{py:class}`~morpheus.stages.lineage.chain_anchor_stage.ChainAnchorStage` roots a record's chain on the machine where
the hops reached one. A static address no lease names resolves to no machine and is rooted on its address, and a
phone on the corporate wireless resolves to an interface and no machine, because no EDR agent reports it. The
layer 6 composition looks the asset inventory up on `host_key` rather than on the address, which an address names
only for as long as its lease does.

The **identity rung** places a person at a port. The directory says which 802.1X identity a principal presents, and
the records the authenticator keeps, closed into supplicant bindings, say which port that identity was authorized
on. The estate corpus resolves desk sign-ins through both and writes `desk_identity` and `desk_port_key` with the
binding behind each. The SIEM holds the same rungs as lookups, refreshed from `binding:bucketed` -- `binding_l2_l3`
from an address to a MAC, `binding_l2` from a MAC to a port and `binding_l5_l2` from an identity to a port -- and
the identity walk report walks each sign-in to a port through them, beside the port the pipeline resolved.

The ladder's hard joins are used where the telemetry has them. A TLS handshake and a flow that share a
`community_id` are one connection, and a packet, a handshake or a SaaS export placed in the session that held its
source address carries that session's `session_key`; R-C-002 and R-C-004 join on those keys where present, fall
back on the value joins where not, and say which they used. R-C-002 takes the two ends from the record of the end that
opened the connection, because an exporter that reports each direction by itself gives the reply the same Community ID and
names the server as its source; and it takes them within the tenant, because two tenants' private addresses make the same
Community ID. Every resolution and every carried connection is also
written as a `morpheus:edge` record by {py:class}`~morpheus.stages.lineage.edge_emit_stage.EdgeEmitStage`, with the
join method and the chain the child was sealed into.

A Community ID names a five-tuple, and a five-tuple is not a connection, so the carried-connection join is bounded in
four ways by {py:mod}`~morpheus.utils.connection_join`. *Time*: a client's ports wrap, so a tuple unseen for an hour names a new
connection. *Order*: a router reports a flow when it ends, which is after the handshake inside it, so a record that
finds no lower layer waits for one and is joined in either order, to the nearest layer below it that has been seen by
then. *Scope*: two tenants can both have a
`10.0.0.5`, so the key includes `tenant_id`. *Translation*: a gateway gives one connection two tuples, and its flow
record is the only witness to both, so `CommunityIdStage` writes the outside one as `community_id_translated` and what
was seen on either side is joined through it, within thirty seconds of that record. The gateway gives the same outside
port to another client minutes later, whose handshake can be reported before the flow that says whose it is, so a
longer reach would join one client's handshake to another's flow. Records waiting and connections remembered are both bounded, and what
falls off is a missed join rather than a wrong one.

No single segment sees two of these layers, so each runner writes its own resolution edges and
[`join_connections.py`](https://github.com/kj299/Morpheus/blob/main/examples/behavioral_analytics/join_connections.py)
reads the layer 3, 4 and 6 records they delivered, late ones included, and writes the edges between them. It writes each
edge at least once: how far it read is part of the checkpoint that holds the open connections, so a run that dies part
way repeats edges rather than losing them or choosing others, and `link_uid` says which are the same.

One naming note before the joins. Layer 1 calls the device `device_id` and layer 2 calls it `switch_id`.
They are the same identifier under two names: both layers compose the port as `site_id:<device>:port_id`
through {py:mod}`~morpheus.utils.entity_key`, so the strings are identical, and the Splunk `binding_l1`
lookup below keys the layer 1 side on `switch_id` for the same reason. The join is on the composed key,
and nothing renames a column to make it.

Every arrow is a join, and every join is one of two kinds.

**Hard joins** are exact equality on a shared field: `flow_id` between layers 4 and 6, `session_id`
between layers 5 and 7 when the application propagates it, `trace_id` within layer 7. These are cheap,
exact, and should be used wherever the telemetry supports them. Most of the requirements in Part 2 exist
specifically to turn soft joins into hard ones.

**Soft joins** are time-bounded interval containments: an IP address belonged to a MAC only during a
lease interval; a MAC was on a port only during a binding interval; a session was active only during an
interval. These are correct only if both endpoints of every interval are known, which is why Part 2
insists on `bind_end` and explicit expiry records.

A soft join without an interval end is not a join. It is a guess, and it will produce confidently wrong
attribution during an incident.

### Deterministic lineage identifiers

Add a custom Morpheus stage, early in every layer segment, that computes three identifiers. All three are
pure functions of data already present, which is what makes the lineage reproducible on replay.

**Event identity.** A content-addressed identifier for the record:

```python
event_uid = sha256(
    collector_id || "\x1f" ||
    schema_version || "\x1f" ||
    origin_hash || "\x1f" ||
    str(collector_seq)
).hexdigest()[:32]
```

Using a unit-separator byte between fields prevents the concatenation ambiguity where
`("ab", "c")` and `("a", "bc")` hash identically. `collector_seq` rather than a row index makes the
identifier independent of how the collector batched the record.

**Link identity.** For each parent-child relationship discovered by a join:

```python
link_uid = sha256(
    parent_event_uid || "\x1f" ||
    child_event_uid  || "\x1f" ||
    relation_type    || "\x1f" ||
    join_method                        # "hard:flow_id" or "soft:dhcp_lease"
).hexdigest()[:32]
```

Recording `join_method` on the edge is what lets an analyst distinguish an exact attribution from an
inferred one, months later, without re-deriving the join.

**Chain identity.** For a correlation window, compute a Merkle root over the deduplicated, sorted
`event_uid` values in the chain:

```python
chain_root = merkle_root(event_uids)          # sorts and deduplicates internally
lineage_id = sha256(root_entity_key || window_id || chain_root).hexdigest()[:32]
```

Sorting and deduplicating before hashing makes `lineage_id` a function of chain membership alone, which
is the property that survives out-of-order delivery, redelivery, and replay. `window_id` is the
deterministic window identifier from Part 5.

These four functions ship as {py:mod}`~morpheus.utils.lineage`, and
{py:class}`~morpheus.stages.lineage.lineage_stamp_stage.LineageStampStage` applies the first two to a
message, declaring its outputs so the columns are preallocated:

```python
from morpheus.stages.lineage.lineage_stamp_stage import LineageStampStage

pipe.add_stage(
    LineageStampStage(config,
                      id_columns=["collector_id", "schema_version", "origin_hash", "collector_seq"],
                      parent_uid_column="parent_event_uid",
                      relation="carried_by",
                      join_method="hard:flow_id"))
```

The stage hashes on the host in both GPU and CPU execution modes. That is a deliberate trade: an
identifier whose value depended on which execution mode produced it would defeat the purpose of having
it. The cost is measurable, so budget for it rather than assuming it is free. Measured single-core on
the reference implementation:

| Path | Throughput |
| --- | --- |
| Community ID, realistic flow data (5k distinct tuples over 200k rows) | ~2.9M rows/s |
| Community ID, every row a distinct tuple | ~180k rows/s |
| `event_uid`, four fields, all rows unique | ~590k rows/s |

The 16x spread on Community ID is the tuple memoization, and it is why the stage belongs *after* the
flow rollup rather than on raw packets: rolled-up telemetry repeats tuples heavily, unaggregated
telemetry does not. `event_uid` cannot benefit from memoization at all, because the identifiers are
unique by construction, so its ~590k rows/s is the harder ceiling **among the stateless hashes**. At
layer 5 and layer 7 event volumes that is ample. At raw layer 3 and 4 packet rates it is not, and the
lineage stamp has to sit downstream of aggregation.

These are the two cheapest things the pipeline does, and quoting them alone was misleading about where
the cost is. The stateful stages hold per-entity state and are the real ceiling: `TC2BindingStage`
carries one open binding per MAC in the estate and `TC2AuthStage` one pending exchange per supplicant,
and both run their expiry on every row so that expiry lands on event time rather than on a batch
boundary. Measured on one MAC-table snapshot, a naive per-row scan of that state was quadratic in the
snapshot -- 8,000 rows took 2.0s, a 50,000-entry snapshot would take roughly 80s in one stage, and on
the five-minute snapshot cadence this section recommends a large estate would never catch up. Both
stages now skip a scan whose horizon has not advanced, which is exact and returns the snapshot path to
linear, at about 200k rows/s. Plan against that number, not against the hashes.

Where the host ceiling still binds, `LineageStampStage` offers an opt-in device path
(`use_gpu_hashing=True`) that computes the same SHA-256 digests through cuDF's `hash_values`. The
identifiers are still required to be byte-identical to the host path, and that requirement is enforced
rather than assumed: {py:mod}`~morpheus.utils.lineage_cudf` ships a digest-equivalence gate over probe
vectors, covering the separator boundary case, non-ASCII text, and negative integers, and the stage
runs it before the first device-hashed batch. If this cuDF's digests ever disagree with `hashlib`, the
pipeline fails closed instead of minting identifiers nothing else can reproduce. The device path
accepts only string and integer identifier columns and refuses nulls, because those are the cases
whose rendering is provably identical between the two implementations; anything else must be
pre-rendered as a string or stay on the host path.

Measured over two million rows on an RTX 5000 Ada laptop GPU, warmed and best of three: the device
path hashed ~57M rows/s against ~1.5M rows/s for the host path on the same machine's CPU, a 38x
speedup on the hashing alone. The comparison deliberately excludes the device-to-host copy that the
host path additionally pays inside a GPU pipeline, so the in-pipeline gain is larger. As with the
other figures in this section, treat these as one machine's measurement, not a specification.

Be precise about which constraint this lifts. The device path covers `event_uid` and `link_uid`
only, so a GPU pipeline that opts in can stamp lineage at raw layer 3 and 4 event rates. Community ID
remains host-only, and its worst-case ~180k rows/s still argues for computing it downstream of the
flow rollup, where memoization does the work; the placement advice earlier in this section stands for
that stage unchanged.

Emit the edges as a **separate stream** from the scored events, on its own Kafka topic and into its own
SIEM index. Edges are small, numerous, and queried with entirely different access patterns than events.
Denormalizing edges into event records seems simpler and makes the multi-hop walk in the next section
impossible to express efficiently.

### Community ID

For layers 3 and 4, emit `community_id` alongside `flow_id`. It is the widely adopted flow-hashing
convention: it orders the endpoint pair canonically before hashing, so both directions of a
bidirectional flow produce the same value, and it is computed identically by Zeek, Suricata, Elastic,
and most modern network tooling.

This one field turns most layer 3 and 4 joins from soft to hard, and it makes Morpheus output joinable
against network telemetry the enterprise already collects without any coordination. It is the single
highest-leverage decision in this entire section.

{py:class}`~morpheus.stages.lineage.community_id_stage.CommunityIdStage` implements version 1 of the
specification, including the ICMP and ICMPv6 message-type mapping:

```python
from morpheus.stages.lineage.community_id_stage import CommunityIdStage

pipe.add_stage(CommunityIdStage(config, src_ip_column="src_ip", dst_ip_column="dst_ip",
                                protocol_column="protocol", src_port_column="src_port",
                                dst_port_column="dst_port"))
```

Name the columns your frames actually carry. The stage defaults to `dest_ip` and `dest_port`, which are
the Splunk CIM spellings; every telemetry class in this fork emits `dst_ip` and `dst_port`, which is why
each composed pipeline passes them explicitly. Mixing the two is not a syntax error anywhere -- it is a
null column, and R-C-002 spent several increments grouping on one. The lineage reference corpus still uses
`dest_ip` and `dest_port`; its flows used to be sent on `morpheus:edge`, which is an edge stream now, and are not
sent to the SIEM at all.

Leave `seed` at its default of zero. The seed is part of the hash input, so a non-default value produces
identifiers that no other tool in the estate will agree with, which forfeits the entire benefit.

It is a key and not a connection. Join on it within a tenant and within a bounded time, and across an address
translation through `community_id_translated`; [Part 4](#part-4-chaining-layer-1-7-lineage-in-splunk) says why.

### Splunk implementation

Everything in this section ships as an installable app,
[`examples/splunk_lineage_app`](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/README.md). The stanzas
quoted below are the explanation; the app is the normative copy, and when the two disagree the app
is what was meant to run. The app's README lists the values that must match the Morpheus
pipeline configuration.

#### Getting data in

Four options, in descending order of preference:

1. **Kafka to Splunk Connect for Kafka.** `SiemWireSinkStage` to one topic per sourcetype, consumed by the
   connector configured in `examples/splunk_lineage_app/transport/kafka-connect-splunk.json`, which posts to the
   raw endpoint so the `props.conf` stanzas set `_time`. Backpressure is handled by Kafka, replay is possible
   by resetting consumer offsets, and Morpheus is decoupled from Splunk availability. Use this.
2. **HTTP Event Collector via `HttpClientSinkStage`.** Lower latency, no broker. But HEC failures become
   Morpheus backpressure, and there is no replay. Acceptable for low-volume high-priority streams only.
3. **File drop plus universal forwarder.** Highest durability, worst latency. Reasonable for the
   lineage edge stream, which is not latency-sensitive. The segment runners' `--output` files and the monitor
   stanzas in `examples/splunk_lineage_app/transport/inputs.conf` are this option.
4. **Elasticsearch as primary with Splunk federated search.** Viable if Elastic is already deployed;
   `WriteToElasticsearchStage` exists and works.

#### The event time wire format

`event_time` is an integer count of nanoseconds inside the pipeline, which is what
`window_id_from_timestamp` and the binding tables consume. It must not reach the SIEM that way. Splunk
anchors timestamp extraction on a prefix and applies a `strptime` format; a nineteen-digit integer
matches neither, and the failure is silent.

Render it before the sink. {py:class}`~morpheus.stages.output.siem_wire_stage.SiemWireStage` is what
does it, placed last, and naming the sourcetype is its whole configuration:

```python
from morpheus.stages.output.siem_wire_stage import SiemWireStage

pipe.add_stage(SiemWireStage(config, sourcetype="morpheus:score:l2"))   # 2026-08-30T18:25:00.123456UTC
```

Which columns it renders is deliberately not a parameter, because a parameter is somewhere the two
sides can disagree. It comes from {py:mod}`~morpheus.utils.siem_sourcetypes`, which records for each of
the app's twenty stanzas the column its `TIME_PREFIX` anchors on, and
`tests/morpheus/utils/test_siem_sourcetypes.py` checks that record against the configuration file
itself. Rendering the wrong column for a stanza requires those two halves to disagree first, and they
cannot disagree quietly.

A record usually carries more than one timestamp, and every one the sourcetype names is rendered rather
than only the anchor: a consumer reading `bind_start` off a closed binding should not find one field a
string and its sibling a nineteen-digit integer. Columns whose names end in `_ns` are left alone on
purpose. They are the exact values a consumer computes with -- `bind_gap_ns` is what R-D-L2-004
compares against a threshold -- and rounding them to microseconds to fit a timestamp format would
quietly change that arithmetic. Where a single column is all that is needed,
{py:func}`~morpheus.utils.siem_wire.render_event_time_series` is the same rendering without a stage.

That module also carries a fact the app could not previously state anywhere. None of the twenty
stanzas is without a producer in this fork any longer: every score sourcetype from layer 1 to 7 has
one, as does the host segment's, which shipped with its producer; the last two of the first fourteen, `context:identity` and `context:asset`, gained theirs with the TC-0 context
store, and the three the pipeline reports on itself with -- `morpheus:quarantine`, `morpheus:health` and
`morpheus:late` -- shipped with theirs, as did `context:application` and `context:network`, the store's application
and network kinds.
It was eight until the layer 5 stages landed, seven until `TC1BindingStage` gave `binding:l1` one, then
six, five, four and three as layers 3, 4, 6 and 7 landed, and two until the context store did -- the
sort of number that goes stale silently, which is why `tests/morpheus/utils/test_siem_sourcetypes.py`
asserts this sentence against the module rather than leaving a reader to compare them. While there were
any, each entry said what would have to be built, and the mechanism stays for the next stanza shipped
ahead of its producer. Recording them in one place is what kept a reader from taking "the app parses
seven layers" for "seven layers are implemented."

Measured on a live Splunk instance, ingesting the same event both ways through Morpheus's own Kafka
serializer: the rendered form lands at its true event time, three hours in the past. The unrendered
form lands at **index time**, dated to the moment of ingest. Nothing in the pipeline, the sink, or
Splunk reports an error.

The fallback is worse than that experiment first suggested. Splunk only reaches for index time when it
has nothing else; where an unparsable event follows a parsable one from the same source, it inherits
**the previous event's timestamp**. A partially broken stream therefore produces timestamps that are
wrong but entirely plausible, clustered near real events, and no threshold on `_indextime` will find
them. This is the failure mode the four-timestamp discipline in [Handling time
correctly](#handling-time-correctly) exists to prevent, and it starts here, at the rendering.

Two consequences worth stating. The rendering is microsecond precision, matching Splunk's `%6N`, and
truncates rather than rounds, so an event never crosses a window boundary it did not cross; carry the
exact integer in a separate field where nanosecond fidelity has to survive the hop. And the
`event_time` rendering is a fourth shared contract between the pipeline and the SIEM, alongside the
bucket width, the binding retention, and the Community ID seed. Three test files enforce it by reading
the shipped `props.conf` directly rather than a copy of its values, so the two sides cannot drift
apart: `test_siem_wire.py` on the rendering, `test_siem_sourcetypes.py` on which column each stanza
anchors on, and `tests/morpheus/determinism/test_siem_wire_contract.py` on the whole path -- the frames
the composed pipelines actually emit, through the stage, through the same serializer the Kafka sink
uses, then parsed with each stanza's own `TIME_PREFIX` and `TIME_FORMAT` and checked against the
nanoseconds the pipeline started with. Each carries its negative control: the unrendered frame must
fail to parse, or the assertion proves nothing.

#### Index and sourcetype layout

Nine indexes, split by volume and retention rather than by layer. The five that carry the records themselves are
listed here; `behavior_risk`, `behavior_health`, `behavior_quarantine` and `behavior_late` are declared the same way
in the app's `indexes.conf`:

```ini
# indexes.conf
[behavior_events]
homePath   = $SPLUNK_DB/behavior_events/db
coldPath   = $SPLUNK_DB/behavior_events/colddb
thawedPath = $SPLUNK_DB/behavior_events/thaweddb
frozenTimePeriodInSecs = 34128000

[behavior_lineage]
homePath   = $SPLUNK_DB/behavior_lineage/db
coldPath   = $SPLUNK_DB/behavior_lineage/colddb
thawedPath = $SPLUNK_DB/behavior_lineage/thaweddb
frozenTimePeriodInSecs = 2592000

[behavior_bindings]
homePath   = $SPLUNK_DB/behavior_bindings/db
coldPath   = $SPLUNK_DB/behavior_bindings/colddb
thawedPath = $SPLUNK_DB/behavior_bindings/thaweddb
frozenTimePeriodInSecs = 34560000

[behavior_context]
homePath   = $SPLUNK_DB/behavior_context/db
coldPath   = $SPLUNK_DB/behavior_context/colddb
thawedPath = $SPLUNK_DB/behavior_context/thaweddb
frozenTimePeriodInSecs = 34560000

[behavior_summary]
homePath   = $SPLUNK_DB/behavior_summary/db
coldPath   = $SPLUNK_DB/behavior_summary/colddb
thawedPath = $SPLUNK_DB/behavior_summary/thaweddb
frozenTimePeriodInSecs = 34128000
```

Sourcetypes within them:

```text
index=behavior_events     sourcetype=morpheus:score:l<N> | morpheus:score:host     # one per layer, and the host segment
index=behavior_lineage    sourcetype=morpheus:edge
index=behavior_bindings   sourcetype=binding:l1 | binding:l2 | binding:l2:open | binding:bucketed
index=behavior_summary    sourcetype=stash               # written by collect
index=behavior_context    sourcetype=context:identity | context:asset | context:application | context:network
index=behavior_risk       sourcetype=stash               # written by each detection's collect
index=behavior_health     sourcetype=morpheus:health
index=behavior_quarantine sourcetype=morpheus:quarantine
index=behavior_late       sourcetype=morpheus:late
```

`behavior_summary` holds the 5-minute per-layer score rollups, which R-P-L3-005 reads; it is
populated by a scheduled search rather than by Morpheus directly, and its retention matches
`behavior_events`, whose rows it sums. Its
sourcetype stays at `collect`'s default (`stash`) deliberately: that is what keeps summary volume
exempt from license metering, so consumers filter on the index alone.

Four deliberate choices here.

**Events are retained for 395 days and bindings and context for 400.** The 395 are the thirteen months
Part 2 asks of TC-1, TC-5, TC-6 and TC-7, and every index derived from a scored event -- the summary, the
risk records, the health records, the quarantine and the late rows -- keeps them too. Bindings outlast the
events by design: they are the only thing that makes a historical attribution reconstructible, an incident
investigated in month twelve needs to know which host held an address in month one, and if the binding has
aged out, the layer 3 event that survived is unattributable. Bindings are also two to three orders of magnitude smaller than events,
so the long retention is close to free. Getting this backwards, with long event retention and short
binding retention, is a common and expensive mistake.

**Edges are retained for 30 days**, shorter than events. An edge is derivable from the events it links, so
a chain older than the edge retention can be rebuilt if it ever matters. Edge volume is high enough that
matching event retention roughly doubles the total storage bill for something rarely queried past a month.

**Separating bindings from events is what makes the time-bounded joins tractable**, because bindings are
low-volume enough to be replicated into a KV Store collection for lookup-speed access.

#### Parsing and timestamps

Every stream is JSON. The setting that matters is the timestamp: Splunk's default is to find a timestamp
anywhere in the payload, and with four timestamps in the envelope it will regularly pick the wrong one.

```ini
# props.conf
[morpheus:score:l3]
KV_MODE            = json
SHOULD_LINEMERGE   = false
TRUNCATE           = 0
TIME_PREFIX        = "event_time"\s*:\s*"
TIME_FORMAT        = %Y-%m-%dT%H:%M:%S.%6N%Z
MAX_TIMESTAMP_LOOKAHEAD = 32
MAX_DAYS_AGO       = 395
category           = Custom
```

`TIME_PREFIX` anchored to `event_time` is the single most important line in the Splunk configuration.
Without it, `_time` drifts toward `ingest_time` and every windowed rule silently becomes a rule about when
the pipeline was busy. `MAX_DAYS_AGO` must exceed the longest backfill you intend to run, or replayed
history is quietly rejected. The app sets it to 395 on every score stanza and on `morpheus:late`, the
retention of `behavior_events`, so any window the index still holds can be replayed into it.

Repeat the stanza per layer, or use a single `morpheus:score` sourcetype with `osi_layer` as a field. One
sourcetype per layer is worth the duplication because it lets an estate that shortens retention set
different `MAX_DAYS_AGO` values, since SaaS audit APIs at layer 7 backfill far later than NetFlow at layer 3, and because it makes index-time
routing per layer possible later without reindexing.

`KV_MODE = json` extracts at search time, which keeps the index small. `tstats` cannot see search-time
fields, so the acceleration path is data model acceleration rather than raw `tstats`, which is what the
[acceleration section](#acceleration-and-determinism-in-splunk) assumes. The alternative,
`INDEXED_EXTRACTIONS = json` with `KV_MODE = none`, makes `tstats` work directly against the raw index at
the cost of a substantially larger index. Choose one and record which, because the queries differ.

#### CIM mapping

Map to the Common Information Model so existing Splunk content works against this data without
modification:

| Telemetry class | CIM data model | Key field mappings |
| --- | --- | --- |
| TC-2 | Network Sessions | `mac`, `vlan`, `dest_ip`, `duration` |
| TC-3, TC-4 | Network Traffic | `src`, `dest`, `src_port`, `dest_port`, `bytes_in`, `bytes_out`, `action` |
| TC-5 | Authentication | `user`, `src`, `action`, `app`, `authentication_method` |
| TC-6 | Certificates | `ssl_issuer`, `ssl_subject`, `ssl_hash`, `ssl_version` |
| TC-7 | Web, Endpoint, Change | `url`, `http_method`, `status`, `process`, `parent_process` |

Add the Morpheus-specific fields (`mean_abs_z`, `max_abs_z`, per-feature `*_z_loss`, `model_version`,
`config_hash`, `event_uid`, `lineage_id`) as an extension rather than trying to force them into existing
CIM fields. `risk_score` maps cleanly onto the Risk data model if Enterprise Security is in play.

#### Time-bounded binding lookups

Splunk's `lookup` command matches on equality, not on interval containment. An exact interval join is
expressible in SPL and does not perform at enterprise volume, so the containment has to be precomputed:
every binding is expanded across the time buckets its interval touches, and the lookup matches on
`(key, bucket)`.

Joining against a discretized bucket is an approximation, and it is the right one: it is deterministic,
it is fast, and its error is bounded by the bucket width. State the bucket width in every rule that
depends on it. At a 300-second bucket, an event can be attributed to a binding that had already expired by
up to 300 seconds, which matters for a DHCP lease that churned within the bucket and does not matter for a
switch port binding that lasts for months.

**Compute the expansion in Morpheus, not in Splunk.**
{py:class}`~morpheus.utils.binding_table.BindingTable` holds the intervals and
{py:meth}`~morpheus.utils.binding_table.BindingTable.to_bucketed_frame` performs the expansion, applying
the same tie-break that the in-pipeline resolver applies:

```python
from morpheus.utils.binding_table import BindingTable

leases = BindingTable.from_dataframe(lease_df,
                                     name="dhcp_lease",
                                     key_column="ip",
                                     value_columns=["mac", "port_id", "switch_id"],
                                     start_column="bind_start",
                                     end_column="bind_end",
                                     open_end_duration_ns=8 * 3600 * 10**9)   # cap at the lease time

lookup_rows = leases.to_bucketed_frame(bucket_seconds=300, key_name="ip")
```

Doing the expansion once, upstream, is what keeps the two sides consistent. If Splunk discretizes
independently of the pipeline, a chain assembled in SPL can disagree with the columns Morpheus already
resolved on the same event, and reconciling that during an incident is miserable.

Two properties of the expansion are worth stating explicitly, because both are load-bearing:

- **Exactly one row per key and bucket.** Where several bindings land in one bucket, which happens
  whenever a lease churns faster than the bucket width, the most recent start wins. A multi-valued
  lookup would make `lookup` return an unpredictable row.
- **`open_end_duration_ns` is mandatory for open intervals.** A binding with no observed end is rejected
  unless you say how long to assume it lasted. This is the guide's own rule, enforced in code: a soft
  join against an unbounded interval is a guess.

**Resolve in the pipeline as well.** Splunk-side lookups serve ad-hoc investigation; the scored event
should already carry its resolution so that a rule at layer 3 can reference a physical port without a
join at all. {py:class}`~morpheus.stages.lineage.binding_resolver_stage.BindingResolverStage` does this at
full interval precision, with no bucketing error:

```python
from morpheus.stages.lineage.binding_resolver_stage import BindingResolverStage

pipe.add_stage(BindingResolverStage(config,
                                    binding_table=leases,
                                    key_column="src_ip",
                                    time_column="event_time",
                                    uid_column="binding_uid"))
```

Every row comes out with a `resolution_method` of either `soft:dhcp_lease` or `unresolved`, and resolved
rows carry `binding_uid`, the content-addressed identifier of the exact lease used. That field is what
makes an attribution auditable eleven months later: the analyst does not have to re-derive which lease was
in force, because the event names it.

Rows that do not resolve stay in the stream marked `unresolved` rather than being dropped. A dropped row
looks like an absence of activity, which is the worst possible failure mode for a detection pipeline.
Alert on the unresolved rate. A rising rate means the collector is losing expiry records, and every
attribution it produces is suspect. `BindingTable` counts overlapping intervals at construction for the
same reason and logs a warning.

**Define the lookup.** The KV Store collection and its lookup definition, illustratively; the app's
`collections.conf` and `transforms.conf` are the authority, and they add six more collections (the current-state layer 1 bindings, the layer 2 and 802.1X
rungs, the two watchlists and the LLDP adjacency), `binding_uid` on the layer 1
lookups, and a `_key` field this listing omits:

```ini
# collections.conf
[binding_l2_l3_collection]
enforceTypes = true
field.ip          = string
field.bucket      = number
field.mac         = string
field.port_id     = string
field.switch_id   = string
field.binding_uid = string
accelerated_fields.by_ip_bucket = {"ip": 1, "bucket": 1}

[binding_l1_history_collection]
enforceTypes = true
field.port_id                  = string
field.switch_id                = string
field.bucket                   = number
field.site_id                  = string
field.transceiver_serial       = string
field.lldp_neighbor_chassis_id = string
field.binding_uid              = string
accelerated_fields.by_port_bucket = {"port_id": 1, "switch_id": 1, "bucket": 1}
```

```ini
# transforms.conf
[binding_l2_l3]
external_type = kvstore
collection    = binding_l2_l3_collection
fields_list   = _key, ip, bucket, mac, port_id, switch_id, binding_uid

[binding_l1]
external_type = kvstore
collection    = binding_l1_collection
fields_list   = _key, port_id, switch_id, site_id, transceiver_serial, lldp_neighbor_chassis_id, binding_uid

[binding_l1_history]
external_type = kvstore
collection    = binding_l1_history_collection
fields_list   = _key, port_id, switch_id, bucket, site_id, transceiver_serial, lldp_neighbor_chassis_id, binding_uid
```

The accelerated field definition is not optional. Without it, every `lookup` against a collection holding
tens of millions of bucket rows is a collection scan, and the chain queries below become unusable at
exactly the moment they are needed.

Layer 1 is two lookups where layer 2 is one, and the reason is worth stating because the obvious single
lookup is wrong in a way nothing reports. `binding_l1` is keyed on the port alone, so it holds one row per
port and that row is the port's latest interval: what is in it now. For every port whose optic has never
been touched -- which is nearly every port in any estate -- that one row is the correct answer for every
instant in the retention period, and bucketing it would cost a row per port per bucket to keep repeating
the same answer. For a port whose optic *has* been replaced, the same row is confidently wrong about every
moment before the replacement, and a search asking about last Tuesday gets Wednesday's optic with nothing
to indicate the mismatch.

`binding_l1_history` is where that case goes: the intervals the current row has overwritten, and only
those, expanded across buckets. A port that never changed has nothing superseded and appears here not at
all, so the collection is proportional to the estate's churn rather than to its size, which is what makes
a historical layer 1 lookup affordable at all.

The history's bucket is a day rather than the 300 seconds layer 2 uses, and the width follows the length
of the intervals rather than their importance. A DHCP lease lasts hours, so five-minute buckets divide it
into a bounded handful of rows. A transceiver sits in a port for months, and expanding one of those at
five minutes runs past `max_buckets_per_binding` before the optic is five weeks old. Bucketing a long
interval finely buys precision the poller never had and pays for it by the row.

#### Populating the lookups

Morpheus publishes the expanded rows to `index=behavior_bindings sourcetype=binding:bucketed`, and a
scheduled search materializes them into the KV Store:

```ini
# savedsearches.conf
[Binding lookup - L2/L3 refresh]
enableSched          = 1
cron_schedule        = */5 * * * *
dispatch.earliest_time = -20m@m
dispatch.latest_time   = -5m@m
realtime_schedule    = 0
search = index=behavior_bindings sourcetype=binding:bucketed binding_table=dhcp_lease \
| eval bucket = floor(_time / 300), _key = ip . "|" . bucket \
| table _key ip bucket mac port_id switch_id binding_uid \
| outputlookup binding_l2_l3 append=t key_field=_key
```

Three details carry the weight:

- **`_key` is a deterministic composite of the lookup's own key fields.** That makes the write idempotent:
  a re-run, a replay, or an overlapping schedule window overwrites the same document instead of appending
  a duplicate. This is control 11 from Part 5 applied at the SIEM boundary, and without it a retry
  silently corrupts the lookup.
- **`realtime_schedule = 0`** puts the search on continuous scheduling, so a run skipped during a restart
  is caught up rather than abandoned. With the default, a skipped run leaves a permanent hole in the
  lookup and every event in that window becomes unattributable.
- **The window trails by five minutes and is three times the schedule interval.** The lag absorbs indexing
  latency; the overlap means a single late-arriving binding still lands, and the idempotent `_key` makes
  the overlap harmless.

Expiry is a separate job, because `outputlookup append=t` never removes anything:

```ini
[Binding lookup - L2/L3 expiry]
enableSched   = 1
cron_schedule = 17 3 * * *
search = | inputlookup binding_l2_l3 \
| where bucket >= floor((now() - 34560000) / 300) \
| outputlookup binding_l2_l3 key_field=_key

[Binding lookup - L1 history expiry]
enableSched          = 1
cron_schedule        = 47 3 * * *
realtime_schedule    = 0
search = | inputlookup binding_l1_history \
| where bucket >= floor((now() - 34560000) / 86400) \
| outputlookup binding_l1_history key_field=_key
```

The current-state `binding_l1` collection needs no expiry job: it holds one row per port, and a
decommissioned port's row is the last true thing known about it, so there is nothing there that grows.

This is the one place `now()` is acceptable, because the job is maintenance rather than detection and its
output is never compared across runs. Every search whose result a rule depends on must still use
`info_max_time`.

Run the expiry job at an hour when the refresh job is least likely to be mid-write, and keep its retention
aligned with `frozenTimePeriodInSecs` on `behavior_bindings`. A lookup that expires before the index does
produces the same unattributable-event failure as losing the index itself.

#### Walking the ladder

The multi-hop walk, expressed with `stats` rather than `transaction`. Use `transaction` nowhere in this
architecture: it is memory-bound, it silently truncates on large event counts, and its results depend on
event arrival order, which breaks determinism.

Single hop, layer 3 to layer 2 to layer 1, resolving an IP to a physical port:

```spl
index=behavior_events sourcetype=morpheus:score:l3 dsts_per_src>=50
| eval bucket=floor(_time/300), l1_bucket=floor(_time/86400)
| lookup binding_l2_l3 ip AS src_ip bucket OUTPUT mac port_id switch_id
| lookup binding_l1_history port_id switch_id bucket AS l1_bucket OUTPUT site_id transceiver_serial lldp_neighbor_chassis_id
| lookup binding_l1 port_id switch_id OUTPUT site_id AS site_now transceiver_serial AS transceiver_now lldp_neighbor_chassis_id AS neighbor_now
| eval site_id = coalesce(site_id, site_now), transceiver_serial = coalesce(transceiver_serial, transceiver_now), lldp_neighbor_chassis_id = coalesce(lldp_neighbor_chassis_id, neighbor_now)
| table _time src_ip mac port_id switch_id site_id transceiver_serial dsts_per_src event_uid lineage_id
```

The last hop is two lookups and a coalesce, and the order carries the meaning. The history is consulted
first and answers only for the ports and days where the current row is wrong; everything else misses it
and falls back. Reversing the two, or dropping the history hop for brevity, answers every historical
question in the present tense and looks exactly the same while doing it.

Full chain assembly from the edge index. This is the query that makes R-C-001 through R-C-005
expressible. {py:class}`~morpheus.stages.lineage.edge_emit_stage.EdgeEmitStage` writes the records it reads: one per
binding a resolver placed a record through and one per layer a connection was seen at above the first, each with
the parent and child `event_uid`, the relation, the `join_method`, the layer at each end and the child's
`lineage_id`. The estate and the campaign emit them, and the sample events hold 2771 (gap G43, closed by #63). An
edge has a layer at each end rather than one, so the layers are both:

```spl
index=behavior_lineage sourcetype=morpheus:edge earliest=-30m
| eval layer = mvappend(parent_osi_layer, child_osi_layer)
| stats values(child_event_uid)  AS children
        values(parent_event_uid) AS parents
        values(join_method)      AS methods
        values(layer)            AS layers
        min(_time) AS chain_start
        max(_time) AS chain_end
        dc(layer) AS layer_span
  by lineage_id
| where layer_span >= 3
| eval chain_duration = chain_end - chain_start
```

To attach the scores, do not reach for `join`. Its subsearch silently truncates at 50,000 rows by
default, which is the same failure mode this document rejects `transaction` for, and it fails exactly
when the environment is busy enough to matter. Union the sources and let a single `stats` do the
correlation. The scored events carry the methods every resolver recorded when it attributed them,
`resolution_methods`, and the edges carry their own `join_method`; the chain's methods are both. The edges carry no
`osi_layer` of their own, so the layer span is counted on the scored events alone. The risk is on neither: each
detection writes it to `behavior_risk`, so those records are the third source, counted once each:

```spl
(index=behavior_lineage sourcetype=morpheus:edge) OR (index=behavior_events sourcetype=morpheus:score:l* window_complete=true) OR (index=behavior_risk rule_id=*) earliest=-45m latest=-15m
| dedup index rule_id entity_key lineage_id _time keepempty=true
| makemv delim=" " lineage_id
| makemv delim=";" resolution_methods
| eval layer = if(index="behavior_risk", null(), osi_layer),
       layer_time = if(index="behavior_risk", null(), _time),
       risk = if(index="behavior_risk", risk_score, null())
| stats dc(layer)       AS layer_span
        min(layer_time) AS chain_start
        max(layer_time) AS chain_end
        max(max_abs_z)  AS peak_z
        sum(risk)       AS total_risk
        values(rule_id) AS rules
        values(resolution_methods) AS methods
        values(join_method)        AS edge_methods
  by lineage_id
| eval methods = mvdedup(mvappend(methods, edge_methods))
| where layer_span >= 3
| where total_risk >= 60 OR (layer_span >= 4 AND peak_z >= 4.0)
| eval chain_duration = chain_end - chain_start
| sort - total_risk
```

This works because all three carry `lineage_id`, which is the entire point of minting it upstream.
The `layer_span >= 3` filter is what keeps it cheap: the overwhelming majority of chains are
single-layer and are discarded before anything expensive happens.

Ordered-sequence detection for a specific chained rule, R-C-002, reading each step's events and joining them on
the pair both steps share:

```spl
index=behavior_events sourcetype=morpheus:score:l6 window_complete=true ja4_client_first_seen=true ja4_client_observations>=20
| addinfo
| where _time >= info_min_time + 7200
| eval t_tls = _time
| rename lineage_id AS tls_lineage
| fields tenant_id src_ip dst_ip t_tls ja4_client tls_lineage
| join type=inner max=0 tenant_id src_ip dst_ip
    [search index=behavior_events sourcetype=morpheus:score:l3 window_complete=true flow_regularity_mature=true
            flow_interval_cv<0.15 flow_size_cv<0.15
     | stats min(_time) AS t_beacon values(lineage_id) AS beacon_lineage BY tenant_id src_ip dst_ip]
| where t_beacon >= t_tls - 120 AND t_beacon - t_tls <= 3600
| eval gap = t_beacon - t_tls, rule_id = "R-C-002", risk_score = 70
```

Requiring the beacon after the fingerprint enforces the ordering, which is the entire point of a chained rule. A
rule that matches the same two events in either order is a co-occurrence rule and should be labeled as one. The
120 seconds is the rule's declared join tolerance, from the governance above: the two steps come from different
sensors, and an ordering tested as `gap > 0` inverts on sub-millisecond disagreement between them. It was written
that way first, over the two detections' notables, and it never returned a row anywhere this fork could test,
because notables exist only once the detections have run and written them; it now reads the events, as R-C-001
and R-C-004 do.

`min(_time)` is the first beacon the search read, which is the first there was only if the time before the fingerprint
was read too. The `addinfo` line leaves out a fingerprint in the first two hours of the range, whatever the range is,
because there the search cannot tell a beacon that began from one that was already running.

#### Scheduling the detections

The queries above are the logic. Turning one into a detection that fires reproducibly is a matter of the
stanza around it. The app's stanza does more than this one: it takes the pair from the flow record of the connection's opener where one in
the tenant shares the handshake's `community_id`, reduces to one row per pair, writes that row to `behavior_risk` with its
rule's `thresholds_hash`, and suppresses on `tenant_id,src_ip,dst_ip` for five hours:

```ini
# savedsearches.conf
[R-C-002 - TLS anomaly precedes beaconing]
enableSched            = 1
cron_schedule          = */15 * * * *
dispatch.earliest_time = -5h@m
dispatch.latest_time   = -15m@m
realtime_schedule      = 0
schedule_window        = 5
allow_skew             = 5m
description = A settled host's new TLS client fingerprint to a destination, followed within one hour by \
              that host beaconing to that destination. Join tolerance 120s. Determinism tier D1.
search = index=behavior_events sourcetype=morpheus:score:l6 window_complete=true ja4_client_first_seen=true ja4_client_observations>=20 \
| addinfo \
| where _time >= info_min_time + 7200 \
| eval t_tls = _time \
| rename lineage_id AS tls_lineage \
| fields tenant_id src_ip dst_ip t_tls ja4_client tls_lineage \
| join type=inner max=0 tenant_id src_ip dst_ip [search index=behavior_events sourcetype=morpheus:score:l3 window_complete=true \
    flow_regularity_mature=true flow_interval_cv<0.15 flow_size_cv<0.15 \
    | stats min(_time) AS t_beacon values(lineage_id) AS beacon_lineage BY tenant_id src_ip dst_ip] \
| where t_beacon >= t_tls - 120 AND t_beacon - t_tls <= 3600 \
| eval gap = t_beacon - t_tls, rule_id = "R-C-002", risk_score = 70
action.correlationsearch.label   = R-C-002
```

Point by point, because each line is there to prevent a specific failure:

- **`dispatch.latest_time = -15m@m`, never `now`.** The 15-minute trailing edge is the lateness horizon
  from Part 5. A search ending at `now` includes whatever happened to be indexed at the moment it ran, so
  two runs over the same nominal window return different results and the rule is not reproducible. The
  `@m` snap matters as much as the offset: without it the window boundary moves with the scheduler's
  jitter.
- **The window is 5 hours for a rule with a 1-hour `maxspan`.** A sequence rule needs a search window of
  at least the span plus the schedule interval plus the lateness horizon, or a chain straddling a window
  boundary is never seen by either run. Getting this wrong produces a rule that works in testing, where
  events are dense, and misses in production, where they are not. Three hours hold that with room to spare.
- **The other two hours, and the `addinfo` line, are for what the rule must not report.** A beacon already running
  before the fingerprint is not the chain, and the search can only know it was running if it read the time before the
  fingerprint. A window of three hours was once thought to hold that time, and it does until the fingerprint reaches the
  old end of it: then nothing earlier was read, the running beacon seemed to begin there, and the chain was reported
  about three hours late. A fingerprint in the first two hours of the window is therefore not judged; an earlier run
  judged it with the time before it in view. Two hours is as slow as a beacon this rule can see gets:
  {py:class}`~morpheus.stages.telemetry.tc3_beacon_stage.TC3BeaconStage` keeps a day of arrivals and publishes nothing
  under twelve intervals.
- **`schedule_window = 5` and `allow_skew = 5m`** let the scheduler move the run to reduce contention.
  Both are safe *only because* the time range is absolute rather than relative to the run: the search
  returns the same rows whenever it actually executes. With `latest_time = now` they would be a source of
  nondeterminism rather than a scheduling convenience.
- **`realtime_schedule = 0`** again, for the same reason as the lookup jobs: catch up rather than skip.
- **The pair is `(src_ip, dst_ip)`, and the spelling is the point.** This listing said `dest_ip` until
  layer 6 shipped and gave the rule its first chance to return a row. `dest_ip` is the Splunk CIM name and
  upstream Morpheus's default column; every detection in this fork emits `dst_ip`. A chained rule grouping
  on a field its inputs do not publish does not fail and does not return nothing -- it puts a null in one
  of two group keys on every notable, collapses the window into a single group, and reports any
  fingerprint against any beacon. That is worse than a rule that cannot fire, because a rule that cannot
  fire is visible. `tests/morpheus/utils/test_splunk_field_contracts.py` had passed throughout, since
  `dest_ip` *is* produced -- by the lineage pipeline, which is not the layer this rule reads. It now asks
  the narrower question a chained rule needs: whether each step's layer puts the field on its own events.

Overlapping windows mean a chain can match on consecutive runs. Deduplicate on
`(rule_id, src_ip, dst_ip)`, as the app's suppression does, rather than by narrowing the window. The alternative trades duplicate alerts for
missed ones, which is the wrong trade. The pair is stable across runs by construction, which is what makes
this deduplication reliable rather than best-effort; the two steps' lineage identifiers ride along as evidence,
because a fingerprint and a beacon are sealed by different pipelines and share no chain.

For rules driven off the summary index rather than the raw index, the same stanza applies with
`index=behavior_summary` and a longer `dispatch.earliest_time`, since summary rows are written on a
5-minute cadence and are themselves subject to the lateness horizon.

#### Acceleration and determinism in Splunk

- Use `tstats` against accelerated data models for the volume layers. Accept that acceleration introduces
  a summarization lag and document it in each rule's expected detection latency.
- Summary-index the per-layer scores at 5-minute granularity. Chained rules should run against the summary,
  not the raw index, which makes their runtime independent of raw volume and their results independent of
  index-time variability. Status: only R-P-L3-005 reads the summary today; the five shipped chained rules
  read scored events in `behavior_events`, and Chain assembly reads the detections' own risk records in
  `behavior_risk`, which every detection writes with `| collect`.
- Pin every scheduled search to a fixed relative time range with a lag offset that exceeds the lateness
  horizon from Part 5. A search with `earliest=-30m latest=now` produces different results depending on
  when it runs. `earliest=-45m latest=-15m` does not.
- Never use `now()` inside a search that must be reproducible. Use `info_max_time`.

### A graph store alongside Splunk

Splunk is the detection and alerting surface. It is a poor investigation surface for open-ended multi-hop
questions, because every additional hop is another `stats` over another index and the query cost grows
with the estate rather than with the answer.

For investigation, fan the edge stream out to a property graph as well (Neo4j, or the RAPIDS `cugraph`
stack, which this fork does not install). Questions such as "every layer 7 operation
reachable from this physical port in the last 24 hours" are one Cypher clause and a page of SPL. This is
an addition, not an alternative: the same Kafka topic feeds both, the graph carries no detection logic,
and nothing in Part 3 depends on it.

The upstream [`examples/gnn_fraud_detection_pipeline`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/gnn_fraud_detection_pipeline), removed by the
audit's ruling D1, showed the pattern for scoring a graph with a GNN once it is
built. The same technique applies to scoring lineage chains directly rather than scoring their
constituent events, which is the natural next step once the edge stream has been running long enough to
have a labeled history.

### If the SIEM is not Splunk

This part is deliberately Splunk-only. The pieces that transfer without change are the ones that live
upstream of the SIEM: the identifier ladder, `event_uid` / `link_uid` / `lineage_id`, `community_id`, the
binding tables, and the four-timestamp discipline. Those are properties of the data Morpheus emits.

What does not transfer is everything from the index layout down. Two things are worth knowing before
porting:

- **Ordered-sequence detection is where backends differ most.** The sequence idiom above
  exists because SPL has no native ordered-sequence operator that is safe at volume. Backends that do
  have one, such as Microsoft Sentinel's `scan` and Elastic's EQL `sequence`, express the chained rules in
  Part 3 far more directly, and a port should use them rather than transliterating the SPL.
- **The bucketed binding lookup is a workaround for equality-only lookups.** A SIEM product with interval
  joins should use them and skip the discretization, which removes the bounded attribution error
  described above.

### Handling time correctly

Four distinct timestamps must be kept separate throughout, and conflating any two of them is the most
common way this architecture fails in production:

| Timestamp | Meaning | Used for |
| --- | --- | --- |
| `event_time` | When it happened | All windowing, all joins, all rules |
| `observed_time` | When the sensor saw it | Sensor health monitoring, join tolerance calculation |
| `ingest_time` | When Morpheus received it | Pipeline latency monitoring only |
| `_indextime` | When the SIEM stored it | Operational monitoring only |

Splunk's `_time` must be set from `event_time`, never from ingest. Set a **lateness horizon** per
telemetry class, typically 15 minutes for network and 60 minutes for SaaS audit APIs, which are
notoriously delayed. A window is sealed only after the horizon has elapsed. Records arriving after the
seal go to a late-arrival index and trigger a documented backfill procedure, rather than silently
mutating an already-published result. Status: built (gap G61, closed). `WindowSealStage` marks late rows `is_late=true`
and `window_complete=false`; they go to `morpheus:late` in `behavior_late`, every detection over scored events reads
`window_complete=true`, `Late arrivals by class` counts them, and the backfill procedure is in the app's README.

---

## Part 5: Preserving Determinism in the Output

### Why it is worth the cost

Determinism is not an aesthetic preference. Three concrete consequences:

- **Investigation.** An analyst who reruns a detection over the same data and gets a different answer
  cannot build a timeline anyone will defend.
- **Tuning.** If output varies run to run, the effect of a threshold change is unmeasurable, because the
  change is confounded with run-to-run variance.
- **Evidence.** In regulated environments or litigation, "the system produced this alert and here is the
  exact configuration and model that produced it" is a requirement, not a nicety.

Determinism costs throughput. The controls below are ordered so that the cheap ones come first and the
expensive ones are clearly marked, and so a deployment can choose its tier per pipeline rather than
globally.

### Four tiers

Declare a tier per pipeline and record it on every event.

| Tier | Guarantee | Typical cost |
| --- | --- | --- |
| **D0** Bit-exact | Identical input bytes produce byte-identical output, including all float fields | 40-70% throughput reduction |
| **D1** Decision-stable | Identical input produces identical alert or no-alert decisions and identical rule firings; scores may differ in low-order bits | 10-20% reduction |
| **D2** Lineage-stable | Identical input produces identical `event_uid`, `link_uid`, and `lineage_id` values and identical chain membership; scores and ordering may vary | Near zero |
| **D3** Explanation-stable | D1 plus identical top-k feature attribution ranking from the per-feature `z_loss` columns | 15-25% reduction |

**D1 plus D2 is the right default for enterprise detection.** D0 is worth paying for only on the specific
pipelines whose output may become evidence. D3 matters when analysts act on the attribution, which in
practice they do, so it is worth enabling for the layer 5 and layer 7 pipelines specifically.

### Control 1: Pin the model

Never resolve a model by "latest." The upstream `DFPInferenceStage`, which this fork no longer ships, calls
`ModelManager.load_user_model(client, user_id, fallback_user_ids)`, which resolves whatever version is
current and caches it for `self._cache_timeout_sec = 600` with `self._model_cache_size_max = 10`. Two
consequences: a retraining event mid-run changes scores, and a cache eviction can change them back.

Resolve models once at window start into an explicit `{entity: "name:version"}` manifest, and hold that
manifest for the whole window. Emit `model_version`, which `DFPInferenceStage` already writes as
`f"{model_cache.reg_model_name}:{model_cache.reg_model_version}"`, on every scored event. Here `TC5ScoreStage` and {py:mod}`~morpheus.utils.model_manifest` do this.

Also emit `model_fallback_used` as a boolean. When a per-entity model does not exist, the upstream pipeline
silently substitutes `generic_user`. An event scored against the generic model is a different kind of
claim than one scored against the entity's own model, and the difference must be visible in the SIEM.

### Control 2: Freeze and hash the configuration

`Config.freeze()` already makes the object immutable at build time, and `Config.save()` serializes it to
JSON with `sort_keys=True`. Hash that serialization and emit it as `config_hash`:

```python
config_hash = hashlib.sha256(config.to_string().encode()).hexdigest()[:16]
```

Extend the hash to cover what `Config` does not: the `DataFrameInputSchema` definitions, the threshold
values, the code commit, and the container image digest. Emit the combination as `pipeline_fingerprint`.
Two events with the same `pipeline_fingerprint` were produced by the same system; two events with
different values are not directly comparable, and any drift analysis that ignores this will attribute a
configuration change to a behavioral change.

### Control 3: Seed everything, and go further than `manual_seed`

`python/morpheus/morpheus/utils/seed.py` covers `random`, NumPy, Torch, CuPy, all CUDA devices, and sets
`torch.backends.cudnn.deterministic = True` with `benchmark = False`. That is a good start and not
sufficient for D0. Add:

```python
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # must be set before CUDA init
import torch
torch.use_deterministic_algorithms(True, warn_only=False)
```

`CUBLAS_WORKSPACE_CONFIG` must be set before the CUDA context is created, which means before any Torch
or CuPy import. Set it in the container entrypoint, not in Python. `use_deterministic_algorithms` will
raise on operations with no deterministic implementation, which is the desired behavior: it converts a
silent reproducibility hole into a startup failure.

`examples/layer5_model/run_model.py` does this one step further than a container entrypoint can: it sets
the variable before Torch is imported and **refuses to continue if Torch is already in `sys.modules`**,
because setting it late has no effect and looks exactly like setting it correctly. That is the failure
mode worth designing against here -- not the operation that raises, which announces itself, but the
environment variable that silently does nothing.

Emit the seed as `rng_seed` on every event.

### Control 4: Shard instead of thread

This is the most important control and the one with the best cost-to-benefit ratio.

Any node with `pe_count > 1` emits in completion order. But parallelism does not require intra-stage
threading. Use `RouterStage` to shard messages by a stable hash of the entity key:

```python
pipeline.add_stage(RouterStage(config,
                               keys=[f"shard_{i}" for i in range(N)],
                               key_fn=lambda msg: f"shard_{stable_hash(msg.get_metadata('entity_key')) % N}"))
```

Then run one single-engine scoring branch per shard. Each entity deterministically lands on the same
shard on every run, so per-entity ordering is total and stable, while N-way parallelism is preserved.
This recovers most of the throughput lost to serialization.

The sketch leaves two things implicit that a composition has to supply. `RouterStage` routes whole
messages, and a source hands over frames holding many entities, so a stage ahead of the router has to cut
each frame into one message per shard; and the key function has to read a message's shard off it.
`morpheus.stages.lineage.shard_split_stage` is both -- `ShardSplitStage` and `shard_key_fn`, deciding with
`stable_shard` -- and `session_pipeline.run_pipeline(shards=N)` is the layer 5 composition built that way:
the lineage stamp, total order and collector sequence once, then the router, then one branch per shard
holding its own instances of every stateful stage through both seals, and one sink each.
`test_session_harness.py` holds it to the unsharded golden on every column about an entity, for one shard
and for three, and shows the check has teeth by sharding on a column that splits a principal, which
changes fifty-odd feature columns. Three columns are not about an entity and do differ, by construction:
`sealed_by` and `day_sealed_by` say whether a window closed on the watermark or on the end of the stream,
and the last window a shard holds is flushed where the whole stream's next row would have sealed it; and
`session_abandoned` is carried by the record whose arrival ran a silent session past its timeout, which on
a branch is the next record on that shard. The same sessions are abandoned -- the totals agree -- on a
different row. A consumer reading those three columns is reading about the branch, and a deployment that shards should know that.

Use `stable_hash` from `hashlib`, not Python's built-in `hash`, which is randomized per process by
`PYTHONHASHSEED` and will silently produce a different sharding on every restart.

Set `pe_count = 1` explicitly on every stage in the scoring path. The upstream DFP inference and preprocessing
stages have their `pe_count` assignments commented out; make that an explicit `= 1` with a
comment explaining why, so a future performance optimization does not silently re-enable it.

### Control 5: Make batching irrelevant

Batch composition varies with upstream timing. Three mitigations, in order of preference:

1. **Verify batch invariance.** Score a fixed corpus at `model_max_batch_size` of 1, 8, and 64 and assert
   the outputs match within tolerance. If they do not, the model has a batch-dependent operation, most
   commonly batch normalization in training mode. Fix the model.
2. **Disable dynamic batching** where a model server scores. In Triton, set `max_queue_delay_microseconds` to
   0 or remove the `dynamic_batching` block from the model configuration entirely. The fork's two shipped
   models score inside the pipeline instead, on one thread.
3. **Fix the batch boundary deterministically.** Batch by window and entity rather than by arrival, so
   batch membership is a function of the data rather than of timing.

Note that `pipeline_batch_size` and `model_max_batch_size` both appear in `config_hash`, so a change to
either is at least visible even before it is eliminated.

### Control 6: Event time only

The wall-clock read to avoid is the one in the upstream `DFPPostprocessingStage`, which this fork no longer ships:

```python
df['event_time'] = datetime.now().strftime('%Y-%m-%dT%H:%M:%SZ')   # nondeterministic
```

with a value derived from the data, typically the window's closing boundary. Keep the wall-clock value,
but under a distinct name (`processing_time`) that is excluded from every hash, every feature, and every
rule. A field named `event_time` that actually holds a processing timestamp is worse than no field at
all, because downstream consumers will trust it.

Audit for the same pattern anywhere else in a custom pipeline. `datetime.now()`, `time.time()`, and
`uuid4()` in a scoring path are all determinism defects.

### Control 7: Deterministic windows

Define windows as half-open intervals `[t0 + k*P, t0 + (k+1)*P)` anchored to a fixed absolute epoch, not
to the first observed event. `calc_bin` in `timeseries_stage.py` has this arithmetic, but `TimeSeriesStage` anchors it to
the first event's day, so copy the form and fix the epoch:

```python
window_id = (event_time_ns - EPOCH_NS) // period_ns
```

Then:

- A window is **sealed** at `window_end + lateness_horizon`, and only sealed windows are scored.
- Events arriving after the seal are written to a late-arrival stream. They never mutate a published
  window.
- Backfill is an explicit operation that produces a **new** result with an incremented `revision` field,
  never an in-place overwrite. The SIEM keeps both, and rules filter to the maximum revision per
  `window_id`.
- `window_id` is a component of `lineage_id`, so an event's chain membership is a function of its event
  time alone.

This control ships as {py:class}`~morpheus.stages.lineage.window_seal_stage.WindowSealStage`, backed by
{py:mod}`~morpheus.utils.window_seal`. The seal is driven by the event-time watermark rather than the
wall clock, which is the property that makes it replayable: the same rows in the same order seal the
same windows at the same points in the stream, however fast the replay runs. Window membership is a pure
function of each row's event time; only the on-time versus late split depends on stream order, and that
split is exactly what the late-arrival stream records:

```python
from morpheus.stages.lineage.window_seal_stage import WindowSealStage

pipe.add_stage(
    WindowSealStage(config,
                    period_seconds=300,
                    lateness_seconds=900,
                    order_columns=["event_time", "collector_id", "collector_seq"]))
```

`order_columns` applies control 8's stable total order to each emitted window, so cumulative features
computed downstream see rows in a reproducible order. The stage is stateful and runs single-engine;
for parallelism, shard by entity upstream (control 4) and give each shard its own instance.

### Control 8: A total order on rows

`IncrementColumn` and `DistinctIncrementColumn` are cumulative and therefore order-dependent. Two runs
that process the same rows in different orders produce different `logcount` and `locincrement` values,
which produce different features, which produce different scores. This is the most easily overlooked
determinism defect in the entire pipeline, because it produces plausible output.

Define and enforce a total order before any cumulative feature is computed:

```python
df = df.sort_values(["event_time", "collector_id", "collector_seq"], kind="mergesort")
```

`event_time` alone is insufficient because ties are common at second or millisecond resolution.
`collector_id` plus `collector_seq` breaks every tie deterministically, which is why Part 2 requires
`collector_seq` to be strictly monotonic per collector. `kind="mergesort"` selects a stable sort, so rows
that compare equal retain their relative order rather than being permuted arbitrarily.

`morpheus.utils.determinism.sort_for_cumulative_features` is that sort, with one addition: it rejects
ties by default rather than falling back on stability. A stable sort makes the output a function of the
input arrangement, which is the property determinism is supposed to remove, so leftover ties mean the
order columns do not identify a row and the caller is told rather than handed plausible output.

Apply the same discipline to the rolling window. The upstream `CachedUserWindow.append_dataframe` computes
`_row_hash` via `pd.util.hash_pandas_object` and uses it to find the boundary between seen and unseen
rows; combined with a `max_history` expressed as a duration rather than a row count, window membership
becomes a pure function of `(entity, window_id, lateness_horizon)`. A row-count `max_history` is
order-dependent and should not be used in a deterministic pipeline.

### Control 9: Quantize scores and use hysteresis

Float32 GPU reductions are not associative, so `mean_abs_z` can differ in the last bits between runs.
This is invisible until a score sits within a few ULPs of a threshold, at which point the decision flips
and D1 is violated even though D0 was nearly satisfied.

Two mitigations, and use both:

**Quantize before comparing.** Round the decision variable to a fixed number of decimal places, chosen so
that the quantum is larger than the observed float noise but far smaller than any meaningful difference:

```python
score_q = float(decimal.Decimal(score).quantize(decimal.Decimal("0.0001"),
                                                rounding=decimal.ROUND_HALF_EVEN))
```

`ROUND_HALF_EVEN` is specified explicitly because the default rounding mode differs between platforms
and libraries. Emit both `score` and `score_q`; rules compare `score_q`.

**Add hysteresis.** An entity enters the alerting state at `threshold` and leaves it only at
`threshold - delta`. This eliminates the flapping that occurs when an entity's score oscillates around
the boundary, which is a distinct problem from float noise and much more common in practice. Both
`threshold` and `hysteresis` appear in the rule metadata block in Part 3 and in `config_hash`.

**As built.** Suppression ships and hysteresis does not. Every detection in the Splunk app is a per-result alert
(`alert.digest_mode = 0`) suppressed on the deduplication key its stanza states, for the length of its own dispatch
window rounded up to the hour and never under one: a row two overlapping windows both return raises one notable.
`lookups/rule_metadata.csv` holds the key, the period, a `hysteresis` column that reads `none` for every rule and
the `thresholds_hash` each detection writes into its risk record, and tests hold the stanzas to it. Suppression throttles the notable, not the record: every run still collects
what it returned into `behavior_risk`, and the chain search counts each record once. Hysteresis waits for a
model that scores near a threshold, which the learned layer 5 scores, uncalibrated as they are, do not.

### Control 10: Keep LLM stages out of the decision path

This fork no longer ships `morpheus_llm`: the repository audit removed it (ruling D1), because nothing on the
detection path used it. The control stands for any language-model enrichment a deployment adds back. Such
enrichment is genuinely useful: summarizing an alert, retrieving related context from a vector database,
drafting an investigation note. It is not deterministic. Temperature 0 reduces
variance but does not eliminate it, provider-side model updates change behavior without notice, and
retrieval results shift as the vector store is updated.

The rule is simple: **no LLM output may be an input to a detection decision.** LLM stages consume the
decision and add narrative. When one runs, record `llm_model`, `llm_prompt_hash`, and
`llm_response_hash` so the narrative is at least auditable even though it is not reproducible, and mark
the enriched fields with a `nondeterministic: true` flag so no downstream rule accidentally keys on them.

The upstream `LLMEngineStage` set `pe_count = 1`, which helps with ordering but does nothing for output
stability.

### Control 11: Idempotent sinks

Retries and replays must not duplicate. Use `event_uid` as the primary key at every sink:

- Elasticsearch: set `_id = event_uid` so a retry overwrites rather than appends.
  `ElasticsearchController.df_to_parallel_bulk_write` builds actions from the DataFrame; include `_id`
  in the action dict.
- Splunk: HEC has no native deduplication. Deduplicate at search time on `event_uid`, or run the
  Kafka connector with exactly-once semantics enabled.
- Kafka: enable the idempotent producer and set a message key of `event_uid` so compaction and retry
  behave correctly.

`ElasticsearchController.parallel_bulk_write` uses `elasticsearch.helpers.parallel_bulk`, which does not
preserve order. That is acceptable precisely because `event_uid` makes writes idempotent and order-
independent; without it, the parallel bulk write would be a determinism defect.

### Control 12: The determinism envelope

Every emitted event carries a fixed block of fields that make it reproducible. This is what turns
determinism from a claim into a verifiable property:

```json
{
  "determinism": {
    "tier": "D1",
    "pipeline_fingerprint": "a3f9c2e1b8d47506",
    "config_hash": "7d2e4a1f9c3b5e80",
    "code_commit": "c6a3b56",
    "image_digest": "sha256:1f0c...",
    "model_version": "dfp-jdoe:14",
    "model_fallback_used": false,
    "feature_schema_version": "TC-5/2.1.0",
    "rng_seed": 42,
    "window_id": 484512,
    "window_start": "2025-07-29T14:00:00Z",
    "window_end": "2025-07-29T15:00:00Z",
    "revision": 1,
    "lateness_horizon_s": 900,
    "batch_policy": "entity_window",
    "score_quantum": "0.0001"
  }
}
```

Sixteen fields of overhead per event is not free at billions of events per day. Two mitigations: put the
block on the scored and alerted events only, not on raw telemetry, and intern the static portion into a
`pipeline_fingerprint` lookup so only the fingerprint and the varying fields travel with each event.

A model is not the only file outside the configuration that decides what a feature means. The Public Suffix
List decides which part of a query name is the registered domain, and so what R-B-L7-001 counts and measures;
it is revised every few days upstream, and the same events split by a newer copy can cross the rule's
threshold with nothing in the configuration changed. The fork therefore adds a field, `reference_data`,
naming each reference dataset with the digest of the copy the process parsed
(`public_suffix_list:3d1e812e00ca5c14`), and folds the same digests into `pipeline_fingerprint`. The digest is
taken from the bytes the stage read, in the same read (`morpheus.utils.reference_data`), so a list replaced on
disk under a running process changes neither its features nor its envelope until it restarts. The time zone
database would be the second such dataset, and is not, because no stage resolves a named zone: TC-5's cadence
features take a fixed offset so that a `tzdata` update cannot move them.

### Control 13: Prove it in CI

Determinism claims decay silently. Enforce them:

1. **Golden corpus.** A fixed input set per layer, checked into the repository or an artifact store,
   covering normal traffic, each rule's positive case, and the edge cases (empty windows, single-row
   entities, clock-skewed records, late arrivals).
2. **Double-run diff.** Run the pipeline twice over the corpus in the same container and diff the
   outputs. Any difference at the declared tier fails the build. This catches the majority of defects,
   including every wall-clock read and every unseeded RNG.
3. **Cross-restart diff.** Run twice in separate container instances. Catches `PYTHONHASHSEED`
   dependence and anything captured from the environment.
4. **Assertion via existing stages.** `CompareDataFrameStage` and `ValidationStage` exist for exactly
   this and need no new code:

   ```python
   pipeline.add_stage(CompareDataFrameStage(config, compare_df="golden/l5_expected.csv"))
   ```

5. **Batch-size sweep.** Score the corpus at three `model_max_batch_size` values and assert equality.
   This is control 5's verification step, automated.
6. **Permutation test.** Shuffle the input order within a window and assert identical output. This is
   the direct test for control 8, and it is the one that catches an accidentally-removed sort long after
   the fact.
7. **Stop and resume.** Stop the pipeline halfway through the corpus, keep every stage's state as a snapshot,
   start fresh stages from the snapshot alone, finish, and assert the uninterrupted golden. The cross-restart
   diff is a statement about replay; a deployment does not replay, it stops and carries on, and every
   per-entity baseline it has built lives in the stages.

CI runs all seven on every pull request, the batch-size sweep with fewer batches, and all seven in full on every push
to `main`. They are implemented against the thirteen composed pipelines in
`tests/morpheus/determinism/`, with the comparison half factored into
{py:mod}`~morpheus.utils.determinism` for reuse against any pipeline: `canonicalize` reduces output to
a normal form in which two deterministic runs compare equal, `diff_frames` explains the first
disagreement in build-log terms, `frame_digest` gives a one-line verdict over that normal form -- which is a
D1 statement rather than a D0 one, because `canonicalize` quantizes floats first, so two runs differing in the
fifth decimal digest identically; a genuine D0 comparison has to be made on unquantized output -- and
`permute_within_contiguous_groups` produces the legal input shuffles for check 6. The corpus is seeded
code rather than checked-in data, which keeps it out of LFS while remaining exactly as fixed, and the
golden output is a checked-in CSV regenerated deliberately, never silently, via
`tests/morpheus/determinism/run_golden.py lineage`. The cross-restart check runs that same driver in
fresh interpreters with two different `PYTHONHASHSEED` values, which is the variation an in-process
double run cannot see.

Check 7 is `tests/morpheus/determinism/test_stop_and_resume.py`. Every tracker under `morpheus.utils` carries
`to_state` and `from_state` from {py:mod}`~morpheus.utils.tracker_state`, which encodes what the tracker holds as
plain JSON types with its entity order kept, so two snapshots of the same history are byte-identical whatever the
hash seed; every stage that remembers lists the attributes that are its memory and gains `checkpoint_state` and
`restore_state` from {py:class}`~morpheus.pipeline.checkpoint_mixin.CheckpointMixin`; and
{py:mod}`~morpheus.utils.stage_checkpoint` snapshots and restores a whole composition and keeps the snapshots in a
directory a runner restores from on start. A snapshot can name only the classes and functions that the modules of the
trackers define, so a changed one cannot name a program to start. Everything else it says is believed, so only what
runs the pipeline should be able to write to that directory. Every linear segment of every composed pipeline is cut at its halfway
row, and only the snapshot's bytes cross the cut. Of the twelve composed then, ten passed on the first run; the eleventh was a
binding closer that compared a NaN attribute equal to itself only while both sides held the same NaN object,
which closed every resumed lease as displaced by its own address and is fixed in the closer; the twelfth, the
context pipeline, has no stage that remembers and is recorded as such. The host segment, the thirteenth, passed on its first run. A stop for a checkpoint keeps open windows
and bindings rather than flushing them, and a scored row names the snapshot its process resumed from as
`resumed_from_state`, `cold-start` when there was none. The snapshot is taken when the pipeline has stopped rather
than at the moment a window seals, because inside a running segment the stages upstream of the seal may already
hold the next batch.

##### Two checks the seven do not make

The seven checks compare a pipeline against itself and against a golden. Both answer the question "did this change,"
and both are silent about a question that turned out to matter more: is this parameter connected to anything at
all? Four defects found by audit in this fork were that shape -- two expiry timeouts stored and never read, an
exchange key that ignored the supplicant handed to it, and a key rendering that followed the column's dtype
rather than the value. Each had a docstring, a constructor check, and a test asserting the constructor check.
None of them did anything, and 831 green tests said nothing about it, because a parameter nothing consults
produces exactly the output of one that works.

`tests/morpheus/determinism/test_stage_parameter_liveness.py` closes that. It carries a registry of every
tunable parameter of every stage in the fork, and for each one the evidence that the stage reads it: two values
over a corpus built to make the parameter bite, whose outcomes must differ; or a renamed input column the stage
must follow; or a refusal the parameter must cause. A parameter that can be none of those is declared inert in
writing, with a reason, which is deliberately more effort than making it work. The registry is checked against
each constructor's signature, so a parameter added later cannot ship without an entry.

The instrument was calibrated against defects whose answer was already known: run it against the audit's own
baseline commit and `TC2AuthStage.timeout_seconds` and `TC2BindingStage.idle_timeout_seconds` both fail, which
is what they should have done at the time. It also found one thing on its first pass. `TC1FlapStage`'s
`last_change_unit` is read, and provably cannot change any output: every branch of the flap counter compares
this sample's last-change against the previous sample's and never against the event time, and a positive rescale
preserves all three comparisons. That is not a bug today. It becomes one the moment anything compares the
converted value against an absolute time, and it is now written down where that change would be made.

`tests/morpheus/utils/test_splunk_field_contracts.py` asks the same question of the other artifact. A search
naming a field nothing emits does not fail: it returns no rows, or a blank column, and a detection that fires on
nothing is indistinguishable from one with nothing to find. Three defects in the shipped app were that shape. The
linter parses every search, resolves each field it reads against what the stages declare, what the golden files record
the pipelines actually emitting, what the lookups define, and what the search itself creates, and requires
anything left over to be registered as a known gap, with a reason. There is no search head in this
repository and there will not be one in CI, so this is the largest share of search-head risk the repo can carry
by itself.

It found the gap it was written for and two more. `lineage_id` appeared in all four detections' `| table` clauses
while {py:func}`~morpheus.utils.lineage.lineage_id` had no caller anywhere in the tree, so the column was always
blank -- the lineage substrate was load-bearing for nothing. It is now computed by
{py:class}`~morpheus.stages.lineage.window_seal_stage.WindowSealStage` as each window seals: a chain is one
entity's events inside one window, identified by the entity, the window, and the Merkle root over the members.
The root deduplicates and sorts, so it depends on membership rather than arrival order, which is what makes the
identifier survive a replay that delivered the same events differently. What a chain is anchored on is a
parameter, because it is a per-class fact: a layer 1 sample is about its port, an ARP observation about the
address being claimed, an 802.1X exchange about the port it authorized. The binding class is not sealed into
windows at all and carries no chain, which is the honest answer rather than a fabricated one.

The other two were smaller and the same shape. `binding_table` is what the lookup refresh search selects its
source with, and `to_bucketed_records` emitted it only when a caller passed `table_name`; nothing did, so the
refresh matched no rows. It now defaults to the table's own name, which the table has been required to have since
an earlier fix. And `dot1x_identity` is on R-D-L2-005's alert so an analyst can tell which device authorized, and
the corpus sent none, so the composed pipeline never covered the identity path the stage prefers over the MAC.

The linter had three blind spots of its own, now closed. It read `field=value` but not a threshold, so
`ja4_client_observations>=20` went unchecked; it skipped the argument of an aggregate, so `max(flow_data_len)`
could name anything; and it treated a search as one bag of fields, when `stats` replaces the rows with its own
output and a field it neither aggregates nor groups by is null for the rest of the pipeline. A walk of each
pipeline now tracks which fields survive every command, subsearches included, and flags a read of one a `stats`
dropped. None of the searches does that. The aggregate check found one real gap: Chain assembly collects
`values(join_method) AS methods`, the name
{py:class}`~morpheus.stages.lineage.lineage_stamp_stage.LineageStampStage` gives a parent-child edge's method, and
no reference pipeline stamps parent-child edges, so the column was always empty. The method every scored event does
carry is the one {py:class}`~morpheus.stages.lineage.binding_resolver_stage.BindingResolverStage` records as
`resolution_method` -- `soft:mac_table`, `soft:dhcp_lease` or `unresolved`, the same vocabulary. The search
was changed to collect that, and now reads the list every resolver appends to, `resolution_methods`: the 15 three-layer
chains of the validation package name `soft:directory`, `soft:dot1x` and `soft:mac_table` between them.

`tests/morpheus/determinism/test_representation_invariance.py` is check 6 one level down. Row order must not
decide the output; neither must the type the values arrived in. Each key-bearing column is presented as an
integer, a float and a string, along with the shape the defect actually takes -- a column widened to float
because one row in the batch had nothing in it -- and the answer must be the same each time, including when the
representation changes at a batch boundary.

The claim is about derived values, not echoed ones. A stage passes its input columns through, so a collector that
sends a float gets a float back and that is not a defect; what may not vary is anything computed from the value.
Drawing that line is what made the check say something, because it found two places where a derived value did
vary, both on its first run.

The first was in `event_uid` itself, which promises in its own docstring that "the same record produces the same
identifier no matter how it arrives" and did not keep it: the digest joined its fields with `str`, so a collector
sequence of `3` hashed differently from one of `3.0`, and which of those a row carried was decided by whether
some *other* row in the batch was missing the field. One null renamed every record in the batch. The same
rendering reached binding identifiers, which is worse, because a binding's identifier is what lets a resolution be
traced back to the record that produced it. The second was `BindingResolverStage` writing a resolved attribute
onto the row with `str`, so a VLAN resolved out of a widened binding arrived as `10.0` where the same VLAN
resolved as `10` from a batch with no gaps.

Both now render through the shared rule, and the fix is narrow enough to prove: only whole numbers carried in a
float change, so every identifier computed before it is unchanged unless it was computed over a widened column,
which is the defect. The golden did not move, because the corpus sends integers.

One trap in check 6 deserves calling out, because the shipped harness initially fell into it.
Canonicalization sorts output rows before comparing, so a permutation of the input can only be detected
through a *value* that depends on row order. A pipeline with no cumulative features passes the
permutation check unconditionally, sort or no sort, and the check proves nothing. The reference
pipeline therefore derives an `IncrementColumn`-style ordinal (`window_seq`) inside each sealed
window, and the harness carries a negative control that reintroduces the removed-sort defect and
asserts the check catches it. Apply the same discipline to any pipeline this harness is pointed at: if
none of the compared columns is order-derived, check 6 is decoration, and a negative control is the
only way to know.

### What cannot be made deterministic

Being straightforward about the boundaries is part of the design:

- **Wall-clock latency and throughput.** Inherently variable. Never build a rule on them.
- **External enrichment.** Threat intelligence lookups, DNS resolution, and geolocation return
  different answers over time. Snapshot the enrichment source, version it, and record the version, so the
  result is reproducible against a stated snapshot even though it is not reproducible against the live
  service.
- **LLM output.** Covered in control 10.
- **Anything derived from `ingest_time`.** By construction.
- **Cross-version model comparison.** Two model versions produce different scores. That is correct
  behavior, not a defect, but it means score trends must be segmented by `model_version` or the
  retraining event will appear as a behavioral shift across the entire population simultaneously. This is
  a common and embarrassing failure mode, and the fix is to emit `model_version` and require every trend
  visualization to break out by it.

---

## Part 6: Gaps and Build List

What Morpheus provides versus what has to be built, stated plainly.

### Provided

- Streaming pipeline runtime with GPU acceleration and segment-level distribution.
- Declarative feature engineering DSL with behavioral novelty primitives (`column_info.py`).
- Per-entity model training, registry integration, caching, and inference (the upstream `morpheus_dfp`, which Pass 4
  measured and ruling D4 then removed from the fork).
- Tabular autoencoder with per-feature attribution output (`dfencoder`).
- Periodicity-based anomaly detection (`TimeSeriesStage`).

Pass 4 measures each of these and records which the fork reuses.
- Line-rate packet capture into GPU memory (DOCA; removed by the audit's ruling D1).
- Protocol and log parsers for IP and Zeek (those for Windows events, URLs and Splunk notables removed by the audit).
- Kafka, Elasticsearch, HTTP and file sinks (the Delta Lake sink removed by the audit).
- Pretrained models for sensitive information detection and anomalous behavior profiling (phishing, log parsing,
  ransomware and fraud removed by the audit).
- Seeding utility and golden-file comparison stages.
- Deterministic lineage identifiers ({py:mod}`~morpheus.utils.lineage` and
  {py:class}`~morpheus.stages.lineage.lineage_stamp_stage.LineageStampStage`) and the Community ID flow
  hash ({py:mod}`~morpheus.utils.community_id` and
  {py:class}`~morpheus.stages.lineage.community_id_stage.CommunityIdStage`).
- Time-bounded soft joins with a fixed tie-break, in-pipeline resolution, and bucketed lookup generation
  ({py:mod}`~morpheus.utils.binding_table` and
  {py:class}`~morpheus.stages.lineage.binding_resolver_stage.BindingResolverStage`).
- The Splunk side of Part 4 as an installable app: indexes, sourcetypes, KV Store binding lookups,
  and the scheduled searches ([`examples/splunk_lineage_app`](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/README.md)).
- Deterministic window sealing with a lateness horizon, revision numbering, and late-arrival flags on the
  same stream
  ({py:mod}`~morpheus.utils.window_seal` and
  {py:class}`~morpheus.stages.lineage.window_seal_stage.WindowSealStage`).
- The determinism harness: control 13's seven checks running against the thirteen composed pipelines over
  seeded golden corpora, in CPU mode in the fork's CI (`.github/workflows/fork-cpu.yaml`) and in GPU mode on
  one card ({py:mod}`~morpheus.utils.determinism` and
  `tests/morpheus/determinism/`).
- The SIEM wire format, rendered by the stanza the SIEM will parse it with
  ({py:class}`~morpheus.stages.output.siem_wire_stage.SiemWireStage` and
  {py:mod}`~morpheus.utils.siem_sourcetypes`), with every one of the app's twenty stanzas either
  mapped to a producer or recorded as having none, with what is missing.
- TC-1 counter normalization: monotonic interface counters turned into per-interval deltas, with a
  counter wrap distinguished from a device reboot, and the `site_id:device_id:port_id` entity key
  ({py:mod}`~morpheus.utils.counter_delta` and
  {py:class}`~morpheus.stages.telemetry.tc1_normalize_stage.TC1NormalizeStage`).
- The TC-1 novelty features, transceiver substitution and neighbor change, compared against each port's
  previous value rather than counted per period
  ({py:class}`~morpheus.stages.telemetry.tc1_change_stage.TC1ChangeStage`).
- TC-1 optical power deviation against a per-port rolling baseline
  ({py:mod}`~morpheus.utils.optical_baseline` and
  {py:class}`~morpheus.stages.telemetry.tc1_optical_stage.TC1OpticalStage`).
- TC-1 optical degradation forecast, a line fitted through each port's receive level and projected to the
  floor its optic's data sheet gives ({py:mod}`~morpheus.utils.optical_forecast` and
  {py:class}`~morpheus.stages.telemetry.tc1_forecast_stage.TC1ForecastStage`), which R-P-L1-004 reads.
- TC-1 link flap counting, including the flaps that begin and end between two polls
  ({py:mod}`~morpheus.utils.link_flap` and
  {py:class}`~morpheus.stages.telemetry.tc1_flap_stage.TC1FlapStage`). This completes the four
  behavioral features the TC-1 section names.
- TC-1 rates: error, discard and traffic rates over the interval each delta covers, `utilization` against the
  link's speed from the 64-bit octet counters, and each port's error rate and traffic measured against its own
  peak and trough, traffic per UTC hour ({py:class}`~morpheus.stages.telemetry.tc1_rate_stage.TC1RateStage`,
  over {py:mod}`~morpheus.utils.bucket_peak`), which R-B-L1-005 and R-B-L1-007 read; and `link_key`, a link
  named by its two ends ({py:mod}`~morpheus.utils.entity_key`).
- TC-1 devices: a switch or router keyed on itself, its restarts read from `sysUpTime` and measured per period
  against its own history, the periods running that each held more, its configuration changes placed against the
  estate's change window, and its routing table's churn
  ({py:class}`~morpheus.stages.telemetry.tc1_device_stage.TC1DeviceStage`), which R-D-L1-008 and R-P-L1-009 read.
- Identifier change detection with no period boundary ({py:mod}`~morpheus.utils.value_novelty` and
  {py:class}`~morpheus.stages.telemetry.tc1_change_stage.TC1ChangeStage`), which closes the blind spot
  a period-bucketed distinct count can only narrow.
- TC-2 binding closure: layer 2 observations turned into the closed, half-open intervals
  `BindingTable` resolves against, with the reason for every inferred end recorded
  ({py:mod}`~morpheus.utils.binding_closer` and
  {py:class}`~morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage`), and the two ends a source can
  report rather than leave to inference: an explicit stop from an action column, and a snapshot absence from
  reconciling one full-table snapshot against the next.
- The three TC-2 cardinality features, distinct MACs per port, ports per MAC, and OUIs per VLAN, over a
  trailing window with saturation reported rather than hidden
  ({py:mod}`~morpheus.utils.distinct_window` and
  {py:class}`~morpheus.stages.telemetry.tc2_cardinality_stage.TC2CardinalityStage`).
- The baseline the first of those is measured against: the peak each port's hourly count reached in every
  hour of the last thirty days, and the current count's step above the highest of them, which is what
  R-B-L2-002 reads ({py:mod}`~morpheus.utils.bucket_peak` and
  {py:class}`~morpheus.stages.telemetry.tc2_baseline_stage.TC2BaselineStage`); and the same stage asked
  again for the third, the vendors each VLAN has carried, keyed `site_id:vlan_id`, which R-B-L2-006 reads.
- The remaining two TC-2 behavioral features: the gratuitous ARP proportion with the multi-claimant
  count R-D-L2-003 needs ({py:mod}`~morpheus.utils.ratio_window` and
  {py:class}`~morpheus.stages.telemetry.tc2_arp_stage.TC2ArpStage`), and 802.1X authorization timing
  with unpaired authorization flagged and each exchange measured against its port's 99th percentile
  ({py:mod}`~morpheus.utils.session_timer`, {py:mod}`~morpheus.utils.transfer_envelope` and
  {py:class}`~morpheus.stages.telemetry.tc2_auth_stage.TC2AuthStage`). This completes the five
  behavioral features the TC-2 section names.
- The deterministic half of the TC-5 telemetry class: session assembly from separate start and stop
  records ({py:class}`~morpheus.stages.telemetry.tc5_session_stage.TC5SessionStage`), the digital
  fingerprinting volume and novelty features the guide names as this layer's proven set
  ({py:class}`~morpheus.stages.telemetry.tc5_novelty_stage.TC5NoveltyStage`), and hour-of-day and
  day-of-week deviation against each principal's own histogram
  ({py:mod}`~morpheus.utils.cyclic_histogram` and
  {py:class}`~morpheus.stages.telemetry.tc5_cadence_stage.TC5CadenceStage`). Everything here is
  computable without a model, which is why it comes first: the autoencoder half has to be pinned,
  seeded and frozen under controls 1 through 4 before its output can be trusted to be reproducible, and
  these features are what it consumes.
- The scoring path's determinism substrate: controls 1, 2, 4 and 12 as code, written ahead of the model that now
  consumes them. The envelope every scored event carries and the two hashes inside it
  ({py:mod}`~morpheus.utils.determinism_envelope`), the model manifest that is resolved once per window and
  refuses to answer for any other ({py:mod}`~morpheus.utils.model_manifest`), the stable hash that decides an
  entity's shard without depending on `PYTHONHASHSEED` ({py:mod}`~morpheus.utils.sharding`), and the stage that
  stamps all of it ({py:class}`~morpheus.stages.lineage.determinism_stamp_stage.DeterminismStampStage`), placed
  behind the feature stages of all thirteen composed pipelines, so every golden row but the quarantined records carries the envelope and
  every scored layer 5 row and host row its `model_version` and `model_fallback_used`. These
  came before the autoencoder rather than after it because this document says they must: retrofitting
  determinism onto a running detection pipeline means re-tuning every threshold, since the scores will move.
- The autoencoder behind the `Scorer` protocol ({py:mod}`~morpheus.utils.dfencoder_scorer`): inference only,
  fitted models keyed by a pinned version that is a digest of their weights, a manifest builder that declares
  no fallback, and a training helper that refuses in plain words without Torch. `run_model.py` uses it to run
  the composed pipeline with the model the guide names, as its fourth check; the composed pipeline's own
  `run_pipeline` takes a `scorer` and `manifest` so the reference arithmetic and the model occupy the same slot.
  The adapter asks the model for one row at a time. {py:class}`~morpheus.stages.telemetry.tc5_score_stage.TC5ScoreStage`
  hands over the rows an entity has in the message it is holding, so that group's size is a fact about the
  batching; a network is not shape-invariant to the last decimal, and letting the size through makes a score
  depend on how the stream arrived. The first run of the wired check on a card failed on exactly that, and the
  difference was not small: `drift_rise_sigmas` divides a rise by the spread of a few nearly equal scores, so a
  seventh-place wobble in a loss arrived as tenths in the column a rule reads. With the shape fixed the check
  passes on the card, and the two artifacts read together say what the repair did and did not touch: the five
  weight digests and `pipeline_mean_abs_z_max` are identical across the failing run and the passing one, so
  the same weights produced the same scores, and what changed was only whether they held still under
  re-batching.
- The composed layer 5 pipeline under control 13's seven checks
  (`tests/morpheus/determinism/session_pipeline.py`): a week-long corpus of one estate's authentications,
  with an impossible journey, a legitimate eight-hour flight, a token refresh issued from the origin
  between the two, a VPN user whose apparent country changes twice a day, a multi-factor fatigue burst, a
  fumbled password, an off-hours authentication and a service account for which the same hour is
  unremarkable, and the three ways a session record goes wrong. Each planted case is asserted as the
  column a rule would read, and each has beside it the case that must stay quiet.
- The estate pipeline under the same seven checks (`tests/morpheus/determinism/estate_pipeline.py`): layers 1, 2
  and 5 over one hour of one estate, with a supplied directory and a derived supplicant table carrying each
  principal down to the port they sat at. Fifteen chains span three layers. The remote worker the directory does
  not name reaches no port, and neither does a sign-in made after the hour's last 802.1X exchange, because a
  binding is an interval. This is also what the Splunk package's layer 1, 2 and 5 events are now rendered from,
  since a chain is decided by which classes were sealed together.
- The clock-skew experiment (`examples/clock_skew/run_experiment.py`): the collectors' clocks spread across a
  window of a given width, the composed pipelines re-run over the same corpora, and a report of which columns
  moved and at what width each shipped rule changed what it accuses. It runs anywhere without a card -- about fifteen
  minutes on four cores, as the open question below and its README say -- and answers the open
  question this document had left open since it was written.
- R-D-L5-003 and R-D-L5-004 as saved searches, two of the sixty-four detections that now ship. Their
  predicates are asserted in Python over the corpus and their row counts written into the validation
  package, so an expectation cannot go stale without a test failing. Both fire on the planted cases and
  neither fires on the negative controls beside them. R-D-L5-003 ships with an empty egress exclusion
  list for the same reason R-D-L2-003 does, and until an estate supplies its ranges it will alert on
  every VPN user.
- Every input the two deterministic layer 5 rules read. Implied travel speed between consecutive
  successful authentications ({py:mod}`~morpheus.utils.geo_velocity` and
  {py:class}`~morpheus.stages.telemetry.tc5_travel_stage.TC5TravelStage`), with token refreshes and VPN
  egress ranges excluded both from the measurement and from becoming the location the next one is
  measured against -- the second half being the one that matters, since a refresh carries the original
  location and one that updated the anchor would erase the journey. And failure and denial runs with
  the success that ends one ({py:mod}`~morpheus.utils.outcome_run` and
  {py:class}`~morpheus.stages.telemetry.tc5_risk_stage.TC5RiskStage`), which is the same primitive
  R-D-L5-004 and the plain failure-then-success feature both read, counted over different subsets of
  the stream.
- Searches over the per-principal baselines those stages compute: R-D-L5-007 reads the cadence histogram,
  R-D-L5-008 the cumulative location and device sets, and R-D-L5-009 the failure run, each with its planted
  case firing and its control quiet. R-B-L5-001 and R-B-L5-002 ship gated on `model_fallback_used=false`
  and read the committed per-principal models, with what each would return without the gate recorded beside
  it. R-P-L5-006 gained an acceleration ceiling, and it and R-P-L7-006 write the `principal_watchlist`
  KV Store lookup that R-B-L7-002 reads to report a watched principal's exports more loudly. Every column
  these searches read is in the scored `morpheus:score:l5` contract.
- Layer 5's identity context and session measurement. Sign-ins and sessions are enriched from the identity
  store as known at each event, so a leaver's last sign-ins before the directory heard carry `active` and the
  ones after carry `terminated`; the profile gained `account_type` and `privilege_level`.
  `TC5SessionStage` writes `session_lifecycle` as `start` or `end` whatever the collector called it, times a
  single-record session by subtraction and flags one that ends before it starts, and measures each session
  against the principal's own as `session_duration_ratio`. R-B-L5-005 reads that ratio, excludes service
  accounts and weights by privilege. R-C-004 reads the normalized lifecycle, and its one firing comes through a
  collector that says `logon` and `logoff`.
- The trajectory R-P-L5-006 reads, built against scores supplied directly and now wired into the composed
  layer 5 pipeline over daily windows sealed behind the hourly ones
  ({py:mod}`~morpheus.utils.drift_trajectory` and
  {py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage`, with `aggregate="mean"` reducing each
  complete day to one observation per principal). It reports the first and second
  differences, the length of the current strictly-increasing run, and the run's total rise in the
  principal's own standard deviations -- the quantity this document thresholds at 1.5. Three choices in it
  are decisions rather than details, and each is asserted: a gap in a principal's activity restarts the run
  rather than extending it, because someone who did not authenticate for two days has not been rising for
  four consecutive windows; the standard deviation is taken over prior windows only, so a rising sequence
  cannot inflate the denominator that is meant to detect it; and a principal whose score has never varied
  reports no rise in sigmas at all rather than an infinite one, since inventing a scale would make the
  flattest history the most alarming. The module is given a number per entity per window and knows nothing
  about what produced it, which is what lets the trajectory be tested without an autoencoder.
- The model half, as a runner and now as a result (`examples/layer5_model/run_model.py`, with its
  [README](https://github.com/kj299/Morpheus/blob/main/examples/layer5_model/README.md)). It trains a per-principal autoencoder on the
  corpus above and checks the double run and the batch sweep -- controls 3 and 5, on the machine that has
  a card, where both passed. It measures reproducibility of the scoring path and not detection quality,
  and says so in the artifact it writes rather than only in prose. On a machine without Torch or a device
  it exits non-zero and writes a failed verdict; both refusals are tested against a stubbed Torch, along
  with the property that every feature it trains on is one a TC-5 stage derived rather than a column a
  collector sent.
- The host half of the same path ({py:class}`~morpheus.stages.telemetry.entity_frame_stage.EntityFrameStage`,
  `tests/morpheus/determinism/host_score_pipeline.py`, `examples/layer5_model/models/host_models.json`). A host
  is described by three layers and was scored by none; the frame stage reduces each sealed hour of a machine's
  flows, TLS handshakes and process starts to one row on `host_key`, and `TC5ScoreStage` scores it against the
  autoencoder its peer group shares, with a population model as the declared fallback, under the same manifest,
  stamp and daily drift as the principals. The thirteenth composed corpus plants a host that drifts a little more
  each day and one that changes once; only the first meets R-P-L5-006's trajectory. The score reaches the app on
  `morpheus:score:host`, which `examples/behavioral_analytics/run_host_score.py` writes from the three classes'
  collector files, and R-P-L3-009 reads it.
- The identifier ladder's last rung ({py:class}`~morpheus.stages.telemetry.tc1_binding_stage.TC1BindingStage`).
  `binding_l1` takes a switch port to a site, a transceiver and an LLDP neighbor, and nothing produced those
  records, so a chain query stopped at a port name -- a label rather than a place. It runs in the composed
  telemetry pipeline now, `binding:l1` is a produced sourcetype, and the shipped L1 refresh search has rows to
  write for the first time. The key here is the port and
  the attributes are what is in it, which is the inverse of layer 2 where the key is the mobile thing; getting
  that backwards produces a table answering "where is this transceiver," which is not the question the ladder
  asks. Two decisions are asserted rather than described. A binding ends just after its last sighting rather than
  at the poll that noticed the change, so the silence in between resolves to nothing instead of to a claim nobody
  made. And the idle timeout is days rather than the thirty minutes layer 2 uses, because a quiet MAC has left
  while a quiet port has only stopped being asked -- a short horizon would close every binding in the estate
  during a collector outage. And the rung answers in two tenses rather than one
  ({py:meth}`~morpheus.utils.binding_table.BindingTable.superseded`, and `binding_l1_history` beside
  `binding_l1` in the app). The unbucketed lookup holds what is in a port now, which is the right answer for
  the overwhelming majority of ports and the wrong answer, silently, for every one whose optic has been
  replaced; the history holds the intervals that row overwrote, and nothing else, so it is empty in an estate
  where nobody has touched an optic and grows with the changes rather than with the port count.
- Layer 3, which was configuration without a producer until now
  ({py:class}`~morpheus.stages.telemetry.tc3_cardinality_stage.TC3CardinalityStage`,
  {py:class}`~morpheus.stages.telemetry.tc3_reach_stage.TC3ReachStage`,
  {py:class}`~morpheus.stages.telemetry.tc3_beacon_stage.TC3BeaconStage` and
  {py:class}`~morpheus.stages.telemetry.tc3_ttl_stage.TC3TtlStage`, composed in
  `tests/morpheus/determinism/network_pipeline.py`). `morpheus:score:l3` has a producer, which takes the
  unproduced stanza count from six to five. Two primitives underneath are new and each carries a decision worth
  reading: {py:mod}`~morpheus.utils.arrival_regularity` measures regularity as a coefficient of variation, which
  is scale-free, so one threshold covers a beacon every minute and one every hour -- and it refuses to report a
  coefficient where the mean interval is zero, because zero is the most beacon-like value it could return for
  the one case where the quantity is undefined. {py:mod}`~morpheus.utils.ttl_profile` takes the mode of a
  source's prior packets rather than the mean, since a source that is really two hosts behind one address is
  bimodal and a mean describes neither.
  **Two things the corpus caught that the prose had not.** R-B-L3-004 is written as a shift of "more than one
  hop-equivalent," and read strictly that excludes a shift of one -- which is exactly what a single interposed
  device produces, so the threshold is inclusive and a test asserts that raising it would miss the case the rule
  exists for. And the addresses the RFCs reserve for documentation are classified as private, so the first draft
  of the corpus reported a host browsing the public internet as one that never left the estate, which is the
  condition R-B-L3-001 distinguishes a scan by.
- Layer 4, which was configuration without a producer until now
  ({py:class}`~morpheus.stages.telemetry.tc4_flow_stage.TC4FlowStage` and
  {py:class}`~morpheus.stages.telemetry.tc4_envelope_stage.TC4EnvelopeStage`, composed in
  `tests/morpheus/determinism/transport_pipeline.py`). `morpheus:score:l4` has a producer, which takes the
  unproduced stanza count from five to four. This is the first layer whose features were fixed by a model
  somebody else trained, so the thirteen in [`abp_pcap_preprocessing.py`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection/abp_pcap_preprocessing.py) are adopted unchanged and
  `MODEL_FEATURES` maps each to the column carrying it. Three things about how the reference computes them are
  changed, and each is a correctness point rather than a preference: the rollup is a running total rather than
  a group within whatever message the stream was chunked into, the bin is floored and half-open like every
  other window here rather than labelled by its end, and a search divides the counts' maxima rather than
  aggregating a ratio that does not rise monotonically. Underneath,
  {py:mod}`~morpheus.utils.transfer_envelope` keeps a per-triple quantile and publishes it only where a
  hundred prior transfers support one, because a 99th percentile by nearest rank over fewer samples is simply
  the maximum, and a rule that says "three times the 99th percentile" while computing three times the largest
  transfer ever seen is a rule nobody can reason about.
  **What the corpus caught that the prose had not.** R-D-L4-003 is written at an `rst/all` above 0.8, and a
  connection refused with RST+ACK puts two flags on the flow carrying the refusal. The ratio is therefore 0.5,
  and the rule as written could never fire on either of the two conditions it names. It also depends on the
  answers travelling the way a capture records them: a refusal arrives with the server as its source, so the
  flags land on the reverse flow, and putting them on the forward one inverts the fan-out direction the rule
  distinguishes a sweep from an outage by.
- Layer 6, which was configuration without a producer until now
  ({py:class}`~morpheus.stages.telemetry.tc6_fingerprint_stage.TC6FingerprintStage`,
  {py:class}`~morpheus.stages.telemetry.tc6_certificate_stage.TC6CertificateStage`,
  {py:class}`~morpheus.stages.telemetry.tc6_cipher_stage.TC6CipherStage` and
  {py:class}`~morpheus.stages.telemetry.tc6_content_stage.TC6ContentStage`, composed in
  `tests/morpheus/determinism/presentation_pipeline.py`). `morpheus:score:l6` has a producer, which takes the
  unproduced stanza count from four to three and leaves layer 7 as the only score sourcetype without one. Three
  primitives underneath are new. {py:mod}`~morpheus.utils.established_value` keeps a per-entity reference over a
  trailing window and takes either the mode or the minimum of it, which is the one parameter separating the
  issuer rule from the downgrade rule. {py:mod}`~morpheus.utils.cipher_strength` and
  {py:mod}`~morpheus.utils.media_type` are the two judgement tables described above.
  **Two things the corpus caught that the prose had not.** R-B-L6-001 as written flags a host the estate has
  just started seeing exactly as loudly as a host whose stack changed, because every fingerprint is new to a
  host with no history, which is why the stage carries the prior-handshake count and the rule requires a
  settled one.
  And R-C-002, the chained rule this layer finally gives a second half, grouped `by src_ip dest_ip` while every
  detection in this fork emits `dst_ip`: not a rule that returns nothing, which is visible, but one that
  collapses every notable in the window into a single null group and correlates the wrong pairs. It had passed
  the field-contract linter throughout, because `dest_ip` *is* produced -- by the lineage pipeline, which is
  not the pipeline whose notables the rule reads. "Something, somewhere, writes this" is the wrong question for
  a chained rule, and the linter now asks the right one.
- Layer 7's DNS and HTTP half
  ({py:class}`~morpheus.stages.telemetry.tc7_dns_stage.TC7DnsStage` and
  {py:class}`~morpheus.stages.telemetry.tc7_http_stage.TC7HttpStage`, composed in
  `tests/morpheus/determinism/application_pipeline.py`), over one new primitive,
  {py:mod}`~morpheus.utils.query_entropy`, which finds the registered domain and measures the name below it.
  `morpheus:score:l7` has a producer, which leaves no score sourcetype without one; the TC-0 context store, the
  last stanza without a producer when this was written, has since gained one, and the SaaS and endpoint rules
  read it. **What the corpus caught that the prose had not.** R-B-L7-001's three conditions, read as three
  independent aggregates over a domain's hour, are satisfied by a SaaS domain with a hundred ordinary tenant
  names and one random one, since the count and the entropy are then met by different queries; the search counts
  subdomains only among the queries that meet the other two. And R-D-L7-005 written as a ratio never fires on the
  client that received nothing but refusals.
- Layer 7's SaaS sub-class and its two rules
  ({py:class}`~morpheus.stages.telemetry.tc7_saas_stage.TC7SaasStage`, composed with two
  {py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage` passes and a weekly
  {py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` in
  `tests/morpheus/determinism/saas_pipeline.py`), the first rules in this fork to read the TC-0 context store.
  `TC5DriftStage` gained a `max` aggregate, because a week's breadth is the last value of a running count and its
  mean is nobody's week. **What building it caught that the prose had not.** `morpheus:score:l7` is shared by three
  sub-classes, and its required columns had been the union of the first two's: a deployment emitting only DNS
  records would have been refused by the wire stage for lacking HTTP fields. The harness never noticed, because a
  composed frame carries every column. A sourcetype now declares each sub-class's columns separately, and a record
  must carry one set in full. And R-P-L7-006's "role unchanged" turned out to depend on which knowledge answers it,
  which is recorded above rather than left to be discovered on an investigation.
- Layer 7's endpoint sub-class and its rule
  ({py:mod}`~morpheus.utils.pair_history` and
  {py:class}`~morpheus.stages.telemetry.tc7_endpoint_stage.TC7EndpointStage`, composed with a
  {py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage` pass in
  `tests/morpheus/determinism/endpoint_pipeline.py`), one of the five sub-classes this fork builds at
  layer 7. **What building it caught that the prose had not.** The key the guide names for the sub-class cannot
  carry the rule, as recorded above. A pair's first appearance after the warm-up is itself an alert, so a benign
  "seen on the host" case has to be seen first inside the warm-up, or the corpus fires on its own history -- the
  first corpus did, twice. And the harness's first predicate re-derived novelty from the stage's "seen" columns
  rather than reading the column the search reads, so a stage that ignored the peer group passed every rule check;
  it now reads that column and asserts that the conditions it switches off, all in place, reproduce it.
- The first cross-layer chained rule that fires, R-C-001
  (`tests/morpheus/determinism/campaign_pipeline.py`, and a target host feature on
  {py:class}`~morpheus.stages.telemetry.tc5_novelty_stage.TC5NoveltyStage`). **What building it caught that the prose
  had not.** The rule names a lineage chain, a layer 3 trajectory and a layer 5 login to a host, and none of the three
  existed in a form the rule could use: the layers it joins are sealed on different entities, the trajectory is hours
  long, and the login had no destination. Each is recorded above with what was done instead. The field linter read
  `join type=inner` as a filter on a field named `type`.
- R-C-004 on the same campaign, extended with session, packet, handshake and SaaS collectors run through the layer
  4, 6 and SaaS pipelines their own rules are asserted over, and an estate-wide issuer history on
  {py:class}`~morpheus.stages.telemetry.tc6_certificate_stage.TC6CertificateStage`. **What building it caught that
  the prose had not.** "Novel for the environment" had no column: the per-destination issuer reference is silent on
  exactly the destinations an exfiltration reaches, which are new ones. And binding a host to a principal's "active
  session" needs the session's interval, not its existence -- a breach from the principal's own address after they
  logged off is the control that shows the difference.
- R-C-005 on the same campaign, with two sites' MAC tables closed into bindings, supplied DHCP leases, and named
  locations and a column prefix on {py:class}`~morpheus.stages.telemetry.tc5_travel_stage.TC5TravelStage`. **What
  building it caught that the prose had not.** "Within a window shorter than physical travel time" needs to know
  where a site is, and a resolved site arrives as a name: a binding resolver writes every value as text, and the travel
  stage rightly refuses a coordinate that is not a number, so the site's location is the estate's own record handed to
  the stage rather than a column on the event. And a second travel stage over the same sign-ins would have written
  over the first, so the geolocation journey R-D-L5-003 reads and the port-to-port one R-C-005 reads now sit side by
  side.
- The TC-0 identity and asset context store
  ({py:mod}`~morpheus.utils.bitemporal`,
  {py:class}`~morpheus.stages.telemetry.tc0_identity_stage.TC0IdentityStage`,
  {py:class}`~morpheus.stages.telemetry.tc0_asset_stage.TC0AssetStage` and
  {py:class}`~morpheus.stages.telemetry.tc0_enrich_stage.TC0EnrichStage`, composed in
  `tests/morpheus/determinism/context_pipeline.py`), which Part 6 had listed as must be built. `context:identity`
  and `context:asset` have producers, which left none of the fourteen stanzas of the time without one. Three layer 7 rules were the first to read
  it, and fourteen detections name a `ctx_` column now: R-B-L7-002 through the object's data classification, R-P-L7-006 through the principal's group memberships,
  and R-B-L7-004 through the host's peer group. **What the corpus caught that the prose had not.** A
  snapshot is how most HR systems report a departure -- by leaving the person out -- and the text above describes
  snapshots and deltas without saying what an omission means. Read naively, an omitted principal stays current
  forever, because nothing ever says otherwise; read as a deletion, the whole history goes. The store reads it as
  a retraction valid from the snapshot, which is the one thing the export actually states. And the join's default
  had to be chosen: enriching with everything the store holds lets a correction recorded later rewrite what an
  enrichment already said, which is the failure control 13 exists to catch, arriving through context instead of
  through a model.
- The inventory of what this all holds about a person, and the mechanism for holding less
  ({py:mod}`~morpheus.utils.personal_data` and
  {py:class}`~morpheus.stages.lineage.minimization_stage.MinimizationStage`). Every column the reference
  pipelines emit is classified by what it says about a person on its own, and a new feature column fails a test
  until somebody has decided which -- an inventory nobody checks is a snapshot of the day it was written. The
  counts are the finding: seventeen columns identify a person or an account, twenty-eight address their device,
  nineteen locate them, and two hundred and seventy-three are profile, two hundred and sixty-six of them behavioural,
  which is to say the largest thing an estate ends up holding is the part
  this design derives rather than the part it ingested. The stage drops or pseudonymizes at the wire boundary,
  with a keyed HMAC and no default key, stably so the per-entity story survives, and it refuses to pseudonymize
  a column whose domain its own definition bounds, because twenty-four hours of digests are read straight off
  the frequencies. What it is not is asserted beside what it is: a layer 5 record with every name and the desk
  port digested is re-identified through its own chain, off the layer 2 record one hop down, using the directory
  the estate supplies.
- Control 8 as a stage ({py:class}`~morpheus.stages.lineage.total_order_stage.TotalOrderStage`), placed
  once ahead of the first stateful stage. The telemetry stages flag out-of-order arrival rather than
  repairing it, and this is what imposes the order they depend on.
- The composed telemetry pipeline under control 13's seven checks
  (`tests/morpheus/determinism/telemetry_pipeline.py`): a snapshot-shaped layer 1 and layer 2 corpus with a
  hub, a spoof, an ARP flood, a reboot, a tap, a failing optic, an unpolled flap, two optic swaps and two 802.1X bypasses planted in it, run
  through every TC-1 and TC-2 stage, with the layer 2 bindings resolving the ARP stream onto the layer 1
  `entity_key`. Each planted anomaly is asserted as the column a rule would read, and nothing else fires.
  The second bypass arrives while a legitimate exchange on its own port is still open, and beside it sits a
  multi-domain port carrying a phone and a workstation whose outcomes interleave. Those two exist because
  timing an exchange per port rather than per device is wrong in both directions at once -- it hides the
  rogue and reports the phone -- and because the corpus previously carried no supplicant at all, which left
  `TC2AuthStage` running in its documented degraded mode for every composed check.

- The three verdicts this repository cannot render itself, packaged so each costs minutes and yields an artifact.
  `ci/scripts/gpu_conformance.sh` is one command that runs every `gpu_mode` variant plus the GPU coverage that
  carries no mode marker, and writes a JSON artifact naming the card, the driver, the date and the counts. It
  guards the three ways a GPU run has silently reported success here before: no device, so everything deselects
  and pytest exits zero; a marker filter quietly dropping a file, which is how the digest equivalence gate went
  unchecked after the host digest changed; and `--run_slow` omitted, so the cross-restart checks report skipped among
  a wall of passes. Without a device it exits non-zero saying so, because a silent skip must never read as a pass.
  It has since been run, and the verdict it rendered is the one recorded in the appendix of this guide.
  [`examples/splunk_lineage_app/validate`](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/validate/VALIDATION.md) does
  the same for the search head: one container, sample events generated by the same `run_pipeline` the tests call
  and put through the same `SiemWireStage` a deployment would, and an expectation per saved search. **One of the
  eighty-nine searches should return nothing**, and saying which emptiness is correct is the package's main job -- an
  empty result is this app's characteristic failure, and without that list a deployment cannot tell a rule that
  is working from a rule that is broken.
- One rule run end to end offline, from a file to bytes a SIEM parses
  ([`examples/behavioral_analytics`](https://github.com/kj299/Morpheus/blob/main/examples/behavioral_analytics/README.md)): a MAC address table
  in, closed binding records out, with `tests/morpheus/determinism/test_end_to_end_mac_spoof.py` reading those
  bytes back off disk, stamping `_time` by applying the shipped `props.conf`'s own regex and format to the raw
  line, and evaluating R-D-L2-004's predicate against the parsed JSON rather than against a frame. When it was
  written every other test here stopped one hop short of that, which is the hop both of the app's parsing defects
  were hiding in.
  R-D-L2-004 is the rule it can be done for: it needs one collector and no lookup, exclusion list or context
  store. The sample plants a spoof and an ordinary device that moved desks, and the rule separates them on the
  gap between sightings rather than on a suppression list.
- The four layer 2 detections, R-D-L2-001, 003, 004 and 005, as saved searches in the Splunk app, with
  their predicates asserted in Python over the planted corpus. 001 and 003 ship with the hook for the
  list each depends on. Until that list exists R-D-L2-001 fires on nothing and R-D-L2-003 fires on every
  redundancy gateway, so the two need the inventory for opposite reasons.
- The layer 1 detection R-D-L1-001, a transceiver serial that changed on a poll the flap count says the link
  never moved for, asserted the same way: the corpus's optic swap fires it, and a second swap whose link
  dropped between the polls, recorded by the device's own `ifLastChange`, does not.
- The layer 1 forecast R-P-L1-004, each port's receive level fitted over a trailing week and projected to its
  optic's floor, firing on the corpus's failing optic and on neither the tap's step nor the steady ports'
  jitter nor the optic that replaces the failing one.
- The layer 2 behavioural detection R-B-L2-002, a port's distinct-MAC count above the most it has carried in any
  hour of its own history, firing on the hub and the spoofed port -- the two R-D-L2-001 names -- without the
  designation list that rule needs.
- The network-object detections, each asserted on the one plant made for it and on its controls: at layer 1 the
  optical tap step R-D-L1-002, flap instability R-D-L1-003, the neighbour change R-D-L1-006, the error-rate step
  R-B-L1-005 and the volume departure R-B-L1-007; at layer 2 the new vendor on a VLAN R-B-L2-006 and the slow
  and instant 802.1X authorizations R-B-L2-007 and R-B-L2-008; with the `Device restart` report and the
  `lldp_adjacency` lookup the topology search keeps.
- The device detections, read off the switch's or router's own poll and asserted on the telemetry corpus's plants:
  a configuration change outside the estate's change window, R-D-L1-008, on the change at forty minutes and not
  the push inside the window, and the reboot-rate trajectory R-P-L1-009 on the reboot storm and not the single
  restart; and the chained R-C-003, asserted in the campaign harness on the rogue host alone, with each of its three
  controls fired only when the one condition it lacks is dropped from the rule.
- Provisional open bindings (`TC2BindingStage(emit_open_bindings=True)`), so live attribution has an
  answer inside the idle window, capped by a duration the consumer states rather than one the stage
  invents.
- Expiry driven by event time in both stateful layer 2 stages. `TC2AuthStage` abandons an exchange that
  never resolved, so a later outcome is not timed against it and a bypass still reads as one;
  `TC2BindingStage` closes a binding whose MAC has gone quiet past the idle timeout, so a soft join in
  the middle of that silence no longer attributes an event to a port the device had left. Both run on
  each row's own event time rather than a batch boundary, which keeps the closure in the same place
  however the stream is divided.
- Twenty-six per-entity trackers under `morpheus.utils`, each bespoke. Two conventions are followed silently
  rather than shared: a tracker either excludes the current sample from the baseline it is judged against
  (`cyclic_histogram`, `transfer_envelope`, `bucket_peak`) or includes it (`distinct_window`), and
  `quantize_value` is applied inside four modules and at the stage in the rest. Recorded here so a new
  tracker chooses deliberately (gap G82).
- Retention, reconciled under plan section 3.5: Part 2 asks for thirteen months on TC-1, TC-5, TC-6 and
  TC-7, and the app now retains `behavior_events` and every index derived from a scored event (summary,
  risk, health, quarantine, late) for 395 days, with `MAX_DAYS_AGO` 395 on every score stanza and on
  `morpheus:late`, so a backfill the index can still hold is not dropped at index time. Bindings and context
  keep 400 days, five longer than the events they attribute; edges keep 30, because an edge is derivable
  from the events it links (gap G74, closed). Thirteen months is the design's requirement, not a lawful
  basis, and an estate still reconciles it against its own policy.
- Thresholds as configuration, under plan section 3.6 ({py:mod}`~morpheus.utils.rule_thresholds`): the app's
  `rule_thresholds.csv` registers every threshold the detections compare against, `validate/derive_thresholds.py`
  proposes each placeholder from a baseline period of exported events by nearest rank, and every risk record
  carries its rule's `thresholds_hash`, digested as `config_hash` is. The sample corpora plant their attacks inside
  the only period they have, so the tool is shown working on them rather than proposing values to ship; the
  shipped thresholds remain the guide's placeholders until an estate runs it over a quiet period of its own
  (gap G60, closed).
- The determinism envelope on every event and the model stamp on every scored one
  ({py:class}`~morpheus.stages.lineage.determinism_stamp_stage.DeterminismStampStage`, behind the feature
  stages of all thirteen composed pipelines): every golden row but the quarantined records carries `determinism_tier`,
  `pipeline_fingerprint` and `config_hash`, every scored layer 5 row and host row carries `model_version` and
  `model_fallback_used`, every `morpheus:score:*` contract requires the envelope, and eight layer 5
  searches select the model columns. The configuration hash digests the settings that decide a corpus's
  output rather than the `Config`, so the CPU and GPU runs agree on it; the fingerprint folds in the
  thresholds the layer's shipped rules state, read from the app's own stanzas; the commit and image digest
  are `unknown` in a corpus, and a deployment supplies them.

- One count per connection at layer 3, whichever routers reported it
  ({py:mod}`~morpheus.utils.flow_stitch` and {py:class}`~morpheus.stages.telemetry.tc3_stitch_stage.TC3StitchStage`),
  and which way it runs and between which zones, from the estate's own list of networks
  ({py:mod}`~morpheus.utils.estate_networks` and
  {py:class}`~morpheus.stages.telemetry.tc3_direction_stage.TC3DirectionStage`), which R-B-L3-010 and R-D-L3-011 read.
- Hard joins across layers bounded by time, order, tenant and address translation
  ({py:mod}`~morpheus.utils.connection_join`), which `EdgeEmitStage` writes edges from.
- Host baselines at layer 3 ({py:class}`~morpheus.stages.telemetry.tc3_baseline_stage.TC3BaselineStage`, step 9):
  each host's hourly peak fan-out, fan-in and byte asymmetry over fourteen days, read by R-B-L3-001, R-B-L3-006 and
  R-B-L3-007 as a step above the host's own history, with the network corpus's fortnight of ordinary history and
  its DHCP and DNS servers as the controls. The shared host rule,
  {py:func}`~morpheus.utils.entity_key.normalize_hostname`, keys a host the same way in every stage that names one,
  and the asset record says what each host is.

### Features without a rule

Every column the feature stages of the composed corpora emit -- the TC-1 and TC-2 telemetry stages, the TC-3, TC-4
and TC-6 host stages, the TC-5 session stages and the TC-7 DNS, HTTP, service, SaaS and endpoint stages -- is read by
a shipped search, is an input of a committed model under `examples/layer5_model/models/`, or is listed here with the
reason it is neither. A feature nobody reads is either evidence for an analyst, a model input waiting for its model,
or a feature that should not have been built, and this table says which.
`tests/morpheus/determinism/test_feature_coverage.py` builds the stages, reads the columns they declare, and fails
when one is neither read, a model input nor listed, or when one listed here has since found a reader. A read is a
column named in a `search =` body; a comment that names a column to say why no search reads it is not one. The same
table is in the app's README. Context, join and identity columns are outside it: they are the inventory's, the
connection's and the machine's, and the rules that read them name them.

| Feature | Stage | Why no rule reads it |
| --- | --- | --- |
| `counter_wrapped`, `sample_out_of_order` | `TC1NormalizeStage` | How a delta was arrived at: a wrapped counter still yields one, an out-of-order sample yields none. `PipelineHealthStage` counts the second per collector; the `Device restart` report reads `counter_reset`. |
| `identity_renamed`, `reported_entity_key` | `TC1NormalizeStage` | With an anchor configured, whether the port's reported names differ from the anchored ones, and the key as reported. Not a detection: a rename is configuration. `reported_entity_key` is what a renamed port's layer 2 `port_key` matches (gap G39). |
| `crc_errors_delta`, `symbol_errors_delta`, `input_discards_delta`, `output_discards_delta`, `if_hc_in_octets_delta`, `if_hc_out_octets_delta` | `TC1NormalizeStage` | The counter changes `TC1RateStage` divides by the interval. R-B-L1-005 reads `error_rate` and `discard_rate`; R-B-L1-007 reads `bits_per_second` and `utilization`. |
| `bits_in_per_second`, `bits_out_per_second` | `TC1RateStage` | The two directions behind `bits_per_second` and `utilization`, which R-B-L1-007 reads. |
| `error_rate_baseline_buckets`, `bits_per_second_baseline_buckets` | `TC1RateStage` | How deep each history is. R-B-L1-005 and R-B-L1-007 read `_baseline_mature`, which is this against the stage's floor. |
| `bits_per_second_step` | `TC1RateStage` | The departure above the port's record. R-B-L1-007 fires in both directions, so it reads `bits_per_second` against `_baseline_max` and `_baseline_min` rather than the one-sided step. |
| `optical_tx_dbm_baseline`, `optical_tx_dbm_baseline_samples` | `TC1OpticalStage` | The transmit history behind `optical_tx_dbm_deviation`, which R-D-L1-002 carries as context. The rule fires on the receive side and reads that side's baseline. |
| `optical_rx_dbm_trend_residual_db`, `optical_rx_dbm_trend_significance` | `TC1ForecastStage` | How well the line fits and how far the slope is from flat: the figures for tuning the stage's two refusals. R-P-L1-004 reads `optical_rx_dbm_days_to_floor`. |
| `link_flap_unpolled`, `link_flap_last_change_inconsistent` | `TC1FlapStage` | How a count was arrived at: transitions the device recorded between two polls that saw the same status, and a status change the device's own record did not show. R-D-L1-003 reads the count and `link_flap_device_reset`. |
| `lldp_neighbor_chassis_id_distinct_count` | `TC1ChangeStage` | How many neighbours the port has ever reported: context for `_changed` and `_first_seen`, which R-D-L1-006 reads. |
| `bind_end_observed`, `bind_provisional` | `TC1BindingStage`, `TC2BindingStage` | Whether the source reported the end itself, and whether the record is an open binding emitted before its close. The lookup refreshes load every binding; R-D-L2-004 reads `bind_end_reason` and `bind_gap_ns`. |
| `ports_per_mac`, `ports_per_mac_first_in_window`, `ports_per_mac_saturated` | `TC2CardinalityStage` | How many ports one address was seen on inside the window, with its event flag and sample cap. R-D-L2-004 reads the same condition from the closed bindings on `binding:l2`, where `bind_gap_ns` says how close the two sightings were, and no shipped search reads the count. |
| `ouis_per_vlan_saturated` | `TC2CardinalityStage` | The sample cap on one VLAN's vendors. R-B-L2-006 carries `ouis_per_vlan_first_in_window` and fires on the step. |
| `macs_per_port_baseline_buckets`, `ouis_per_vlan_baseline_buckets` | `TC2BaselineStage` | How deep the history is. R-B-L2-002 and R-B-L2-006 read the step, which is null until the baseline is mature. |
| `macs_per_port_baseline_mature` | `TC2BaselineStage` | Folded into `macs_per_port_step`, which R-B-L2-002 fires on and which is null until the baseline is mature. |
| `arp_is_gratuitous`, `gratuitous_arp_count`, `arp_count_in_window`, `gratuitous_arp_ratio`, `gratuitous_arp_ratio_saturated` | `TC2ArpStage` | The share of one sender's ARP that was unprompted, with its per-row flag, its two counts and its sample cap. The telemetry corpus's flood raises it and the harness holds it to its counts; no shipped search reads it. R-D-L2-003 reads `macs_claiming_sender_ip`, the other shape poisoning takes. |
| `macs_claiming_sender_ip_saturated` | `TC2ArpStage` | The sample cap on one address's claimants, which makes the count a lower bound. R-D-L2-003 fires on more than one either way. |
| `auth_abandoned` | `TC2AuthStage` | The pending exchanges this row's arrival timed out. `PipelineHealthStage` sums it per collector into `morpheus:health`; R-D-L2-005 reads `auth_unpaired`. |
| `dsts_per_src_first_in_window`, `srcs_per_dst_first_in_window`, `dst_ports_per_src_first_in_window` | `TC3CardinalityStage` | Says which flow raised the count. The rules read the count; this is for the analyst reading the row. |
| `dst_is_private` | `TC3ReachStage` | Whether the destination is in a private range, which is a fact about the address. The rules read `dst_is_estate`, which is the estate's own word on what is inside it and is right for IPv6 and for public ranges the estate owns. |
| `internal_dsts_in_window` | `TC3ReachStage` | The numerator of `internal_dst_ratio`, which R-B-L3-001 reads instead. |
| `internal_dst_ratio_saturated` | `TC3ReachStage` | The ratio's sample cap. R-B-L3-001 carries `dsts_per_src_saturated`, the cap on the count it fires on. |
| `dsts_per_src_baseline_buckets`, `srcs_per_dst_baseline_buckets`, `byte_asymmetry_baseline_buckets` | `TC3BaselineStage` | How deep the history is. The rules read `_baseline_mature`, which is this against the stage's floor. |
| `flow_regularity_saturated` | `TC3BeaconStage` | The interval cap on one pair. A beacon is regular long before it binds. |
| `ip_ttl_saturated` | `TC3TtlStage` | The sample cap on one source's TTL samples, which a stable path never reaches. |
| `flow_bpp`, `flow_ppm`, `flow_psh`, `flow_fin`, `flow_ackpush_ratio`, `flow_fin_ratio`, `flow_rst_ratio`, `flow_syn_ratio` | `TC4FlowStage` | Per-flow model inputs. The searches recover the counts from their maxima rather than aggregate a running ratio -- an ordinary handshake opens with a bare SYN, so `max(flow_syn_ratio)` over it is 1.0, the scan's figure -- and the pinned booster `TC4AbpScoreStage` reads takes its own feature row. |
| `flow_bpp_envelope` | `TC4EnvelopeStage` | The envelope R-B-L4-005 measures against; it fires on `flow_bpp_envelope_breached`. |
| `flow_bpp_envelope_mature`, `flow_data_len_envelope_mature` | `TC4EnvelopeStage` | Folded into the `_breached` flags, which are null until the envelope is mature. |
| `logcount_saturated`, `asns_in_window_saturated` | `TC5NoveltyStage` | The sample caps on the two windowed features, which make them lower bounds. `PipelineHealthStage` counts saturated rows per collector. |
| `app_first_seen` | `TC5NoveltyStage` | Whether the principal has used this application before. R-D-L5-008 reads `location_first_seen` and `device_first_seen`; the application enters the score as `appincrement`. |
| `local_weekday`, `hour_share`, `weekday_share`, `weekday_unseen` | `TC5CadenceStage` | The weekday side of the histogram, and the smoothed shares behind both surprises. R-D-L5-007 reads `hour_unseen`; the weekday enters the score as `weekday_surprise_bits`. |
| `mfa_challenge` | `TC5RiskStage` | Whether this row was a multi-factor challenge. R-D-L5-004 reads the window counts, `mfa_attempts_in_window` and `mfa_denials_in_window`; the proportion enters the score as `mfa_ratio`. |
| `logcount_z_loss`, `appincrement_z_loss`, `deviceincrement_z_loss`, `asns_in_window_z_loss`, `hour_surprise_bits_z_loss`, `weekday_surprise_bits_z_loss`, `mfa_ratio_z_loss`, `auth_attempts_in_window_z_loss`, `auth_failures_in_window_z_loss` | `TC5ScoreStage` | The per-feature losses behind `mean_abs_z` and `max_abs_z`, which R-B-L5-001 reads. R-B-L5-002 reads `locincrement_z_loss` alone, the feature its rule names; the rest say which feature drove a score. |
| `drift_run_restarted` | `TC5DriftStage` | Whether a gap in the entity's windows restarted the run. The trajectory rules read `drift_rising_windows`, which the restart has already reset. |
| `session_duration_ns` | `TC5SessionStage` | The duration in nanoseconds. R-B-L5-005 reads `session_duration_s`, the TC-5 field. |
| `session_starts`, `session_unpaired`, `session_out_of_order`, `session_abandoned`, `session_unclassified` | `TC5SessionStage` | How the pairing went: a repeated start, a stop with no start, a stop before its start, the sessions this row's arrival timed out, an action that was neither. `PipelineHealthStage` counts them per collector into `morpheus:health`. |
| `ja4_client_changed` | `TC6FingerprintStage` | Measured, not reasoned about: in the layer 6 corpus every change on a settled host is either a first sighting, which R-B-L6-001 reads, or the host alternating between two stacks it has always had, which is that rule's control. A rule on the change alone fires only on the control. |
| `tls_client_key` | `TC6FingerprintStage` | The key the stage keeps a host's stacks on. Searches group by `src_ip`. |
| `abp_score`, `abp_anomalous`, `abp_model_version` | `TC4AbpScoreStage` | R-B-L4-001's booster. It scores every flow in the transport corpus between 0.89 and 0.93, above the upstream threshold of 0.5, so a search on it would fire on every flow; kept on the row, with the bytes that scored it, until what the model's classes mean is known (gap G48). |
| `sid_address_score`, `sid_bank_acct_score`, `sid_credit_card_score`, `sid_email_score`, `sid_govt_id_score`, `sid_name_score`, `sid_password_score`, `sid_phone_num_score`, `sid_secret_keys_score`, `sid_user_score` | `TC7SidScoreStage` | Each label's probability, for an analyst weighing a finding. R-B-L7-003 reads `sid_labels`, the labels above the model's threshold, and `sid_model_version`. |
| `cert_self_signed`, `cert_destination_is_global` | `TC6CertificateStage` | The two halves of `cert_self_signed_external`, which R-D-L6-003 reads. The first alone returns every self-signed management interface in the estate. |
| `cert_issuer_saturated` | `TC6CertificateStage` | The issuer cap on one destination, which a destination presenting more is already past. |
| `cipher_rank`, `cipher_floor` | `TC6CipherStage` | The numbers behind `cipher_tier` and `cipher_floor_tier`, which R-B-L6-004 reports, and `cipher_downgraded`, which it fires on. |
| `cipher_saturated` | `TC6CipherStage` | The suite cap on one pair. |
| `dns_client_key` | `TC7DnsStage` | The key the stage keeps a client's windows on. Searches group by `src_ip`. |
| `dns_subdomains_saturated`, `dns_domains_saturated` | `TC7DnsStage` | The sample caps on one domain's subdomains and one client's domains, which make the counts lower bounds. R-B-L7-001 and R-B-L7-008 fire on the counts either way. |
| `dns_answered_in_window` | `TC7DnsStage` | The denominator of `dns_nxdomain_ratio`, which R-B-L7-008 reads with `dns_nxdomain_in_window`. |
| `dns_subdomains_per_domain_baseline`, `dns_subdomains_per_domain_baseline_days`, `dns_domains_per_client_baseline`, `dns_domains_per_client_baseline_days` | `TC7DnsStage` | The client's busiest day and how many days it is over. R-B-L7-001 and R-B-L7-008 read the ratio against it and `_baseline_mature`. |
| `http_client_key` | `TC7HttpStage` | The key the stage keeps a client's windows on. Searches group by `src_ip`. |
| `http_status_class` | `TC7HttpStage` | The status reduced to its class. R-D-L7-005 reads the two counts the classes are summed into. |
| `http_4xx_to_2xx_ratio` | `TC7HttpStage` | Null for a client with no 2xx at all, the purest enumerator there is, so R-D-L7-005 tests `http_4xx_in_window > 0.7 * http_2xx_in_window`, the same inequality with the division removed. |
| `http_window_saturated` | `TC7HttpStage` | The sample cap on one client's requests, which makes the counts lower bounds. |
| `http_distinct_paths_baseline`, `http_distinct_paths_baseline_days` | `TC7HttpStage` | The client's busiest day and how many days it is over. R-D-L7-005 reads the ratio against it and `_baseline_mature`. |
| `http_ua_family_first_seen` | `TC7HttpStage` | Whether this client has sent this user agent family before. R-B-L4-004 reads `http_ua_os`; the novelty is per client rather than per principal, and no rule reads it until it is. |
| `service_connections_in_window` | `TC7ServiceStage` | The service's connections, beside its bytes and clients. R-B-L7-007 fires on the clients and carries the bytes. |
| `service_clients_saturated` | `TC7ServiceStage` | The sample cap on one service's connections, which makes its connection count, byte sum and client count lower bounds. |
| `service_client_fingerprints` | `TC7ServiceStage` | How many client fingerprints the service has ever seen: context for `service_client_fingerprint_first_seen`, which R-B-L7-007 reads. |
| `service_clients_baseline_days` | `TC7ServiceStage` | How many days the busiest day is over. R-B-L7-007 reads `service_clients_baseline_mature`. |
| `saas_baseline_key` | `TC7SaasStage` | The principal and operation the baseline is kept on. R-B-L7-002 groups by `user_principal` and `operation`. |
| `saas_baseline_samples`, `saas_baseline_saturated` | `TC7SaasStage` | How many priors the quantile is over, and whether the cap bound. R-B-L7-002 reads `saas_baseline_mature`. |
| `saas_operation_failed` | `TC7SaasStage` | Whether the operation reached nothing and so entered neither measurement; its ratio and breadth are null. Refusals are worth a rule of their own, which is not written. |
| `saas_week_id` | `TC7SaasStage` | The week the breadth count is in, from the stage's own epoch. R-P-L7-006 reads the weekly seal's window beside it. |
| `endpoint_host_seen`, `endpoint_peer_seen`, `endpoint_mature` | `TC7EndpointStage` | The halves of `endpoint_pair_novel`, which R-B-L7-004 reads. Carried so an analyst can see which half decided. |

### Must be built

Rewritten by [the retrospective](./12_behavioral_analytics_retrospective.md) on 2026-10-03 from the gaps it
verified; each row names the GitHub issue it was built under, all of them closed since, and the retrospective's gap table carries the evidence. The rows for
steps 1 to 5 (#52 to #56) left the table as they merged. The later rows record what shipped and which limitations remain. Step 16 ends at the collector contract.
For layer 4, the deployment supplies a capture and the fork reads it into TC-4 records.

| Component | Effort | Notes |
| --- | --- | --- |
| Upstream reuse decision | Small | Decided and measured, in Part 0's Pass 4: every DFP stage, the three identity-provider source stages, `MLFlowDriftStage` and `TimeSeriesStage` are rejected, each for a reason `examples/upstream_reuse/evaluate.py` measured and `test_upstream_reuse.py` holds to its artifact; the `dfencoder` `AutoEncoder` and `manual_seed` are reused, and the Azure sign-in fields are the normalization target. Closed by #67 |
| Tracker state across a restart | Medium | Built, in step 16's first part. All twenty-six trackers under `morpheus.utils`, and the device stage's reboot counter, round-trip through `to_state` and `from_state` over plain JSON types, byte-identical for the same history whatever the hash seed; the forty-three stages that remember list their memory and are checked against it under every parameter the liveness registry exercises; a stop for a checkpoint keeps open windows and bindings; `CheckpointDirectory` keeps the snapshots; scored rows carry `resumed_from_state`; and control 13's seventh check stops all thirteen composed pipelines halfway and reaches each golden from the snapshot alone. The snapshot is taken when the pipeline stops rather than at a window seal, for the reason check 7 records. The runners restore on start with `--state`. Closed by #68 |
| **The per-entity learned model for hosts** | Large | The principals' half is built, in step 8. Each principal of the session corpus has a `morpheus.models.dfencoder` autoencoder trained on the CPU by `examples/layer5_model/train_models.py` on a fortnight before the week it scores, committed as plain numbers under `examples/layer5_model/models/`, loaded and checked against its recorded version by `load_models`, scored in CI by a NumPy forward pass that agrees with the upstream class wherever Torch imports, and pinned in the manifest with the end of its training data, so no model scores the rows it was fitted on; a joiner falls back to a population model fitted on the same fortnight. R-B-L5-001 and R-B-L5-002 return their first rows, 42 and 28, on a search head too. Three findings came with it and are recorded rather than tuned away: the scores are uncalibrated where the fortnight never varied a feature, a cumulative feature keeps a principal firing until the next training window, and R-D-L5-008 misses a new place whose first sign-in failed. `run_model.py` now trains on the fortnight and scores the week through the same pinned scorer; its standing card artifact is the run of 2026-12-31. The hosts' half began in its own pull request: `EntityFrameStage` reduces each sealed hour of a host's flows, handshakes and process starts to one row on `host_key`, `train_models.py --hosts` fits one autoencoder per `ctx_peer_group` and one over every host as the fallback, and `TC5ScoreStage(entity_column="host_key")` scores the frame in a thirteenth composed corpus whose planted drifting host is the only one whose daily trajectory meets R-P-L3-009's conditions. The SIEM half followed in its own pull request: the frame rows reach the app on `morpheus:score:host`, Behavior summary rolls their scores into `peak_z` on the machine, R-P-L3-009 reads the trajectory, returns the drifting host's last three days on a search head and writes the `host_watchlist` R-B-L7-004 reads, and every other search returns what it did. Moving the host corpus onto the epoch timeline for that run refitted the models on the same rows in another order, and the drifting host's last day reads 379 where it read 551. The third part, the daily drift over the TLS and DNS columns, followed in its own pull request: a daily `WindowSealStage` and `TC5DriftStage(aggregate="max")` run over `ja4_client_distinct` per host in the presentation pipeline and over `dns_subdomains_per_domain` per client in the application pipeline, R-P-L6-006 and R-P-L7-009 read the trajectories with R-P-L5-006's two conditions and write the same `host_watchlist`, and a search head returned the creeping host's last three days and the slow tunnel's last four, with every other search returning what it did but R-B-L6-001, which fires on each stack the creeping host acquires. The slow tunnel is the traffic the trajectory exists for: 52 subdomains on its busiest day, half R-B-L7-001's floor, and 1.13 times the day before, so the rule beside it never sees it. Which entity classes have a score is tabulated below the table. Built under #59 |
| Risk write path and suppression for the shipped detections | Small | Built, in step 6. Every detection collects its rows into a `behavior_risk` index and is a per-result alert suppressed on its stated deduplication key for its dispatch window, from `lookups/rule_metadata.csv`; Chain assembly sums the risk records once each over the chains the events span and reads every resolver hop from one `resolution_methods` field; the behavior summary stopped summing a risk nothing wrote; R-P-L3-005, which read a field its own `streamstats` was creating, takes two passes and fired fifteen times then; and the field linter resolves a field another search creates only through an index that search collects into. A search-head run held 94 risk records for the 94 rows the detections then returned; with the learned layer 5 models it held 166 risk records for the 166 rows the detections returned, with step 9's host baselines it held 198, and with step 10's network objects it held 209, with step 13's services and applications it held 213, with step 15's devices and physical chain it held 221, with step 8's host segment it held 224, with the daily drift over the TLS and DNS columns it held 233, with plan section 3.2's commissioning rule it held 235, and with plan section 3.3's HTTP and process trajectories it held 242, and with plan section 4.1's sensitive data rule it held 245 risk records for the 245 rows the detections returned. No run has been made with the two traffic-direction rules, and one should hold 249 risk records for the 249 rows the detections are expected to return. Chain assembly returns one chain on the sample events, the tapped desk's at 135 against a threshold of 60, and the flooding host's, at 55, stays below it. Hysteresis stays not built until a real model scores near a threshold. Built under #57 |
| Clock skew where the corpora cannot measure it | Medium | Step 7's runs are recorded: the search-head runs on Splunk 10.2.8 -- all forty-eight searches on 2026-10-09, all seventy-eight on 2026-10-17 -- returned what `expected_results.json` says for every one, over events whose wire format the first run, on 2026-10-05, corrected; the conformance runs of 2026-10-09 passed every marked variant on a card, 759 of 759 before step 6 and 760 of 760 after it, the parity test over all twelve corpora among them; both results and the model artifact are committed and the documents' numbers are tested against them; the clock skew experiment decides all sixty-four detections, and did again after steps 9 to 13 and 15, after the two daily trajectories over the TLS and DNS columns, after the HTTP and process trajectories of plan section 3.3 and plan section 4.1's sensitive data rule, which are unmoved to a minute under the one clock each reads, and after the host segment's rule, which holds to a minute across the five collector clocks that feed and resolve the host frame, and after the two direction rules at layer 3, which hold to a minute on their routers' clocks, in a run that found R-B-L3-002 losing a beacon two routers report once their clocks are more than two seconds apart; the eight step 10 added hold to a minute on collector and switch clocks, step 11 measured layer 3 on its routers' clocks, and step 12's leases and inventory reports gave layers 4 and 6 clocks a sweep can move; section 3.2's commissioning rule holds to a minute on collector and switch clocks, as the layer 1 rules beside it do. What it could not measure remains: the SaaS pair's corpus carries one clock and needs the context store's record time per row, layers 4 and 6 are measured only as a uniform shift until their corpora carry an exporter per packet capture and an inspection point per egress, and the 120-second join tolerance itself needs a corpus whose chain steps sit within a minute of each other on different clocks. Recorded under #58; correcting the clocks rather than measuring them is #62 |
| Host baselines at layers 3, 4 and 6 | Medium | Built, in step 9. `TC3BaselineStage` keeps each host's hourly peak fan-out, fan-in and byte asymmetry over fourteen days, with an optional group column so one address in two routing domains is two hosts, and the network corpus gained the fortnight it is measured against. R-B-L3-001 fires on a step above the source's own history with the literal fifty kept as a floor, and a DHCP server's Monday checks, which the literal fired on, are its control; R-B-L3-006 reads fan-in onto a destination the inventory calls a workstation, R-B-L3-007 a first contact more lopsided than the host has ever sent, and R-D-L3-008 a port sweep inside the estate. `community_id` is on layers 3 and 6, and a report joins one connection across layers 3, 4 and 6 on it. `normalize_hostname` keys a host in the endpoint, asset, enrichment and envelope stages and in the layer 5 target, so `FIN-01` and `fin-01` are one host and R-C-001 joins without folding case; the asset record carries `device_role`, `os_family` and `os_version`, R-C-001 requires a server, R-B-L7-004 scales its severity by criticality and carries the owner, and R-B-L6-001 is gated on a managed host again. Every host feature is read by a search or listed under [Features without a rule](#features-without-a-rule), and a test holds the list to the stages. What remains: layer 4 still has no per-host baseline beyond the per-triple envelope, `ja4_client_changed` has no rule because the corpus shows nothing a rule on it would add, R-P-L3-005 now visibly fires on every host's first minutes of the day and wants the same step condition. The inventory is looked up on `host_key` at layer 6 since #63. Built under #60 |
| Host identity across layers, the lease producer and a real edge stream | Large | Built, in step 12. `TC2BindingStage` takes a grant column, so a DHCP server's acknowledgements close into leases that last the term the server granted, and an EDR agent's inventory reports into which machine each interface belongs to; the network, transport, presentation and application corpora, and the campaign's layers 3, 4 and 6, resolve each source address through both with `BindingResolverStage` and carry `mac_address`, `host_key` and each hop's binding identifier, with chains rooted on the machine. `TC7EndpointStage` writes the same `host_key` for a process, and a host identity harness seals four layers together and finds one workstation one entity and one chain, with a re-leased address as the control. `EdgeEmitStage` writes `morpheus:edge` records with both ends' identifiers and layers, the relation, the join method and the child's `lineage_id`; every estate and campaign resolver writes its binding's identifier; the SIEM gains `binding_l2` and `binding_l5_l2` with refresh and expiry jobs, a directory lookup the estate supplies, a host evidence report and an identity walk that agrees with the pipeline on all twenty-five sign-ins; and R-C-002 and R-C-004 join on `community_id` and `session_key` where present. Departures: chains stay one per layer in the single-layer corpora, which seal alone, and only the harness seals layers together; the layer 3 and 4 compositions carry `host_key` without the machine's asset context, which the harness attaches; DNS and HTTP are resolved to a machine but not to a session, because the application corpus has no sessions; and the reference corpus's flows are no longer sent to the SIEM, rather than being renamed. The DHCP and EDR collectors themselves are not Morpheus. Gaps G03, G04, G17, G43, G52 and G80 are closed by #63 |
| Network-object detections on existing columns, traffic volume, VLAN, 802.1X timing, binding ends | Medium | Built, in step 10. R-D-L1-002 reads the optical tap step, R-D-L1-003 flap instability with restarts excluded, R-D-L1-006 a neighbour the port has never had, and a `Device restart` report gathers the reboot flags into one row per device. `TC1RateStage` divides each delta by its interval into error, discard and traffic rates and `utilization` against `link_speed_bps`, from the 64-bit octet counters TC-1 now requires, and measures each port's error rate against its own peak (R-B-L1-005) and its traffic against its own peak and trough per UTC hour (R-B-L1-007). `link_key` names a link by its two ends and `Topology - LLDP adjacency` keeps the record; R-B-L2-002 leaves trunk and LAG-member ports out. `ouis_per_vlan` is keyed `site_id:vlan_id`, measured against its own history and read by R-B-L2-006; the four-part key is gone from Part 2. `TC2AuthStage` keeps each port's 99th percentile and R-B-L2-007 and 008 read its two tails. `TC2BindingStage` gains a stop column and a snapshot mode, and the corpus ends one binding `explicit` and one `snapshot_absent`. What remains: a link resolves to one name from both ends only where the LLDP identity and the key the poller builds agree, which needs TC-0's mapping; a restart splits each of its ports' layer 1 bindings for the poll its neighbour is unknown; discards have no baseline; and the hour-of-day history is untested beyond one hour of corpus. Built under #61 |
| Envelope validation, clock quarantine, collector and pipeline health, late-arrival delivery, platform baselines | Medium | Built, in step 11. Every corpus record carries `observed_time`, `ingest_time`, `clock_source`, `clock_offset_ms`, `sampling_policy` and `tenant_id`, and every layer 3 flow `exporter_id`. `EnvelopeValidateStage` stamps `ingest_time`, marks a missing field that has no stated reason, and quarantines a record whose clock is unsynchronized or more than a second out: the telemetry corpus's DMZ poller, three polls at 4500 ms, reaches `morpheus:quarantine` and nothing else. `CollectorSequenceStage` finds the ARP sensor's three undelivered records; `PipelineHealthStage` writes 1,100 `morpheus:health` records over the sample events, and its per-feed baseline steps on the SaaS corpus's doubling tenant alone. Nine more stateful stages refuse a far-future time; a late flow reaches `morpheus:late` and no detection, and every detection reads `window_complete=true`. Four reports ship with expectations, and Part 2 gains TC-P. The layer 3 to 7 window stages' clocks are guarded too: twenty-one TC-3 to TC-7 stages and `WindowSealStage` take `max_clock_skew_seconds`, a row further ahead of the stream than it allows enters no window, moves no watermark and sets `clock_refused`, and the sealer emits such a row in its own `sealed_by=refused` message rather than letting one far-future row seal every open window. What is not built: correcting an event time by the offset a collector reports |
| Device telemetry class and R-C-003 | Large | Built, in step 15. A `tc1_device` sub-class keyed `site_id:device_id` carries the device's own poll, and `TC1DeviceStage` reads a restart from `sysUpTime` as the counter normalization does, measures restarts per period against the device's own thirty days and counts the periods running that each held more, which R-P-L1-009 reads, places a configuration change against the estate's change window, which R-D-L1-008 reads, and differences the routing table. The `Device restart` report reads the device's restart first and gathers its ports' flags beside it. `TC2CardinalityStage` keeps OUI novelty per port as `oui_first_seen_on_port`, the closed binding carries `oui`, and `TC3ReachStage` writes `dst_is_management` from the estate's prefixes, with a `vlan_designations` lookup on the search head. R-C-003 ships, over a rogue-host actor in the campaign corpus, which now holds layers 1, 2 and 3 at headquarters, with three controls each one condition short. What remains: the gauges -- `cpu_util`, `mem_util`, `syslog_rate`, `bgp_peer_count` -- are carried and read by no rule; a change window is one window for the estate rather than one per device or per day; and the management prefixes are given to the stage and to the lookup separately, so the two can disagree. Built under #65 |
| Service and application entity | Large | Built, in step 13. `TC7ServiceStage` keys a service on `sni:dst_port`, or `dst_ip:dst_port` without a name, and measures its connections, bytes and distinct clients per window, new client fingerprints, and its clients against its own busiest day; R-B-L7-007 reads it. DNS and HTTP clients are measured against their own busiest day, and R-B-L7-001 and R-D-L7-005 threshold the ratio with the literal as a floor; `TC7DnsStage` reads `response_code` into an NXDOMAIN ratio and counts distinct registered domains per client, and R-B-L7-008 reads both; `TC7HttpStage` reads the user agent into a family, an operating system and per-client novelty. `TC6CertificateStage` keys a destination on `dst_ip:sni`, and R-D-L6-002 groups on it. TC-0 gains an `application` kind keyed `address:port` and carrying `service_account` and `owning_team`, produced by `TC0ApplicationStage` on `context:application` and attached as `ctx_application_*` at layers 4, 6 and 7; the context corpus reassigns a server and records it late. `TC4FlowStage` carries the options, segment size and window of each SYN packet into a per-host `stack_fingerprint`, and R-B-L4-004 ships as a join on `host_key` rather than on a flow. What remains: `client_app` is still read by nothing; a SaaS application is not yet an entity of its own, only the servers that answer for one; the 5xx ratio is not measured per service; and user agent novelty is per client, not per principal. Gaps G10, G29, G49, G50, G51 and G77 are closed by #64 |
| Model rules R-B-L4-001 and R-B-L7-003 | Medium | Scored, under the repository audit's ruling D2. Both models moved into `models/inventory`, which records each file's digest and upstream provenance; `TC4AbpScoreStage` scores the ABP booster through XGBoost and `TC7SidScoreStage` the SID model through ONNX Runtime, both on the CPU and both in the CI tiers, and every score carries the version of the file that produced it. The Triton path is removed. Under plan section 4.1 both stages run in the composed pipelines: the SID model over the HTTP class's `request_body`, where R-B-L7-003 ships and finds the leaker's three bodies and not the ordinary client's, and the ABP booster over every flow in the transport pipeline. What remains: R-B-L4-001 is not a detection, because the booster scores all 456 of the transport corpus's flows between 0.89 and 0.93, above the upstream threshold of 0.5, and of the 200 random probes in its conversion check only 10, all large PSH-free flows, score below it; which class the upstream model meant as anomalous is not recorded. Gap G48 in the retrospective |
| Entity sharding router configuration | Small | Built for layer 5: `compositions/session.py` takes `shards=N` and wires `ShardSplitStage` and `RouterStage` over {py:mod}`~morpheus.utils.sharding`. The other layers' compositions do not take it yet. Built under #66 |
| Runnable segment compositions and SIEM transport | Large | The runners are built, in step 16: `examples/behavioral_analytics/run_<segment>.py` for all ten segments, the host segment among them, reads one JSON lines file per class with `FileSourceStage`, runs the segment's composition, and ends in `MinimizationStage`, `SiemWireStage` and a new `SiemWireSinkStage`, which writes a file or a Kafka topic per sourcetype with null fields left out, as neither generic writer does. Beside the scored stream every runner but the context one writes `morpheus:health` through `PipelineHealthStage` as `envelope.health` runs it for the harnesses, and `morpheus:edge` through `EdgeEmitStage` for a segment whose corpus module names its hops in `EDGE_HOPS`, so both monitors are fed, the edge one by the network, transport, presentation and application segments, which name theirs. `--state` restores every stage's memory on start and checkpoints on stop, and `test_segment_runners.py` holds each runner's output to its composition line for line, restarts three segments halfway with equal output, and finds no principal in any segment's output under the example policy. Every health count is compared as written in that restart check, `fallback` included since plan section 3.7. Building them found two more NaN-identity defects: `TC6ContentStage` counted a missing content type as present, and `MinimizationStage`'s copy check matched a gap in a digested column to a gap in a kept one. The compositions live in `morpheus.compositions`, and the runners import them from there. The transport is configured: `examples/splunk_lineage_app/transport/` holds a Splunk Connect for Kafka sink over one topic per sourcetype, posting to the raw endpoint so the `props.conf` stanzas set `_time`, and an `inputs.conf` with the HEC token and a forwarder monitor per runner file, all rendered from the sourcetype inventory and held to it, to the app and to the runners' own naming by `test_splunk_transport.py`. Every registered stage is a `morpheus run pipeline-other` command, and `test_lineage_stage_cli.py` builds each one and holds the nine compositions in the example README to the CLI; widening it found three constructors the CLI could not build and that an absent list option reached a stage as an empty tuple rather than its None default, which is repaired in `register_stage`. The sharding variant is built: `session_pipeline.run_pipeline(shards=N)` runs the layer 5 composition as control 4 describes, over `ShardSplitStage` and `RouterStage` keyed on `stable_shard`, and the harness holds it to the unsharded golden on every column about an entity, with the three stream-accounting columns (`sealed_by`, `day_sealed_by`, `session_abandoned`) named as the ones a branch decides for itself, and a negative control that splits a principal across branches and changes the features. The real-feed normalizations are in the row below. Built under #66 |
| Per-class collector input contracts, samples and layer 3-7 normalization schemas | Medium | The contracts and samples are built, in step 16: `examples/behavioral_analytics/input_contracts.json` names the type, unit, collector-side source and whether it is required for every column of all twenty-one input classes, `collector_contract.md` is rendered from it, each segment's corpus is exported to `samples/<segment>/<class>.jsonlines`, and `test_input_contracts.py` holds all twelve corpus builders to the contract and the committed files to what the builders build. The normalization is built too: `FlowRecordNormalizeStage` takes IPFIX, decoded from a packet capture by `morpheus.utils.ipfix` (RFC 7011 templates scoped per exporter and observation domain, RFC 5103 reverse counters), into the TC-3 record, `exporter_id` included, and `morpheus.utils.collector_schemas` holds one `DataFrameInputSchema` per sub-class, at first at layers 5, 6 and 7 -- Microsoft Entra ID sign-in records, Zeek `ssl.log` joined to `x509.log`, `http.log`, `dns.log`, the Microsoft 365 unified audit log and Windows System Monitor event 1 joined to the event 7 of its own image -- with Zeek read through `parsers/zeek.py`, whose pandas path could not read a standard Zeek header and now does. The sign-in mapping is the one `examples/upstream_reuse/evaluate.py` measures as its `azure` source, and a test holds the two to each other. `examples/behavioral_analytics/fixtures/` renders seven committed samples in those formats (and, since the repository audit's plan sections 4.7b and 4.7c, every other class's sample, from Telegraf's SNMP metrics to NetBox's changelog), and `test_collector_schemas.py` holds each normalized fixture to its sample column for column and the network, transport, session, application, SaaS and endpoint segments run over them to the files they write from the samples, byte for byte. Zeek cannot carry what an inspecting proxy saw inside a TLS session, so `content_type_declared` and `content_type_detected` are null from it, and a cloud identity provider has no on-premises `target_host`, so that is null from the Entra ID schema; the test asserts both rather than excusing them. `collector_schemas.packets` reads a packet capture file for `TC4FlowStage`; capturing live is the deployment's. The upstream DOCA path could not be that source, since its `DocaConvertStage` emitted only `src_ip` and the payload, and the repository audit's ruling D1 removed it. The transport check in `test_collector_schemas.py` compares the runner's output from the normalized capture with its output from the TC-4 sample. This completes the layer 4 input work in #66. |
| TC-1 and TC-2 collectors | Medium | The SNMP, LLDP, DHCP, and 802.1X polling itself. Tier 1 is not Morpheus; the counter normalization those collectors feed does ship, as `TC1NormalizeStage`, and it consumes raw monotonic totals with sysUpTime beside them, not pre-differenced deltas. Out of scope by design; not tracked |
| Graph store beside Splunk | Medium | Optional by design: nothing in Part 3 depends on it and Splunk is the detection surface. Deliberately left open. The one concrete piece worth taking early is small and is listed under the network-object detections above: an LLDP adjacency lookup over the layer 1 rows' `link_key`, which step 10 built and the app refreshes, and an 'Entity view' SPL recipe per entity class in the app README, which is not written. Not scheduled; recorded as gap G08 |
| Cloud control-plane sub-class (`tc7_cloud`) | Medium | CloudTrail, Azure Activity, GCP Audit and Kubernetes audit are outside the design although a role assumption or `kubectl exec` has exactly the shape `TC7SaasStage` measures. Specified in Part 2 with the baseline key extended to (principal, account, operation); the corpus, variant column set and rule are not written, though the service entity and normalization schemas they waited for now exist. Not scheduled; recorded as gap G56 |

### Which entity classes have a score

Step 8 asked, at its end, which classes of entity carry a score of their own and which carry a trajectory over one. A
learned score is `TC5ScoreStage` reading a committed autoencoder and writing `mean_abs_z` and `max_abs_z`; a trajectory
is `TC5DriftStage` over a daily or weekly seal, writing `drift_rising_windows` and `drift_rise_sigmas` for a predictive
rule to read; and the two layer 1 predictive rules and R-P-L3-005 read rises that their own stages or the summary count,
with no model and no drift stage behind them.

| Entity class | Learned score | Trajectory over | Rules that read it |
| --- | --- | --- | --- |
| Principal (`user_principal`) | One `dfencoder` autoencoder per principal, `session_pipeline` | The daily mean of its score; its weekly object-type breadth, `saas_object_types_in_week` | R-B-L5-001, R-B-L5-002, R-P-L5-006, R-P-L7-006 |
| Host (`host_key`) | One autoencoder per `ctx_peer_group`, `host_score_pipeline` | The daily mean of its score; its daily distinct TLS stacks, `ja4_client_distinct`; the daily largest subdomain count it asks one domain for, `dns_subdomains_per_domain`; its daily busiest ten minutes of distinct paths as an HTTP client; its daily distinct process pairs | R-P-L3-009, R-P-L6-006, R-P-L7-009, R-P-L7-010, R-P-L7-011 |
| Port, link and device (layers 1 and 2) | None | The optical forecast's days to threshold and the device's reboot rate, each counted by its own stage | R-P-L1-004, R-P-L1-009 |
| Flow source (layer 3) | None | Fan-out rises counted over the behavior summary by `streamstats` | R-P-L3-005 |
| Service, application, VLAN, transfer | None | None | -- |

The host's two column trajectories are keyed on `src_ip` in the pipelines, where the handshakes and queries carry the
address, and the searches write the watchlist under `host_key` where the lease named the machine and the address where it
did not. HTTP and process behaviour have theirs since: R-P-L7-010 reads each client's busiest ten minutes of distinct
paths a day, and R-P-L7-011 the number of distinct process pairs each host starts in a day.

### Open questions this work has not answered

Distinct from the table above, which lists components that are absent. These are questions the design
raises and should not be assumed away. Three of them have since been answered; the answers stay here, under
the question that produced them, rather than moving somewhere tidier, because what a question turned out
to be is worth more to the next reader than a clean list of open ones.

**How much does clock skew between nodes degrade behavioral integrity, quantitatively?** All sixty-four shipped rules are swept over ten of the thirteen pipelines: thirty-eight are measured against clocks that genuinely disagree, twenty-four under a uniform shift, and the SaaS pair arrive through a corpus with a single clock and are recorded as not measured. Every join here
is a join on time across sources that do not share a clock, and the
[collection section](https://github.com/kj299/Morpheus/blob/main/README.md#clock-drift-which-is-three-problems-wearing-one-name) argues
qualitatively that some features are far more sensitive than others -- R-C-002's `gap > 0`, as it was first
written, inverted on sub-millisecond disagreement, impossible travel silently carries no score when two authentications
reorder, and the MAC-in-two-places interval absorbs each switch's offset directly. **None of that has
been measured** -- until now. [`examples/clock_skew/run_experiment.py`](https://github.com/kj299/Morpheus/blob/main/examples/clock_skew/README.md)
is the experiment this paragraph asked for: spread the clocks across a window of a given width, re-run the
composed pipelines over the same seeded corpora, and report which columns move, by how much, and at what width
each shipped rule changes its decision. It is the shape control 13's sweeps already had, differing only in what
it perturbs, and it runs anywhere, in about fifteen minutes on four cores.

The magnitude is the width of the spread rather than a shift, so that it means one thing: the worst pair of
clocks in the estate disagrees by exactly that much. A decision is keyed on what a rule accuses rather than on
when, because a detection identified by its timestamp would differ under every non-zero offset and would
measure the injection rather than the damage.

What a sweep can say depends on the clocks a corpus has, and the sixty-four rules divide three ways that must
not be added together. **Thirty-eight read inputs from clocks that genuinely disagree** -- the estate's collectors
and switches for layers 1 and 2, the campaign's eleven collectors for the chains, five routers' clocks for
layer 3, seven hosts' own clocks for process ancestry, for R-B-L6-001's managed-host gate and R-B-L4-004's
join, the machine a handshake or a packet resolves to through leases and inventory reports on clocks of their own,
and for R-P-L3-009 the flow exporter, the inspection point and the EDR whose records meet in one row of the host
frame -- and of those, only R-D-L2-004,
R-P-L3-005 and R-B-L3-002 move within a minute. **Twenty-four read inputs that all come through one clock** in a corpus with
several: every layer 5 sign-in comes through the identity provider, each application class through its own
collector, and every packet and handshake through the one sensor and inspection point their corpora have beside
the DHCP server and inventory feed. For them a sweep is a uniform shift, which measures boundary proximity rather
than disagreement; all twenty-three are unmoved, the two daily trajectories over the handshakes and the queries among them, as is rule R-B-L7-003, and R-P-L5-006 once moved, for the reason below. **Two are not
measured**: the SaaS corpus arrives through one collector, so the sweep gives that clock no offset, and the
artifact records `"one clock"` for its rules rather than a tolerance nobody tested. Measuring them needs the
context store's own record time per row, and measuring layers 4 and 6 as more than a shift needs what a
deployment's records would carry and these corpora do not -- an exporter per packet capture, an inspection point
per egress. Where rules do move, three findings are worth more than the confirmations.

**The chains hold far past their join tolerance, and three of the five, when they break, accuse a control.** No
chain changes up to ten minutes of spread, five times its 120-second tolerance -- which says more about the corpus than the
tolerance, since no chain's steps sit closer than four minutes to the edge of what it allows, and a corpus that
tests the tolerance has to put two steps within about a minute of each other on different clocks. Each then
breaks at an edge the clock assignment explains to the second: R-C-001 at 800 seconds, R-C-002 at 1400, R-C-004 at
4000 and R-C-005 at 7201, and R-C-003 at no spread swept, to three hours: its port event and its new vendor come
through one poller, at the middle of the eleven clocks, so no collector spread pulls its first two steps apart. The first three breaks are each a **new accusation** -- a control the corpus planted for
the chain to stay quiet on -- while the attacker is still caught, and those attackers are lost only later, at 901,
3201 and 16,201 seconds. R-C-005 breaks the other way: since step 12 its leases come through the DHCP server's own
clock, so its control's sign-in no longer drifts back into an unmoving lease, and what breaks first is its
attacker's first sign-in sliding before the HQ MAC table's first sighting of the desk. For three chains a failure
under skew is therefore a false positive before it is a missed detection, which is the opposite of what the layer 2
rule below shows; for R-C-005 it is the same, and all of it is on the record. R-C-004's break was not a
join tolerance at all: a control's session end, on one collector, overtook its breach on another, and the session
interval decided it.

**R-D-L2-004 fails against switch clocks and is immune to collector clocks.** This document said the
MAC-in-two-places interval absorbs each switch's offset directly. It does -- and that is exactly why a
collector's offset does nothing, because both sightings of a displaced MAC arrive through one MAC table feed,
so its error moves them together and cancels out of the interval. Only the switches' own clocks pull the pair
apart. The corpus's cross-switch spoof is two seconds wide against a sixty-second threshold, so a minute of
spread reads it as sixty-two seconds, an ordinary move, and the detection is lost while the simultaneous spoof
beside it keeps firing. A missed detection with nothing visibly wrong is the worst shape an operator can be
handed. The number generalizes as a ratio rather than as sixty seconds: the rule tolerates the slack between
its threshold and the real sweep time, and tuning the threshold down to the sweep spends that slack.

**R-P-L5-006 looked fragile at one millisecond and was not.** A hundred and twenty-seven of the layer 5 corpus's
three hundred and eighty-five authentications sit exactly on an hour mark, because the corpus builds its times
from whole hours, and an event on a boundary changes hour under an offset of one nanosecond, moving its surprise
and its score. Under the reference arithmetic that cost three of the six principal-days the rule accused; move
the same events into the middle of their windows -- a uniform shift, which is not a skew at all -- and a full
minute changed nothing. Under the learned models a millisecond still moves the inputs and no longer moves the
accusations. The exposure is the fraction of events near a window edge, not the size of the clock error, which
is a property of an estate's traffic rather than of its NTP discipline, and whether it reaches a decision is a
property of the scorer. It is also a warning about this kind of measurement: a corpus built on round numbers
overstates the fragility of anything measured against it, and the only way to know was to move it and look
again.

**The ladder's rungs do not fail together, which counting spans alone would have hidden.** Chains keep their
span at every width on both axes: fifteen still hold three layers and all fifteen desk sign-ins still resolve to
the port they were made at, because a principal reaches a port through an 802.1X session lasting most of the
hour. The rung below reaches through a MAC binding lasting one poll cadence, and there a minute is a large
fraction of the interval: of 1045 ARP observations rooted on a port, ten fall back to their own address and
five acquire a port they did not have. Attribution moved while reach did not.

Each of those findings is asserted in `tests/morpheus/determinism/test_clock_skew_experiment.py` against the
pipelines rather than quoted from a saved artifact, and the experiment's own machinery was sabotaged three ways
first -- making the magnitude mean the largest offset rather than the spread, making the injector a no-op, and
pointing the switch sweep at collector clocks -- with each break failing the test that exists for it. The third
is the one that matters: without it, a sweep that quietly measured the wrong clock would have confirmed this
document's prediction and missed the correction.

Step 11 built the control and ran the different experiment. Every corpus record now carries `clock_source` and
`clock_offset_ms`, and `EnvelopeValidateStage` holds a record whose collector reports its clock more than a second
out. The experiment runs every collector sweep twice -- uncorrected, and with each skewed collector reporting the
offset it was given -- and the two curves are in [the experiment's README](https://github.com/kj299/Morpheus/blob/main/examples/clock_skew/README.md).
The delta is one finding. Inside the bound, quarantine costs nothing: at a second's spread no corpus holds anything
but the DMZ poller it always holds. Beyond it, no rule ever accuses something it should not, but every rule reading a
held collector loses everything it accused -- at ten seconds, sixteen accusations on the estate, thirty-one on
layer 3, five on layer 4, twenty-two on layer 5, twelve on layer 6, fifteen on DNS and HTTP and all five chains'
attackers -- at spreads where the uncorrected pipeline still decided
correctly, because the single-layer rules held to a minute and the chains to thirteen. Quarantine trades a wrong
answer for no answer, and a one-second bound makes that trade long before any rule here needs it; the bound
belongs per class, set from the tolerances above. It is not a correction: nothing subtracts a reported offset from
an event time. And it cannot see a clock the envelope does not describe. The network corpus now names the router
that stamped each flow, and swept on five routers' clocks eight of its ten rules hold to a minute. R-B-L3-002 loses
the beacon that two routers report at eight seconds of spread, and R-P-L3-005 one of its twenty accusations, a rise
of the scanning workstation's, at a minute; no collector's `clock_offset_ms` could have caught either. {py:mod}`~morpheus.utils.event_clock` still bounds only the catastrophic
case, and its default would not notice a device an hour out.

**Why does no chain span more than two layers?** Closed. One at a time, and the last of them here.
{py:class}`~morpheus.stages.lineage.envelope_stamp_stage.EnvelopeStampStage` put `osi_layer` and `entity_key` on
every record, and `Behavior summary - per-layer scores` went from zero rows to 355. Then
{py:class}`~morpheus.stages.lineage.chain_anchor_stage.ChainAnchorStage` made the chain root a per-row decision:
an ARP observation whose MAC the binding table placed on a port now roots on that port, with
`chain_anchor_source` recording that it got there through a soft join, and the four chained classes are sealed
in one pass over their union in event-time order so the port's chain holds its members from both layers. In the
corpus, 39 of 210 chains span two layers, which is the two-layer proof the sequencing recommendation asks for
before scaling further. The summary dropped to 320 rows in the process, because groups that differed only in
`lineage_id` collapsed once resolved observations stopped carrying a chain per address.

The third layer is now closed too. It needed the two things this section named -- a corpus where the same people
appear at both layers, and a binding from identity to principal -- and `tests/morpheus/determinism/estate_pipeline.py`
is both. Layers 1 and 2 are the telemetry corpus unchanged; layer 5 is the desk authentications the people at
those ports made during the same hour. Two bindings carry a principal down to a port, and the split between them
is the point:

- **The directory** (`user_principal` to `dot1x_identity`) is supplied. Which identity a person presents is an
  employment fact that lives in an identity provider, and no volume of telemetry produces it.
- **The supplicant table** (`dot1x_identity` to `auth_port_key`) is derived, by the same
  {py:class}`~morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage` that closes MAC bindings, keyed on the
  identity rather than the address. An 802.1X exchange already says who was on a port and when, which is a
  binding in everything but name, and the stage was general over its key before it was asked to be.

Walking both in order gives `user_principal` to `dot1x_identity` to `auth_port_key`, and that last value is
layer 1's `entity_key` byte for byte -- which is what lets one chain hold all three layers. Fifteen chains do,
across the three desks. The two negative controls matter more than the count. The remote worker the directory
does not name resolves to nothing and shares no chain with any port, because a ladder that put him at another
person's desk would be worse than one that stopped at two layers. And the sign-ins that happen after the
hour's last 802.1X exchange resolve to nothing either: a binding is an interval, not a lookup, so the same
person resolves earlier in the hour and not later. Both are asserted, and the harness was sabotaged four ways --
naming the remote worker in the directory, rooting layer 5 on the principal, making the supplicant binding
eternal, and sealing layer 5 apart -- with each break failing the test that exists for it.

`Chain assembly - cross-layer risk` returns one row, and it is worth being exact about how, because for a long
time it returned none and the reason kept changing. Its first threshold, `dc(osi_layer) >= 3`, has been met since
the estate pipeline sealed layers 1, 2 and 5 together. The line after it, `total_risk >= 60 OR (layer_span >= 4 AND
peak_z >= 4.0)`, was not: every detection ends in `| collect index=behavior_risk`, so its rows outlive its job, and
the chain search sums those records per lineage, once each (gap G11, issue #57), but on the sample events the two
detections that accused a three-layer chain accused different chains -- R-D-L2-003, the gateway two MACs claimed,
at 55 on the port the flooding host sits at, and R-D-L1-002, the tap, at 50 on Carol's -- and no chain reached 60.
The repository research pass of 2026-10-24 found the fork's headline capability validated only as a correct empty,
and planted the actor the search exists for: the workstation on the tapped port claims the gateway in the window
after the tap, so that port's chain carries 50 and 55 together, 105, and the search returns it, naming both rules
and the three resolution methods the ladder took. R-D-L1-010, which reads the same lost light against the port's
commissioning level, later added its 30 to the chain, which now sums to 135 and names three rules. The flooding host's chain stays at 55 beside it, the quiet case
that proves the threshold is doing the work. The run of 2026-10-26 was the first to return the row on a
search head, and every run since has. Before that change no detection stanza collected, raised a notable or alerted, so
`risk_score` never landed in any index the chain search read, and three documents called that a deployment step.
The `morpheus:edge` events carry the chain now: `EdgeEmitStage` writes each edge with its child's `lineage_id`, so
an edge's join method is counted with the chain it belongs to.

One consequence of sealing the union is worth stating because it looks like a change and is not. 129 rows in
the layer 2 corpus moved from `sealed_by = flush` to `sealed_by = watermark`: the ARP and 802.1X streams end
before the layer 1 stream does, so sealed alone their last windows were only ever flushed, and sealed together
layer 1's later samples advance the watermark past them. Nothing about lateness, revision or window membership
changed. That is the union behaving the way a deployment's interleaved stream would, which is the point of
sealing it that way.

**Should `binding_l1` be bucketed after all? Decided: yes, and beside the current-state lookup rather
than instead of it.** The question was whether a lookup keyed on `port_id` and `switch_id` with no bucket
is good enough. It is not: a port whose optic is replaced collapses to a single row, so the lookup answers
what is in a port *now*, and an investigation into last Tuesday resolves that port to the optic installed
on Wednesday, silently and with no indication that the answer is from the wrong interval.

None of the three options this section used to list was taken. Bucketing every port across every day of
the retention period pays the storage cost for the estate rather than for its churn; a range join is not
something a Splunk lookup does; and resolving history from the `binding:l1` events instead of from a
lookup makes the last hop of the ladder a different kind of operation from every other hop, which is the
smallest change and the easiest to get wrong quietly.

What is built instead splits the question in two, because the two tenses have different shapes.
`binding_l1` stays exactly as it was, unbucketed, one row per port, answering the present tense; every
search already written against it is unaffected. `binding_l1_history` holds the intervals that row has
overwritten -- and only those -- bucketed at a day. In an estate where nobody has touched an optic it is
empty, and it grows with the number of changes rather than with the number of ports. A walk consults it
first and falls back to the current row on a miss, which is correct by construction: a port with nothing
superseded is described for all time by the row the current lookup holds.
{py:meth}`~morpheus.utils.binding_table.BindingTable.superseded` is the split, and it drops each key's
latest binding under the same total order `resolve` breaks ties with, so what it keeps is exactly what a
current-state refresh overwrote.

Two things fell out of building it. The width had to be a day for a reason better than frugality:
expanding a months-long interval at layer 2's five minutes runs past `max_buckets_per_binding` before the
optic is five weeks old, so the width follows the length of the intervals rather than their importance.
And the current-state refresh had the wrong row all along. `outputlookup append=t key_field=_key`
overwrites a document each time it writes one, so the surviving row is whichever the search emitted last,
and event results arrive newest first -- which left the *oldest* optic in a lookup whose entire claim is
to hold the newest. The refresh now sorts ascending on `bind_start` before writing. That defect was
invisible while the only thing reading the lookup was prose.

The cost of the approximation is the usual one and is stated rather than hidden: an event inside the day
where a change happened resolves to the interval that came first. That is the same shape as layer 2's
bucketing error, bounded by the bucket width, where the unbucketed lookup's error was bounded by nothing
at all.

**What retention, lawful basis and minimization apply to the behavioral history this design accumulates.
Still open, and narrower than it was.** The legal half stays where it was: which fields are personal data
in a given jurisdiction, on what basis they may be held, and for how long, are questions for the deploying
organization and its counsel, and a pipeline that answered them would be answering them wrong. Nothing
below is legal advice and none of it sets a retention period.

What has changed is that the design no longer makes those questions unanswerable. An organization that
decided to minimize previously had nothing to decide with: nobody could say what personal data this fork
produced without reading every stage, there was no mechanism to send less, and so "minimize" could only
ever be written down as an intention. Three things now exist.

**An inventory** ({py:mod}`~morpheus.utils.personal_data`), derived from the code and checked against it.
Every column a composed pipeline's golden file holds is classified by what it says about a person on its own:
whether it *identifies* them, *addresses* their device, *locates* them, *profiles* their behaviour, or is
a *pseudonym* that re-identifies against the binding tables -- or none of those, in which case it is about
a network element or the pipeline. A new feature column fails a test until somebody has decided which.
That test is the point of it: an inventory nobody checks reads as authoritative and is a snapshot of
whichever day it was written.

The counts are worth stating plainly, because they are not what an estate expects. Of the columns this
fork emits, seventeen identify a person or an account, twenty-eight are addresses, nineteen locate, twenty-four are
pseudonyms -- and two hundred and seventy-three are profile, two hundred and sixty-six of them behavioural; the other
seven are the organisational columns the TC-0 context store and its join carry. **The largest category by far
is the one the design manufactures rather than collects.** An estate reviewing this will think about the
authentication logs it ingested; most of what it ends up holding about a person is derived here, from those
logs, and did not exist before the pipeline ran.

**A mechanism** ({py:class}`~morpheus.stages.lineage.minimization_stage.MinimizationStage`), placed beside
the wire stage at the end of a segment, which drops or pseudonymizes by column or by category. Three things
in it are decisions rather than details, and each is asserted rather than described. The pseudonym is a
keyed HMAC and the key has no default, because a bare digest of a principal is recovered from the estate's
own directory. It is stable, because every stateful stage keys per-entity history on an identifier and an
unstable pseudonym would split one person's history into as many people as there were runs -- and stability
is exactly what keeps this pseudonymization rather than anonymization. And it refuses to pseudonymize a
column whose domain is fixed by its own definition: there are twenty-four hours and about two hundred and
fifty country codes, and whoever holds the output can count how often each digest appears and read the
mapping off the frequencies, which no key prevents.

**A statement of what each index holds**, in the app's `indexes.conf` beside the retention it sets, in the
same categories. Retention was already there; what was missing was any way to know what the number applied
to.

Two limits, both asserted against the estate pipeline rather than left as caveats.

**Minimizing one layer of a design whose purpose is to join layers is a control against casual reading and
not anonymization.** Take a layer 5 record with every name for the principal digested and the desk port
digested with them; follow its `lineage_id` into the chain it was sealed into; read the plaintext 802.1X
identity and port off the layer 2 record it reaches; look that identity up in the directory the estate
supplies. The principal comes back, at the desk they were sitting at. Nothing in that is an attack -- it is
the identifier ladder being used for exactly what Part 2 built it for, by somebody holding the same two
indexes as everybody else. The binding tables exist to re-identify and they will keep doing so.

**The mechanism's safety net catches copies of a value, not second names for a person.** A layer 5 record
carries the principal's own string three times, under `user_principal`, `entity_key` and `chain_anchor`,
and digesting one of the three is refused with the other two named. It cannot refuse what it cannot see: the
802.1X identity the directory resolved is a different string for the same person, and no comparison of
values will ever say so. A policy is written from the inventory; the check is what catches whatever writing
it from the inventory still missed.

None of this is a lawful basis, a retention period, or a decision that the data may be held. It is the
material that makes those decisions possible to take, and to audit afterwards.

### Sequencing recommendation

Do not build all seven layers at once. The dependency structure and the value distribution both argue for
this order:

1. **Layers 5 and 7 first.** The upstream `morpheus_dfp` was written for them, though Part 0's Pass 4 rejects its stages, the entity (user) is unambiguous, the
   cardinality is tractable, and these two layers produce most of the standalone detection value. Ship
   R-B-L5-001, R-P-L5-006 and R-B-L7-002; all three ship, R-B-L5-001 over a learned model per principal.
2. **The lineage substrate second**, connecting those two layers only. Prove the `event_uid` and
   `lineage_id` construction, the Splunk edge index, and the chain query on a two-layer chain before
   scaling it to seven. R-C-004 is the target.
3. **Layers 3 and 4 third.** Highest volume, so it benefits most from the operational lessons of steps 1
   and 2. `community_id` from day one. The upstream [`abp_pcap_detection`](https://github.com/nv-morpheus/Morpheus/blob/c6a3b56d/examples/abp_pcap_detection) example was the template.
4. **Layer 6 fourth.** Small, high-signal, and cheap once layers 3 and 4 exist, since it rides the same
   collection points. R-B-L6-001 is one of the best rules in the set relative to its cost.
5. **Layers 1 and 2 last.** Highest collection effort, lowest standalone detection value, but they
   complete the ladder and enable R-C-003 and R-C-005, which are not expressible any other way; R-C-005 ships
   on the layer 2 bindings, and R-C-003 on the port's own history of vendors and the estate's management
   prefixes.

Apply the D1 and D2 determinism controls from the start. Retrofitting determinism onto a running
detection pipeline means re-tuning every threshold, because the scores will move.

---

## Appendix: Verification history

What follows is the record behind the status table in the [Summary](#summary): every GPU conformance run, every
Splunk validation run, the model reproducibility checks, and the defects each of them found. It is kept in full
because several runs reported a pass while measuring less than they claimed, and how each was caught is part of
the evidence.

**What is verified versus designed.** This document was written before any of it was built, and the
boundary has moved since. What now runs: the lineage substrate (identifiers, Community ID, binding
resolution, window sealing), feature stages for every telemetry class from TC-0 to TC-7, the layer 5
scoring path with a learned model per principal in the model's slot, a host feature frame scored by a
learned model per peer group, control 8's total order, and control 13's seven
checks over thirteen composed corpora, which have run in CPU mode in the fork's own CI since 2026-10-03, now on
every pull request and every push to `main`, except from 2026-10-12 to 2026-10-24, when Actions was switched off
for the repository -- and in GPU mode on one card, where the twelve that existed then
matched their golden files on 2026-10-04 and again on 2026-10-09, with cross-mode parity over all twelve; on
2026-11-19 all thirteen, the host segment's included, matched on the card at the tree of pull request #135, and all
thirteen did again on 2026-12-30, on 2026-12-31 and on 2027-01-01.
That is sixty-five stages and fifty-eight supporting
modules, covered by 3,611 distinct tests, itemized in
[Part 6](#provided). Sixty-four of the sixty-five rules Part 3 specifies ship as saved searches, five of
them chained. The Community ID implementation was checked against the reference implementation
against the six published reference vectors, and the Splunk app was validated three ways, the strongest being a
functional
pass against seeded telemetry on a live Splunk Enterprise 10.2 instance
([how](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/README.md#how-this-app-was-validated)); that pass covered
the seven searches then present. On 2026-10-05 all forty-eight ran on Splunk 10.2.8 over the pipeline's own
sample events: forty-six returned what the written expectation said, and the two that did not found a defect in
the wire format rather than in a search -- null fields sent as `null`, which Splunk compared as values -- now
repaired. On 2026-10-09 the run over the repaired events returned what was written for all forty-eight, and on
2026-10-10 a run over step 9's events returned what was then written for all fifty-two, a run later that day
over step 10's returned what was then written for all sixty-two, and a run that night over step 11's
returned what was then written for all sixty-six. On 2026-10-15 a run over step 12's returned what was then written
for all seventy-two, on 2026-10-16 a run over step 13's returned what was then written for all seventy-five, and on
2026-10-17 a run over step 15's returned what was then written for all seventy-eight, on 2026-10-22 a run over
the events the host segment's sourcetype added returned what was then written for all eighty, on 2026-10-23 a run
over the events the daily drift over the TLS and DNS columns added returned what was then written for all eighty-two,
on 2026-10-26 a run over the events the desk spoof and the network inventory added returned what was then written for
all eighty-three, on 2026-10-28 a run over the events the HTTP and process trajectories added returned what was then
written for all eighty-five, on 2026-10-31 a run over the events plan section 3.7 regenerated returned what was then
written for all eighty-six, every risk record carrying its rule's `thresholds_hash`, on 2026-11-01 a run over the
events plan section 4.1 regenerated returned what was then written for all eighty-seven, on 2026-11-08 a run over
the events plan section 4.7a regenerated returned what was then written for all eighty-seven, a run that day over
the events plan section 4.7b regenerated returned what was then written for all eighty-seven, and a run that evening
over the events plan section 4.7c regenerated returned what was then written for all eighty-seven. No search head has
run the events the direction cases added since, nor the two searches that read them. [The retrospective](./12_behavioral_analytics_retrospective.md)
scores what all of that adds up to for each class of entity on a network, and lists what it does not.

What remains design rather than a running system: one of the sixty-five rules as a detection (R-B-L4-001, whose
booster scores every flow but which no saved search reads, because it scores every flow in the corpus above its
threshold), the
hysteresis half of control 9 (its suppression half ships on every detection), controls 10 and 11 as code, sharding in the layers other than 5, and clock
correction: `clock_source` and `clock_offset_ms` are carried and checked, and a record too far out is quarantined, but
nothing subtracts the offset. Layer 5
is the case to state precisely: **each principal has a learned model of their own, hosts share one per peer group, and no other entity has a learned baseline.**
`mean_abs_z` and `max_abs_z` are produced by
{py:class}`~morpheus.stages.telemetry.tc5_score_stage.TC5ScoreStage` from a per-principal
`morpheus.models.dfencoder` autoencoder, trained once on the session corpus's fortnight of ordinary habits and
committed as plain numbers under `examples/layer5_model/models/`; CI scores them with a NumPy forward pass,
since it has no Torch, and the manifest pins each principal to a digest of their model's numbers and declares
where training ended, so the fortnight's rows are never scored by the models fitted to them. A joiner with no
fortnight is scored against a population fallback fitted on the same fortnight, and says so on every row.
R-B-L5-001 and R-B-L5-002 read only rows a principal's own model scored, and return their first rows: the
afternoon one account is used from Amsterdam, and the week's other planted departures. The drift trajectory
that is this document's flagship predictive claim is built and tested --
{py:class}`~morpheus.stages.telemetry.tc5_drift_stage.TC5DriftStage` reports the velocity, the
acceleration, the length of the rising run and its total rise in the principal's own standard deviations
-- against those learned scores. The scores are not calibrated, which is the first thing the model rules
taught: a feature the fortnight never varied scores any change in the thousands. Hosts have one per peer group since step 8's second half, and R-P-L3-009 reads its daily trajectory. Given no score column at all it carries a null in every drift column and says so once in the log.
Everything else at this layer is built: the session assembly and the six feature stages run under
control 13's seven checks against a week-long corpus, the five deterministic rules and R-B-L5-005's
per-principal session-duration baseline ship as saved searches with their predicates asserted against that
corpus, and `morpheus:score:l5` is a produced sourcetype.
Controls 1, 2, 4 and 12 ship as code, and the learned models are scored under them. Control 9 is a partial exception, since `determinism.quantize_value` ships but
the hysteresis half of it does not. Control 3 has now been measured, on the one machine with a card:
`examples/layer5_model/run_model.py` sets `CUBLAS_WORKSPACE_CONFIG` before Torch is imported, enables
`torch.use_deterministic_algorithms`, trains a per-principal autoencoder on the layer 5 corpus and checks
the double run and the batch sweep, and then runs the composed pipeline with those models in the scoring
slot. On 2026-12-31 at 20:49 UTC, with `torch==2.14.1+cu126` on an RTX 5000 Ada, **all four checks
passed**: the double run was identical and the scores agreed across batch sizes 1, 8 and 64 for all six
principals, within 1e-5 of their size, and the composed pipeline returned the same 155 scores twice and
again under the batch-split sweep. The pipeline scores the week after the training fortnight, so its
`pipeline_mean_abs_z_max` of 5691.5504 is an uncalibrated out-of-sample score, as the layer 5 model's README
explains. The batch check compares unrounded scores because the GPU picks its matrix kernels by batch shape: the
scores moved by at most 2.0e-6 of themselves. The run before it, on 2026-11-20 at 15:57 UTC with
`torch==2.4.0+cu124`, trained six models with the same weight digests; an earlier attempt that day failed only
because one score sat on a rounding boundary. The run before that, on 2026-10-03 at 23:53 UTC, passed on five
principals with 105 scored rows and a `pipeline_mean_abs_z_max` of 2.3823, repeating the first passing run of
2026-09-19. Had any of them failed, R-P-L5-006 -- a rule about a score rising by fractions of a standard
deviation -- would have been measuring the model's own jitter rather than a principal's behaviour, and every
threshold tuned against those scores would have been tuned against noise. The fourth check did fail on its first
run, and that is written up where the adapter is described.

What that establishes is reproducibility of the scoring path and nothing more. A fortnight of six principals
is far too little data to train an autoencoder that detects anything, nothing in this document claims it
does, and the artifact says so in a field of its own so the caveat travels with the numbers. What the
pipeline publishes as `mean_abs_z` in its golden is the committed models' score, computed on the CPU by a NumPy
forward pass; the fourth check measures the same slot with the upstream class on a card. On a machine
without Torch or without a card the runner exits non-zero and writes a failed verdict rather than
reporting on a model it never trained, and both refusals are tested by shadowing Torch with a stub rather
than by depending on its absence -- which is a distinction that cost a passing test the moment Torch was
installed. Thresholds are placeholders unless marked otherwise.

One caveat cuts across everything shipped: GPU execution mode has been measured on one machine and
nowhere else. On 2026-09-05 the 203 `gpu_mode` variants ran for the first time, on an NVIDIA RTX 5000 Ada
Generation Laptop GPU (compute capability 8.9, driver 596.58) under WSL2, giving 226 passed, 2 failed, 55
skipped. Both failures are upstream Morpheus tests rather than anything added here. The suite was re-run
on 2026-09-06 with the parity repairs described below in place, giving 231 passed, 2 failed, 55 skipped --
the same two upstream failures, and five more passes for the guards those repairs added.

Later on 2026-09-06, at 17:32 UTC, `ci/scripts/gpu_conformance.sh` ran on that same card and wrote the
artifact it exists to produce. It then took four repairs to that runner before an artifact could be
believed, and each of the four is recorded below, because each produced a verdict that read `passed`
while measuring less than it claimed. A fifth, found in October, misreported where a failing run had died
rather than passing one that had failed, and it is recorded with the run that found it.

**The run that stands is 2027-01-01 at 01:39 UTC**, on the same card under driver 597.34, at commit `da56e561`, the
merge of pull request #194: the marked tier 1,061 collected and 1,061 passed; the tier carrying no mode marker 4,611
collected, 4,609 passed and 2 skipped. The C++ tier passed 57 of 57, and the wider upstream suite passed 951 and
skipped 7. Nothing failed, both pytest tiers exited cleanly, and both counts reconcile exactly against what pytest
collected. It is the first committed run with PyTorch 2.14.1, which pull request #192 moved from 2.4.0, and with the
package versions #194 raised. Importing Torch first loaded the system's C++ library, which is older than Morpheus
needs, so the environment's was put first by hand with `LD_PRELOAD`. Pull request #195 makes the containers do that
themselves, and no run has used an image built since.

**The run that stood before it, 2026-12-31 at 16:12 UTC**, was on the same card and driver, at commit `d41c008a`, the
merge of pull request #188: the marked tier 1,061 collected and 1,061 passed; the tier carrying no mode marker 4,602
collected, 4,600 passed and 2 skipped. The C++ tier passed 57 of 57, and the wider upstream suite passed 951 and
skipped 7. Nothing failed, both pytest tiers exited cleanly, and both counts reconcile exactly against what pytest
collected. The flow stitching, traffic direction and connection joins of #188 passed on a card for the first time.

**The run before that, 2026-12-30 at 22:53 UTC**, was on the same card and driver, at commit `dde930e2`:
the marked tier 1,031 collected and 1,031 passed; the tier carrying no mode marker 4,402 collected, 4,401 passed and
1 skipped. The C++ tier passed 57 of 57, and the wider upstream suite passed 921 and skipped 7. Nothing failed, both
pytest tiers exited cleanly, and both counts reconcile exactly against what pytest collected. `AgenticHuntStage` and
the event clock's recovery from an unset first row and from a long silence passed on a card for the first time. An
earlier attempt that day is not committed. Every GPU and C++ test passed in it, and two unmarked tests failed because
the checkout still had a folder of build leftovers from a package since removed; pull request #185 has them ask git
and not the disk.

**The run before that, 2026-11-19 at 20:51 UTC**, was on the same card under driver 596.71, at commit
`98a46b2a`, the tree of pull request #135: the marked tier 1,018 collected and 1,018 passed; the tier carrying
no mode marker 3,332 collected, 3,331 passed and 1 skipped. Nothing failed, both tiers exited cleanly, and both
counts reconcile exactly against what pytest collected. Two tiers ran on a card for the first time. The C++ tier,
built from the fork's sources for compute capability 8.9, passed 57 of 57, 33 of them tests that need a device.
The wider upstream suite, run with its Git LFS fixtures fetched, passed 918 and skipped 7. It was the first device
run since 2026-10-09, so all thirteen composed pipelines, the host segment's among them, matched their golden files
in GPU mode. Two earlier attempts that day are not committed. The first ran in the September container image,
which lacked the `xgboost` and `onnxruntime` that the two scoring stages need. The second, with them installed,
failed 17 tests: every second run, in one process, of the transport, application, campaign and presentation
pipelines. Those four build their estate context with a CPU pipeline of their own, which switched the
process-wide C++ mode off under a configuration already frozen for the GPU, and the CPU tiers could not see it
because CPU mode wants the switch off anyway. Pull request #135 fixed it, and this run is that tree.

**Before those, the run of 2026-10-09 at 22:17 UTC**, was on the same card under driver 596.71, over tiers
that are total: the marked tier 760 collected and 760 passed; the tier carrying no mode marker 1,971
collected, 1,970 passed and 1 skipped. Nothing failed in either, both exited cleanly, and both counts
reconcile exactly against what pytest collected. The skip is the test for a sourcetype nothing produces,
which has no cases left because every sourcetype now has one; the six skips of the September verdict were
all of that kind. It ran on step 6's tree, so the four golden files that gained `resolution_methods`, and the
resolver code that writes the column, matched on a card for the first time; the run at 15:20 UTC that morning,
759 and 1,959 collected, was the same check before them, and passed the same way.

The run of 2026-10-04 at 03:56 UTC was the first in which every composed pipeline this fork has took
part: all twelve, eight of them on a card for the first time, 750 and 1,925 collected, and it passed the
same way. Each of the twelve golden checks ran in GPU mode and matched the golden the CPU path generated,
through the canonical rendering with floats quantized to four places, so the cross-mode question is
answered for every corpus. `test_gpu_parity.py` compared three corpora on that run; it was then
parametrized over all twelve, and the nine variants that added passed on the card at 15:20 UTC on
2026-10-09 and again at 22:17 UTC that day. The estate harness was the one that mattered most in September, when it first ran on a card: a
chain is a Merkle root over its members in order, the estate seals five classes together over their
union, and the ordering and hashing of that union is exactly the arithmetic this project has seen diverge
between host and device before.

The counts reconcile rather than being taken on trust. On that day the same two tiers collected 760 and 1,961 on
a machine with no card -- the marked tier identical to the device, the unmarked one exactly ten short of it,
the offset every run so far has shown. A tier that differed by some other number would mean a file had
fallen out of a list, which is the defect two of the repairs below were for.

That was all forty-six stages then shipped and all twelve composed pipelines, control 13's checks, the stage parameter
liveness registry, the first-detection corpus and the Splunk validation package, in GPU mode. What a
device run does not reach, in these harnesses as before, is the assertions marked `cpu_mode`. The estate's
include the ladder itself and both its negative controls, and they are CPU statements by
construction rather than by omission. What it is not is a measurement of the model. The conformance tiers
score through stubs, deliberately, so that they need no card-trained weights to run; the autoencoder
behind the adapter is what `run_model.py` measures, and that verdict is separate.

It took two failed runs to reach, and both failures were the parity defect described below, recurring.
The first, on 2026-10-03 at 23:52 UTC, had 21 of 750 tests fail and 8 raise errors: `TC3ReachStage` iterated a cuDF
series, which a device series refuses; eight of the new corpora collected with a plain `to_pandas`, so
their integer columns widened to float in the concatenation; and `sort_for_cumulative_features` crossed to
the host the same way. It also exposed a fifth runner defect, a parser that read on past pytest's progress
lines into its failure report and named a test as where a finished run had died; the parser now stops at
the first section header. The second, on 2026-10-04 after those repairs, failed three golden checks, and
there the device was right and the golden wrong: the repair had used the library's host-frame helper,
which leaves a host frame alone, so the CPU path still widened sixteen columns across three golden files --
`404.0` where the device wrote `404`. The collectors now apply the integer rule in both modes, which is
the rule this guide already states below, and every cell that changed in the regenerated golden files is a
numerically equal integer.

The verdict it supersedes, 2026-09-20 at 12:23 UTC, was 455 of 455 and 935 of 941 over the twenty-six
stages and four composed pipelines (lineage, telemetry, session, estate) that existed then, and it first
carried `torch==2.4.0+cu124` beside the RAPIDS stack, which answered a question the earlier ones could not:
the two coexist in one process, and adding Torch does not disturb cuDF.

Both repairs are worth recording, because both produced an artifact that said "passed" while measuring
less than it claimed. The runner selected from a list that was not total: two files were outside it from
the start and the five TC-5 stage files joined them, so the layer 5 work went unmeasured while the
verdict read clean. Then the counter read streamed output with a pattern that stopped at the first
space, so fifteen tests whose parametrized identifiers contain one ran, passed, went uncounted, and the
last of them was named as where the run had died. The tiers are now kept total by a test that identifies
this fork's files by their copyright header, and the counts are reconciled against what pytest
collected, so a total that does not add up is a failed verdict rather than a quiet one. A better pattern
was not the repair; the reconciliation is, because a counter that can silently drop a test is
untrustworthy however carefully its pattern is written.

A third narrowing surfaced afterwards, with the same shape and one further lesson. The marked tier named
the whole `tests/morpheus/determinism` directory, which reads as complete and is not: `-m gpu_mode`
selects the 29 tests in the five files carrying a mode marker, and the other six files carry none, so
320 of that directory's 349 tests were deselected on every GPU run this repository has rendered a
verdict from, the 353 above included. The totality test could not have caught it, because it exempted
the directory from the marker check on the grounds that a directory has no markers to check -- excusing
the one entry that most needed checking. Directory entries are gone, every entry is a file, nothing is
exempt, and that change alone grew the tier carrying no mode marker from 508 tests to 890. What the 353 covered it still
covers, control 13 included; what it never covered now runs. The general form is worth stating once: an
entry that cannot be checked is not a covered entry, and the check that excuses what it cannot inspect
is the check that will go stale.

The fourth defect was in the counting rather than the selection, and it is the one that best argues for
the reconciliation. The first run over total tiers parsed zero of 379: pytest puts a test's outcome on
the line after its identifier when the identifier does not fit the terminal, and every identifier in the
marked tier carries a `[gpu_mode]` suffix, so on a narrow terminal all of them wrapped. Fixing that, the
same run parsed 378 of 379 -- while pytest's own summary said 379 passed. Three of those tests spawn
subprocesses, and a subprocess's pytest output lands in the parent's log. Two names were therefore counted
twice while the three tests they displaced went unattributed. An off-by-one is what it looked like; two
independent errors of opposite sign is what it was.

Adding up the streamed lines had been the default for three revisions and was the wrong one. It is what a
run that *died* needs, and a crashed run is the only case it was ever needed for: a run that finishes has
already been counted, by pytest, in a line it prints for the purpose. That tally is the authority now and
the line-by-line reading is the fallback. Trusting it does not weaken the check, because the tally is
authoritative about what pytest ran and not about what it was asked to run -- the gap between those two
being the entire thing under watch. It is still reconciled against the collected list, and the artifact
now names what went unaccounted rather than only counting it.

The wider upstream tier skipped itself in that run, because the checkout's `tests/tests_data` fixtures were
unfetched Git LFS pointers; it ran on 2026-11-19. Nothing in that run is a claim about the upstream suite on a GPU, and the limit
none of it moves is the one worth repeating: one card, and the GPU tiers are not CI. The other limit that used to sit
here -- that per-stage runs say nothing about the determinism controls -- has since been closed, and how
is the subject of the next few paragraphs.

That second limit is the more interesting one. Those 203 variants are per-stage unit tests, and a stage
computing correctly on a device frame is not the same claim as fourteen of them in a row reaching the
answer the golden records -- which is what control 13 asserts. Both harnesses built for CPU and nothing else, so the six
checks had never seen a GPU and no per-stage run could change that. They now build for either mode, and
`test_gpu_parity.py` runs the same corpus through the same composed pipelines in GPU mode and compares
against the same golden, byte for byte for the telemetry side.

It failed on the first run, which is the point of having written it. The composed telemetry pipeline
produced `arp_count_in_window = 3.0` where the CPU golden holds `3`, while every one of the 203 per-stage
variants passed. Nothing raised, and no stage was at fault: cuDF's `to_pandas` cannot represent a gap
inside an integer column, so it widens the column to float64 and writes NaN. Every windowed count in this
fork is null on the rows belonging to other telemetry classes, so the widening reaches most of the
integer columns rather than an unlucky few.

The conversion is not where it happens, which is what made a first repair miss entirely. A telemetry
class's frame carries only its own columns, so collecting the classes means filling this one with gaps
for every other class's rows, and what pandas fills with depends on the type it starts from.
`assign_nullable_int_column` gives the CPU path an `Int64` that admits a gap, and it survives the fill.
`to_pandas` gives a plain integer type whenever that particular frame has no gaps of its own, and such a
column cannot hold one, so the fill widens it to float64 and every count in it grows a decimal point.

The repair is therefore not a better conversion; it is refusing to let the concatenation choose. Integer
columns are carried in a type that admits a gap, in both execution modes, before anything is joined -- which is what the
CPU path already did by accident of `assign_nullable_int_column`, and what the GPU path now does
deliberately. Columns of every other kind are untouched, and a negative control asserts that an optical
power reading of `3.0` stays a float. Applying it in both modes rather than only in GPU mode is the
point: a rule one mode follows and the other does not is the defect restated.

That fixed one column and left seven: `auth_attempts`, `link_flaps`, `link_flaps_in_window`, and the four
interface counter deltas. The fill was not widening them, because they were float64 before the fill ever
saw them. `WindowSealStage` does its buffering on the host -- it converts each batch, holds fragments per
window, concatenates them when a window seals, and converts the result back -- and a device integer column
holding a gap cannot make the outbound leg as an integer. It returned to the device as a float, and what
reached the collection was already lost.

What identified it was a column that was fine. `arp_count_in_window` and `link_flaps_in_window` are
written by the same helper on the same line shape, so what separates them cannot be the assignment; the
ARP denominator simply has a value on every row, and an integer column with no gaps survives the
conversion intact. The confirming detail was the binding class, the one telemetry class that skips
sealing: its own gap-bearing integer columns, `bind_end` and `bind_gap_ns`, are the only ones the parity
check never flagged. The sealer names the host type that admits a gap on the way across, so the frame
returns to the device holding the type it left with, and the host path -- which never lost the type -- is
left alone rather than coerced to meet it.

It changes the CPU rendering too, and for the better. Fourteen columns lost a trailing `.0` in the
golden -- `event_time`, `window_id`, `collector_seq`, `uptime`, the interface counters -- and every
change in the regenerated file is that and nothing else. An event time was never a decimal. The lineage
pipeline agreed across modes throughout and was never affected.

**The obvious repair is wrong, and that is worth writing down because the reasoning for it is sound.**
Asking the conversion for types that can hold a gap looks like the fix: it yields pandas `Int64`,
`Float64` and `boolean`, which is what the CPU path produces natively, so the two modes ought to agree by
construction. It was tried and measured on the same GPU, and it turned three failures into nine. The
request does not only affect integer columns; it changes how every gap returns to the host, so object
columns begin yielding `pandas.NA` where they yielded `None`, and every piece of stage code testing
`value is None` stops recognising a missing value. The failures spread across the ARP, auth,
binding-resolver and lineage-stamp stages, all of them null-handling tests. A conversion more correct in
isolation was less correct for the code that reads it.

On 2026-09-06, on the same laptop GPU, both composed pipelines ran in GPU mode against the same corpus and
matched the same golden records. That settled the golden check, and the rest of control 13 followed it
across. Check 1 is a property of the corpus builder and has no execution mode; checks 2 through 6 -- the
double run, the cross-restart, the golden, the batch-split sweep, and the permutation check with its
negative control -- now run against both composed pipelines in either mode. Fifteen GPU variants where
there had been two, all passing.

Two of them were worth being nervous about, and neither broke. The cross-restart check is the only one
that cannot share a process with the test that asks for it, since a fresh interpreter is the whole point,
so the mode has to travel on the driver's command line and four more CUDA contexts get built from
nothing. And the `CompareDataFrameStage` form of the golden check feeds a host golden to a stage that
does its own conversion back to the host -- the conversion behind both defects above, on a path neither
repair touches.

Control 13 is therefore verified in both execution modes. It remains one card, and the GPU half is not CI.

Reproducing it requires `NUMBA_CUDA_USE_NVIDIA_BINDING=1` under WSL2. Without that variable, Numba's
default driver bindings read back an invalid CUDA context from the WSL driver shim: `cuCtxGetDevice`
returns a garbage device number, and the run dies with `CUDA_ERROR_INVALID_CONTEXT` or a segmentation
fault inside `libcuda`. Every `column_assign` helper and every stage was verified to work in isolation
before that cause was found, so the symptom presents as a defect in this code and is not one.
