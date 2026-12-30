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

# Examples
Most examples run on the CPU from a clone, with the environment described in
[Getting Started with This Fork on a CPU](./fork_getting_started.md). The exceptions, and the files three of them read
from Git LFS, are listed in the
[examples' own README](https://github.com/kj299/Morpheus/blob/main/examples/README.md).

* [Behavioral analytics segment runners](https://github.com/kj299/Morpheus/blob/main/examples/behavioral_analytics/README.md) - One runner per segment, from collector files to the records a SIEM receives
* [Splunk Lineage App for Morpheus Behavioral Analytics](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/README.md) - The installable Splunk app that implements the SIEM half of the design
* [Layer 5 models](https://github.com/kj299/Morpheus/blob/main/examples/layer5_model/README.md) - Training and scoring the per-principal and per-peer-group models the layer 5 rules read
* [Clock skew tolerance](https://github.com/kj299/Morpheus/blob/main/examples/clock_skew/README.md) - How much clock skew each detection tolerates, measured rule by rule
* [Agentic AI hunting](https://github.com/kj299/Morpheus/blob/main/examples/agentic_ai_hunting/README.md) - Hunts, Claude Code skills, an MCP server and SIEM queries for malicious behavior by and through AI agents
* [Upstream reuse](https://github.com/kj299/Morpheus/blob/main/examples/upstream_reuse/README.md) - Which upstream digital fingerprinting pieces the fork reuses, measured
* [Simple Python stage](https://github.com/kj299/Morpheus/blob/main/examples/developer_guide/1_simple_python_stage/README.md) - The example for developer guide 1, writing a stage
