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

# Prose Styles

`ci/scripts/fork_docs.sh` checks the prose of every tracked Markdown and reStructuredText file but `CHANGELOG.md` with Vale. The rules it applies are in `styles`:

| Directory | What it is | Release | Commit |
|---|---|---|---|
| `styles/Microsoft` | [vale-cli/Microsoft](https://github.com/vale-cli/Microsoft), MIT | v0.16.0 | `85090e8e628b4a9a4f74bab07303837af52cd155` |
| `styles/write-good` | [vale-cli/write-good](https://github.com/vale-cli/write-good), MIT | v0.5.2 | `a3c1d6bed09b051960073bccb0c822270a8393ed` |
| `styles/config` | The project's own vocabulary | | |

The first two are copies of the directory of the same name in each release, with the `LICENSE` file from the root of
its repository beside the rules. Nothing in them is edited here: a rule's level is changed in `.vale.ini`.

They are committed so that a check gives the same answer until someone changes it. `vale sync` downloads the newest
release on every run, so a release could fail a pull request that had nothing to do with it, and a failed download
did fail one run.

To move to a newer release, replace the directory with the one from the release's tag, copy the `LICENSE` file, change
the table, and run `ci/scripts/fork_docs.sh`. Do not run `vale sync`: with no `Packages` line in `.vale.ini` it has
nothing to download.

The `write-good` release asks for Vale 3.28.1 or newer in its `meta.json`, and the locked environment has 3.26.0. On
the test documents of that release, 3.26.0 reports exactly what 3.33.2 does.
