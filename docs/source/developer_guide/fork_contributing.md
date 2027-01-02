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

# Contributing to This Fork

This page covers how to make a change to this fork and get it through the fork's CI. It applies to the fork's own
work: the lineage and telemetry stages, the pipelines built from them, the Splunk app and their tests and
documentation. For upstream Morpheus's contribution process, building from source and licensing, see
[Contributing to Morpheus](./contributing.md); the licensing and attribution rules there apply here too.

## Before you start

Set up the CPU environment as [Getting Started with This Fork on a CPU](../fork_getting_started.md) describes. You
do not need a GPU, or a compiler unless you change the C++ core (see [C++](#c)): apart from how the C++ build downloads its CMake files, the fork adds only Python.

Remember the overlay. The tests import the installed package, not the repository's sources, so after every edit
under `python/morpheus/morpheus` run:

```bash
python ci/scripts/cpu_env/overlay_fork_sources.py "${MORPHEUS_ROOT}"
```

A test that seems not to see your change usually means this step was skipped.

## The workflow

1. Create a branch from `main`, the base branch (named `branch-25.10` until 2026-12). Nobody pushes to `main`
   directly: every change reaches it through a pull request whose three CI checks (CPU tiers, Docs and lint, C++ build
   and tests) have passed.
2. Make the change, with its tests and documentation in the same pull request.
3. Run `python ci/scripts/sync_counts.py`, which rewrites the test, file and verdict counts the documents quote, then
   run the checks below.
4. Open a pull request against `main`, as a draft until it is ready. CI runs on the pull request and again on
   `main` after the merge; a pushed branch with no pull request runs nothing.
5. After the merge GitHub deletes the branch. Start the next change from a fresh `main`, on a new branch or the same
   name recreated, never on top of the merged one.

If `main` moves while a pull request is open, merge `main` into the branch. Where the two sides conflict only on a
count, take either side and run `python ci/scripts/sync_counts.py` again rather than recounting by hand.

Keep a pull request to one subject. A change that regenerates recorded outputs is easier to review when the source
change and the regenerated files are separate commits.

## Checks to run before you push

CI has three checks: Docs and lint, CPU tiers, and C++ build and tests. Run the first two before every push. The
third matters only when you change the C++ core (see [C++](#c)).

### Lint, prose and the documentation build

One command runs every check of the Docs and lint job, in the job's order: the lint of the Python you changed, the
prose check of every Markdown and reStructuredText file, and the documentation build.

```bash
ci/scripts/fork_before_push.sh
```

Run it in the `morpheus-docs` environment (see [Documentation](#documentation)), with your change committed, because
the lint reads committed files. Do not run the lint alone and stop there. The prose check is a separate script, and a
change that passed the lint has failed CI on two lines of prose. The prose check is Vale with the styles under
`ci/vale/styles`. It finishes in seconds and names the file, the line and the rule.

### Formatting and lint

```bash
FILES="path/to/changed_file.py path/to/another.py"
python -m yapf -i ${FILES}
python -m isort --settings-path pyproject.toml ${FILES}
python -m pylint ${FILES}
```

CI runs the same three tools over every Python file your change adds or modifies. Its script is the first thing
`ci/scripts/fork_before_push.sh` runs, and you can run it alone while you work:

```bash
ci/scripts/fork_lint.sh
```

A formatting difference or a pylint error fails it. Lines are at most 120 characters. Every new file starts with the SPDX copyright header; copy it from a neighbouring
file.

### Tests

Run the test files for what you changed first:

```bash
export PYTHONPATH="${MORPHEUS_ROOT}/ci/scripts/cpu_env${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest tests/morpheus/stages/test_my_stage.py -p gpuless -m "not gpu_mode" -q -p no:cacheprovider
```

Then run everything CI runs. CI takes its list of test files from `ci/scripts/gpu_conformance.sh`, through
`ci/scripts/cpu_tier_legs.py`, and this runs the same files with the same options:

```bash
FILES="$(python ci/scripts/cpu_tier_legs.py files)"
mapfile -t TIERS <<< "${FILES}"
python -m pytest "${TIERS[@]}" -p gpuless -m "not gpu_mode" --run_slow -q -p no:cacheprovider
```

The full run takes about 45 minutes on one machine. CI runs the same files as several jobs beside each other, called
legs. `python ci/scripts/cpu_tier_legs.py plan` lists the legs, and `python ci/scripts/cpu_tier_legs.py files 1`
prints the files of the first.

Most of that time is one check in each of the larger harnesses, `test_batch_split_sweep`, which runs the composition
again with a batch for every row. Set `MORPHEUS_BATCH_SWEEP=short` for the run a pull request gets, with about a
sixth as many batches. Without it the tests run the full sweep, and so does CI on `main` after every merge. To
reproduce a failure that shows only there, run the test without the variable.

One test file is given to the legs in two parts, because one test of it took longer than a whole leg should. The
table `SPLIT` in `ci/scripts/cpu_tier_legs.py` names the file and that test. The test is a part by itself and every
other test of the file is the other part, so each test runs in exactly one leg, and a test you add to the file runs
with the others with nothing to edit. To reproduce a failure CI showed in one leg, run what that leg ran, which is
its files and, for a file it runs a part of, the option that names the part:

```bash
GIVEN="$(python ci/scripts/cpu_tier_legs.py arguments 1)"
mapfile -t TIERS <<< "${GIVEN}"
python -m pytest "${TIERS[@]}" -p gpuless -m "not gpu_mode" --run_slow -q -p no:cacheprovider -p tier_parts
```

`-p tier_parts` loads the plugin that reads that option, from `ci/scripts/cpu_env` like `gpuless`. It ends every run
with a line that counts the tests a marker deselected apart from the tests left to another part, which pytest's own
summary adds together.

The tests start git with no global and no system configuration, and so with no identity, whatever your machine has
set. They also start it without your account's ignore file and attributes file, which git reads even where no
configuration names them. CI's runners have none of these, and a test that passed only because its author's machine
had an identity has failed there. A test that commits or merges passes an identity itself, as
`git -c user.name=t -c user.email=t@example.com`.

## Tests that keep the repository consistent

Several tests check the repository against itself and not any one feature. They fail when a change is incomplete,
and each failure names what to update. These are the common ones:

| If you | Then also | The test that checks |
|---|---|---|
| Add, rename or remove any tracked file | Add or remove its row in `ci/artifacts/repository_audit_manifest.csv`, and update the file counts in the [repository audit](./guides/13_repository_audit.md) | `test_repository_audit.py` |
| Add a test file | List it in the right tier of `ci/scripts/gpu_conformance.sh`. CI then runs it in one of its legs with nothing more to edit | `test_gpu_conformance_targets.py` |
| Rename or remove a test file | Rename or remove its entry in `ci/artifacts/cpu_tier_seconds.json`, the seconds CI balances its legs by | `test_cpu_tier_legs.py` |
| Rename or remove a test, or its file, that `SPLIT` in `ci/scripts/cpu_tier_legs.py` names | Rename or remove it there. Until then the test runs with the rest of its file, and nothing is lost | `test_cpu_tier_legs.py` |
| Add or remove tests, stages or utility modules | Update the counts in the root `README.md` and the design guide's verification history | `test_readme_inventory.py` |
| Write a helper that already exists elsewhere | Import the existing one | `test_one_definition.py` |
| List by hand, in a test, something a directory or file already lists | Read it from the source | `test_derived_counts.py` |
| Change what a pipeline writes | Regenerate the recorded outputs (next section) | The harness for each pipeline |
| Change the CPU, docs or C++ build environment in `dependencies.yaml` | Run `ci/scripts/cpu_env/make_lock.py` and re-run the tests in the new environment. A new lock takes no build under seven days old; `--allow-new NAME` takes one that fixes a flaw | `test_cpu_lock.py` |
| Use a GitHub Action | Name it by its full commit, with the release in a comment beside it | `test_cpu_lock.py` |
| Add a workflow | Name it in the test. It may read the repository and no more, needs a time limit for each job, and may not write an expression into a script | `test_cpu_lock.py` |
| Install something in CI | Install it from a lock or a list that holds the digest of each file | `test_cpu_lock.py` |
| Start Python in a workflow or a check script | Write `python -P`, so that a file of the repository cannot stand in for a module | `test_cpu_lock.py` |
| Add a file that an agent, an editor or git acts on by itself, or anything new at the root | List it in the test, with its digest where the audit cannot read it | `test_agentic_hunt.py` |
| Need a credential's shape in a test | Write it in two parts. No tracked file may hold one | `test_agentic_hunt.py` |
| Change an input class's columns | Update `examples/behavioral_analytics/input_contracts.json`; `collector_contract.md` is generated from it | `test_input_contracts.py` |

## Regenerating recorded outputs

The pipelines are deterministic, and the tests hold them to recorded outputs byte for byte. When a change is
*meant* to alter what a pipeline writes, regenerate the recordings and review the difference: an unexpected changed
column is a defect, not noise.

The steps do not depend on one another, except that `make_fixtures.py` reads the samples `make_input_samples.py`
wrote:

```bash
# 1. The golden file of each pipeline you changed; CORPUS is the pipeline's name, such as telemetry
python tests/morpheus/determinism/run_golden.py CORPUS tests/morpheus/determinism/golden_CORPUS_expected.csv cpu

# 2. The sample events the Splunk app's validation reads
(cd examples/splunk_lineage_app/validate && python make_sample_events.py)

# 3. The input samples, then the same samples in their real feed formats
(cd examples/behavioral_analytics && python make_input_samples.py && python fixtures/make_fixtures.py)
```

Any `PYTHONHASHSEED` gives the same bytes; the tests use two. The `application` pipeline and the sample events need
the [model file stored in Git LFS](../fork_getting_started.md). If the sample events changed, the Splunk app's
recorded search-head run describes the old events;
[the validation notes](https://github.com/kj299/Morpheus/blob/main/examples/splunk_lineage_app/validate/VALIDATION.md)
explain how to run it again.

## What CI runs

The workflow is `.github/workflows/fork-cpu.yaml`. On every pull request, and on every push to `main`, it:

- fetches the model inventory's Git LFS files once, in a job the others wait for;
- installs the pinned CPU environment, overlays the sources and runs the test tiers in CPU mode, as legs that run
  beside each other with every test file in exactly one of them, or for the one file that is split, every test of
  it in exactly one of them. A pull request cuts the harnesses' corpora into fewer batches than a push to `main`
  does, which cuts them at every row;
- measures every stage's throughput against a recorded baseline and warns when a stage falls below half of it;
- states how old the GPU verdict is against your code, since CI itself has no GPU, in the check named CPU tiers,
  which passes only when every leg, the throughput job and the model's job succeeded;
- holds the Python a change adds or edits to yapf, isort and pylint's errors;
- builds this documentation and checks its prose, so a broken build fails the pull request;
- compiles the C++ core and its tests from your sources, with no GPU, and runs the C++ tests that need none.

A second workflow, `.github/workflows/advisories.yaml` (Published flaws), asks OSV once a week, and when a lock changes,
whether a locked package has a flaw nobody here has read. A failed run names it: move the package with
`ci/scripts/cpu_env/make_lock.py`, or write in `ci/scripts/cpu_env/held_advisories.json` what holds it.

The GPU path is checked by `ci/scripts/gpu_conformance.sh` on a machine with a card. You are not expected to run
it; the run summary says when the GPU verdict no longer describes the code.

## C++

The compiled core is under `python/morpheus/morpheus/_lib`, with its tests in `_lib/tests`. To build and test it as
CI does, without a GPU:

```bash
git submodule update --init external/utilities
micromamba create -n morpheus-build -f ci/scripts/cpu_env/linux-64-build.lock
micromamba activate morpheus-build
ci/scripts/fork_cpp.sh
```

The script builds into `build/fork_cpp` and prints which tests ran and which did not. Most C++ tests need a CUDA
device; without one, the tests listed as `DEVICE_FREE` in `ci/scripts/cpp_tests.py` run and the rest are compiled
and named. If you add a C++ test that needs no device, add its name to that list so CI runs it, and list its file
in `_lib/tests/CMakeLists.txt`.

## Documentation

Documentation lives under `docs/source` and in the `README.md` files beside the code. To build it as CI does:

```bash
micromamba create -n morpheus-docs -f ci/scripts/cpu_env/linux-64-docs.lock
micromamba activate morpheus-docs
python -m pip install --no-deps --require-hashes --only-binary :all: \
  -r ci/scripts/cpu_env/linux-64-docs.lock.pip.txt
python ci/scripts/cpu_env/overlay_fork_sources.py "${MORPHEUS_ROOT}"
ci/scripts/fork_docs.sh
```

Write for a reader who has not seen the code: say what something is for before how it works, define a term where
it first appears, and prefer a table to a long paragraph when comparing things.
