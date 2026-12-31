#!/usr/bin/env python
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
"""
Run one segment from collector files to SIEM-ready records, restoring its stages' memory on start.

A segment is the set of input classes one deployment unit carries -- the network segment is the flows and the DHCP
server and EDR inventory they resolve through -- and its composition is the one `morpheus.compositions` holds and
the tests hold to a golden file over its corpus in `corpora/`. This adds the two ends a deployment needs around it:

    files ──► FileSourceStage ──► (the segment's composition: LineageStamp, TotalOrder, the class stages,
                                  TC0Enrich where it applies, EnvelopeStamp, WindowSeal, DeterminismStamp)
          ──► MinimizationStage ──► SiemWireStage ──► SiemWireSinkStage ──► one file, or one Kafka topic,
                                                                            per sourcetype

and the two branches a deployment runs beside the scored stream: `PipelineHealthStage` over the sealed rows, one
record per window, collector, class and tenant, on `morpheus:health`; and, for a segment whose module names its
resolution hops in `EDGE_HOPS`, `EdgeEmitStage` over the same rows, on `morpheus:edge`, which
`join_connections.py` completes with the joins no one segment can see. Both are run exactly as
`envelope.health` and `edge_stream.emit` run them for the corpus harnesses, so what a runner writes is what the
harnesses assert.

The input is a directory holding one JSON lines file per class, named for the class, as `samples/<segment>/` does
and as `collector_contract.md` specifies. Each is read by `FileSourceStage` with JSON's own types kept, and an
integer column with a gap is held as a nullable integer, as the contract says it is.

**Restore on start.** With `--state`, the runner restores every stage that remembers from the latest checkpoint in
that directory before it reads a row. With `--not-final` it also writes a new checkpoint when it stops, keeping open
windows and bindings rather than flushing them. Without it a run is taken as the last over its data: it flushes as a
replay does and writes no checkpoint. Every scored row carries the digest of the checkpoint it resumed from as `resumed_from_state`.

**Minimization.** With `--policy`, a YAML policy (see `minimization_policy.example.yaml`) is applied by
`MinimizationStage` immediately before the wire, after every feature has been computed. The key is read from the
environment variable the policy names and never from the file.

**Execution mode.** `--execution-mode gpu` runs the composition, its two branches and the delivery in GPU mode;
the default is CPU, which is what every golden file is an artifact of. The class files are read on the host in
both.

**Context.** A composition that enriches with the estate's identity, asset or application context, or reads another
input of the estate's (the telemetry segment's router redundancy addresses), takes it as an `EstateContext` and has
no default: the runner reads it with `EstateContext.from_directory` from `--context`, or from the input directory's
`context/` subdirectory, which holds the context segment's `context_identity.jsonlines`, `context_asset.jsonlines`
and `context_application.jsonlines` and an `extras.json`. A segment run without the context its composition reads
stops before it delivers a record or writes a checkpoint, naming the files it needed, rather than writing every row
with its context empty.

The compositions live in `morpheus.compositions` and the synthetic estate their samples come from in `corpora/`;
this runner imports the compositions rather than holding a second copy that could drift.
"""

import argparse
import logging
import os
import pathlib
import sys
import typing

HERE = pathlib.Path(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = HERE.parents[1]

sys.path.insert(0, str(HERE))

L1 = "morpheus:score:l1"
L2 = "morpheus:score:l2"
L7 = "morpheus:score:l7"
LATE_SOURCETYPE = "morpheus:late"
QUARANTINE_SOURCETYPE = "morpheus:quarantine"
QUARANTINE_CLASS = "quarantine"

SEGMENTS: dict[str, dict] = {
    "telemetry": {
        "module": "telemetry",
        "sourcetypes": {
            "tc1": L1,
            "tc1_device": L1,
            "tc2_mac": L2,
            "tc2_arp": L2,
            "tc2_auth": L2,
            "tc1_binding": "binding:l1",
            "tc2_binding": "binding:l2",
            "tc0_network": "context:network",
        },
    },
    "network": {
        "module": "network", "sourcetypes": {
            "tc3": "morpheus:score:l3"
        }
    },
    "transport": {
        "module": "transport", "sourcetypes": {
            "tc4": "morpheus:score:l4"
        }
    },
    "session": {
        "module": "session",
        "sourcetypes": {
            "tc5_auth": "morpheus:score:l5", "tc5_session": "morpheus:score:l5"
        },
    },
    "presentation": {
        "module": "presentation", "sourcetypes": {
            "tc6": "morpheus:score:l6"
        }
    },
    "application": {
        "module": "application", "sourcetypes": {
            "tc7_dns": L7, "tc7_http": L7, "tc7_service": L7
        }
    },
    "saas": {
        "module": "saas", "sourcetypes": {
            "tc7_saas": L7
        }
    },
    "endpoint": {
        "module": "endpoint", "sourcetypes": {
            "tc7_endpoint": L7
        }
    },
    "context": {
        "module": "context",
        "sourcetypes": {
            "tc0_identity": "context:identity",
            "tc0_asset": "context:asset",
            "tc0_application": "context:application",
        },
    },
    "host_score": {
        "module": "host_score", "sourcetypes": {
            "host_score": "morpheus:score:host"
        }
    },
}
"""Each segment, the composition that runs it, and the sourcetype each of its classes' records go on. A row whose
window had sealed before it arrived goes on `morpheus:late` and a quarantined record on `morpheus:quarantine`,
whatever its class; a class not listed (the context segment's probes, the host segment's three feature classes,
which it frames rather than delivers) is not delivered. Every segment's health records go on `morpheus:health` and
its edges, where its module names `EDGE_HOPS`, on `morpheus:edge`."""

HEALTH_SOURCETYPE = "morpheus:health"
EDGE_SOURCETYPE = "morpheus:edge"
EDGE_CLASS = "edge"
"""The group name the edges are delivered under; an edge is a record of no telemetry class."""

CONTEXT_DIR = "context"
"""The subdirectory of a segment's input directory the runner reads its context from when `--context` is not given."""

FILE_PARSER_KWARGS = {"convert_dates": False, "dtype": False, "precise_float": True}
"""How `FileSourceStage` parses a sample: JSON's own types, no date guessing on `*_time` columns, and floats read
exactly. pandas' defaults turn an AS number sent as a string into a number and parse `event_time` as a date."""

EXECUTION_MODES = ("cpu", "gpu")
"""What `--execution-mode` takes. CPU is the default and what every golden file is an artifact of."""


def _config(execution_mode: str = "cpu"):
    """
    The configuration the composition, its two branches and the delivery run under.

    Parameters
    ----------
    execution_mode : str, default = "cpu"
        One of `EXECUTION_MODES`. The stages run their Python implementations in both.
    """
    from morpheus.compositions.corpus_pipeline import build_pipeline_config  # pylint: disable=import-outside-toplevel
    from morpheus.config import ExecutionMode  # pylint: disable=import-outside-toplevel

    if (execution_mode not in EXECUTION_MODES):
        raise ValueError(f"unknown execution mode {execution_mode!r}; one of {list(EXECUTION_MODES)}")

    return build_pipeline_config(ExecutionMode.GPU if execution_mode == "gpu" else ExecutionMode.CPU)


def read_class(path: pathlib.Path):
    """
    One class's records, read by `FileSourceStage` and typed by the class's contract.

    The read is on the host in either execution mode. `FILE_PARSER_KWARGS` are keywords of pandas' JSON parser, and
    the types the contract is written against are the ones that parser yields under them; the frames reach the
    composition as host frames in both modes, as a corpus harness's do.

    Returns
    -------
    `pandas.DataFrame`
    """
    import pandas as pd  # pylint: disable=import-outside-toplevel

    from morpheus.common import FileTypes  # pylint: disable=import-outside-toplevel
    from morpheus.pipeline import LinearPipeline  # pylint: disable=import-outside-toplevel
    from morpheus.stages.input.file_source_stage import FileSourceStage  # pylint: disable=import-outside-toplevel
    from morpheus.stages.output.in_memory_sink_stage import InMemorySinkStage  # pylint: disable=import-outside-toplevel

    config = _config()
    pipe = LinearPipeline(config)
    pipe.set_source(
        FileSourceStage(config,
                        filename=str(path),
                        file_type=FileTypes.JSON,
                        filter_null=False,
                        parser_kwargs=FILE_PARSER_KWARGS))
    sink = pipe.add_stage(InMemorySinkStage(config))
    pipe.run()

    frames = [message.copy_dataframe() for message in sink.get_messages()]
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 0 else pd.DataFrame()

    return typed(frame, path.stem)


def typed(frame, class_name: str):
    """
    A class's records as its contract types them: an integer column with a gap held as a nullable integer.

    JSON has one number type and pandas reads an integer column with a null as float, which would render `12` as
    `12.0` downstream. Applied to whatever read the records -- a file here, a Kafka topic in a deployment.
    """
    import make_input_samples  # pylint: disable=import-outside-toplevel

    types = make_input_samples.column_types(make_input_samples.contract_class(class_name))

    for column in frame.columns:
        if (types.get(column) == "integer" and frame[column].isna().any()):
            frame[column] = frame[column].astype("Int64")

    return frame


def read_inputs(input_dir: pathlib.Path) -> dict:
    """Every class file in a segment's input directory, by class name."""
    return {path.stem: read_class(path) for path in sorted(input_dir.glob("*.jsonlines"))}


def read_context(context_dir: typing.Optional[pathlib.Path]):
    """
    The estate context in `context_dir`, or an empty one when there is none to read.

    An empty context is not a default: a composition that reads a store or an extra refuses to run without it.

    Returns
    -------
    `morpheus.compositions.estate_context.EstateContext`
    """
    from morpheus.compositions.estate_context import EstateContext  # pylint: disable=import-outside-toplevel

    if (context_dir is None or not context_dir.is_dir()):
        return EstateContext()

    return EstateContext.from_directory(str(context_dir))


def takes_context(module) -> bool:
    """Whether a segment's composition enriches with estate context; the context segment builds it instead."""
    import inspect  # pylint: disable=import-outside-toplevel

    return "context" in inspect.signature(module.run_pipeline).parameters


def load_policy(path: typing.Optional[pathlib.Path]) -> typing.Optional[dict]:
    """
    A minimization policy, with its key read from the environment variable it names.

    Raises
    ------
    KeyError
        If the variable is not set: a policy with no key would pseudonymize with nothing and should not run.
    """
    if (path is None):
        return None

    import yaml  # pylint: disable=import-outside-toplevel

    with open(path, encoding="utf-8") as handle:
        policy = yaml.safe_load(handle)

    variable = policy.get("key_env", "MORPHEUS_MINIMIZATION_KEY")

    if (policy.get("pseudonymize") and variable not in os.environ):
        raise KeyError(f"the policy pseudonymizes and its key variable {variable} is not set")

    return {
        "drop": list(policy.get("drop") or []),
        "pseudonymize": list(policy.get("pseudonymize") or []),
        "key": os.environ.get(variable),
    }


def route(segment: str, result) -> list[tuple[str, str, typing.Any]]:
    """
    The composition's rows, grouped as a sink receives them: `(class, sourcetype, rows)`.

    Late rows go on `morpheus:late` and quarantined records on `morpheus:quarantine`; a class the segment does not
    deliver is left out.
    """
    sourcetypes = SEGMENTS[segment]["sourcetypes"]
    groups = []

    if (len(result) == 0):
        return groups

    for name in sorted(set(result["telemetry_class"].dropna())):
        rows = result[result["telemetry_class"] == name]

        if (name == QUARANTINE_CLASS):
            groups.append((name, QUARANTINE_SOURCETYPE, rows.dropna(axis=1, how="all")))
            continue

        if (name not in sourcetypes):
            continue

        late = (rows["is_late"].astype("boolean").fillna(False).astype(bool)
                if "is_late" in rows.columns else rows.index.to_series().map(lambda _: False))

        if (late.any()):
            groups.append((name, LATE_SOURCETYPE, rows[late]))

        if ((~late).any()):
            groups.append((name, sourcetypes[name], rows[~late]))

    return groups


def _branch(state_dir: typing.Optional[pathlib.Path], final: bool, produce: typing.Callable):
    """
    Run one branch's pipeline, restoring and checkpointing its stage in its own directory.

    A branch is checkpointed apart from the composition, and one class's health apart from another's, because a
    checkpoint matches segments by the order they ran in and a class that sealed nothing in one run would shift the
    next class's history onto it. Without a state directory the branch is a replay, as the composition is.
    """
    if (state_dir is None):
        return produce()

    from morpheus.compositions import resumable  # pylint: disable=import-outside-toplevel

    with resumable.persisted(str(state_dir), final=final):
        return produce()


def health(module,
           config,
           result,
           state_dir: typing.Optional[pathlib.Path] = None,
           final: bool = True) -> list[tuple[str, str, typing.Any]]:
    """
    The segment's `morpheus:health` groups: `envelope.health` over its sealed rows, as the corpus harness runs it.

    One `PipelineHealthStage` per class, each over that class's sealed rows in window order, with the module's
    `PERIOD_SECONDS` as the history's bucket and its `HEALTH_MIN_BUCKETS`, or the stage's default, before a baseline
    is published. Each class's history is checkpointed under `state_dir / "health" / <class>`. The records are
    delivered one class at a time, as the sink receives every other group, because a policy is applied to one class
    and `MinimizationStage` refuses a mixed frame. A module that names no period seals nothing (the context segment)
    and has no health.
    """
    from morpheus.compositions import envelope  # pylint: disable=import-outside-toplevel
    from morpheus.utils.bucket_peak import DEFAULT_MIN_BUCKETS  # pylint: disable=import-outside-toplevel

    period_seconds = getattr(module, "PERIOD_SECONDS", None)

    if (period_seconds is None or len(result) == 0 or "window_id" not in result.columns):
        return []

    min_buckets = getattr(module, "HEALTH_MIN_BUCKETS", DEFAULT_MIN_BUCKETS)
    sealed = result[result["window_id"].notna()]
    names = set(sealed["telemetry_class"].dropna()) - {QUARANTINE_CLASS}

    # A class that reached an earlier run and not this one still has a history, and on the final run an open window
    # in it to seal: its stage is restored and run over nothing, which is what flushes it.
    if (state_dir is not None and (state_dir / "health").is_dir()):
        names |= {path.name for path in (state_dir / "health").iterdir() if path.is_dir()}

    groups = []

    for name in sorted(names):
        records = _branch(
            None if state_dir is None else state_dir / "health" / name,
            final, lambda name=name: envelope.health(config, sealed, period_seconds, min_buckets, classes=[name]))

        if (len(records) > 0):
            groups.append((name, HEALTH_SOURCETYPE, records))

    return groups


def edges(module,
          config,
          result,
          state_dir: typing.Optional[pathlib.Path] = None,
          final: bool = True) -> list[tuple[str, str, typing.Any]]:
    """
    The segment's `morpheus:edge` group: `edge_stream.emit` with the module's `EDGE_HOPS`, as its `build_edges` does.

    The stage's memory is checkpointed under `state_dir / "edges"`. A module that names no hops has no edges, and the
    runner writes no edge file for it.
    """
    from morpheus.compositions import edge_stream  # pylint: disable=import-outside-toplevel

    hops = getattr(module, "EDGE_HOPS", None)

    if (hops is None or len(result) == 0 or "event_uid" not in result.columns or result["event_uid"].isna().all()):
        return []

    records = _branch(None if state_dir is None else state_dir / "edges",
                      final, lambda: edge_stream.emit(config, result, **hops))

    if (len(records) == 0):
        return []

    return [(EDGE_CLASS, EDGE_SOURCETYPE, records)]


def deliver(groups: list,
            output_dir: typing.Optional[pathlib.Path],
            policy: typing.Optional[dict] = None,
            kafka_bootstrap_servers: typing.Optional[str] = None,
            execution_mode: str = "cpu") -> dict[str, int]:
    """
    Put each group through `MinimizationStage`, `SiemWireStage` and `SiemWireSinkStage`, in `execution_mode`.

    Returns
    -------
    dict
        Records written per sourcetype.
    """
    # pylint: disable=import-outside-toplevel
    from morpheus.pipeline import LinearPipeline
    from morpheus.stages.input.in_memory_source_stage import InMemorySourceStage
    from morpheus.stages.lineage.minimization_stage import MinimizationStage
    from morpheus.stages.output.siem_wire_sink_stage import SiemWireSinkStage
    from morpheus.stages.output.siem_wire_stage import SiemWireStage
    from morpheus.utils.siem_wire import filename_for
    from morpheus.utils.siem_wire import topic_for

    config = _config(execution_mode)
    written: dict[str, int] = {}

    for (_, sourcetype, rows) in groups:
        pipe = LinearPipeline(config)
        pipe.set_source(InMemorySourceStage(config, dataframes=[rows.reset_index(drop=True)]))

        # An edge record carries identifiers and a lineage id and names no class, and a policy's class-dependent
        # categories cannot be read against it; there is nothing in it to drop or pseudonymize.
        if (policy is not None and sourcetype != EDGE_SOURCETYPE):
            pipe.add_stage(
                MinimizationStage(config,
                                  drop=policy["drop"] or None,
                                  pseudonymize=policy["pseudonymize"] or None,
                                  key=policy["key"]))

        pipe.add_stage(SiemWireStage(config, sourcetype=sourcetype, require_columns=False))

        if (kafka_bootstrap_servers is not None):
            sink = SiemWireSinkStage(config,
                                     kafka_topic=topic_for(sourcetype),
                                     kafka_bootstrap_servers=kafka_bootstrap_servers)
        else:
            sink = SiemWireSinkStage(config, filename=str(output_dir / filename_for(sourcetype)), append=True)

        pipe.add_stage(sink)
        pipe.run()
        written[sourcetype] = written.get(sourcetype, 0) + sink.written

    return written


def run(segment: str,
        input_dir: pathlib.Path,
        output_dir: typing.Optional[pathlib.Path] = None,
        state_dir: typing.Optional[pathlib.Path] = None,
        final: bool = True,
        policy_path: typing.Optional[pathlib.Path] = None,
        kafka_bootstrap_servers: typing.Optional[str] = None,
        context_dir: typing.Optional[pathlib.Path] = None,
        execution_mode: str = "cpu") -> dict[str, int]:
    """
    Run one segment over the class files in `input_dir` and deliver its records.

    Parameters
    ----------
    segment : str
        One of `SEGMENTS`.
    input_dir : pathlib.Path
        One JSON lines file per class.
    output_dir : pathlib.Path, optional
        Where each sourcetype's records are written. A cold start refuses a directory that already holds records;
        a run resumed from a checkpoint appends to them.
    state_dir : pathlib.Path, optional
        Where the stages' memory is restored from and checkpointed to. Without it the run is a replay.
    final : bool, default = True
        The run reaches the end of the data, so open windows and bindings are flushed. A run that will be followed
        by another passes `False`.
    policy_path : pathlib.Path, optional
        A minimization policy.
    kafka_bootstrap_servers : str, optional
        Produce to Kafka, one topic per sourcetype, instead of writing files.
    context_dir : pathlib.Path, optional
        The estate context, as `EstateContext.from_directory` reads it. Defaults to `input_dir / "context"`.
    execution_mode : str, default = "cpu"
        One of `EXECUTION_MODES`: the mode the composition, its health and edge branches and the delivery run in.
        The class files are read on the host in both.

    Returns
    -------
    dict
        Records written per sourcetype.

    Raises
    ------
    FileNotFoundError
        If `context_dir` is given and is not a directory.
    ValueError
        If `segment` or `execution_mode` is not one the runner knows.
    morpheus.compositions.estate_context.MissingContext
        If the segment's composition reads context the directory does not hold. Raised before any record is
        delivered or a checkpoint written.
    """
    import importlib  # pylint: disable=import-outside-toplevel

    from morpheus.compositions import resumable  # pylint: disable=import-outside-toplevel

    if (segment not in SEGMENTS):
        raise ValueError(f"unknown segment {segment!r}; one of {sorted(SEGMENTS)}")

    if (execution_mode not in EXECUTION_MODES):
        raise ValueError(f"unknown execution mode {execution_mode!r}; one of {list(EXECUTION_MODES)}")

    if (kafka_bootstrap_servers is None):
        if (output_dir is None):
            raise ValueError("give an output directory or Kafka brokers")

        output_dir.mkdir(parents=True, exist_ok=True)
        resuming = state_dir is not None and any(pathlib.Path(state_dir).glob("checkpoint-*.json"))

        if (not resuming and any(output_dir.glob("*.jsonlines"))):
            raise FileExistsError(f"{output_dir} already holds records and this is a cold start; a resumed run "
                                  f"appends, a new one needs an empty directory")

    if (context_dir is not None and not context_dir.is_dir()):
        raise FileNotFoundError(f"no context directory at {context_dir}")

    module = importlib.import_module(f"morpheus.compositions.{SEGMENTS[segment]['module']}")
    policy = load_policy(policy_path)
    options = {}

    if (takes_context(module)):
        options["context"] = read_context(input_dir / CONTEXT_DIR if context_dir is None else context_dir)

    corpus = read_inputs(input_dir)
    config = _config(execution_mode)

    if (state_dir is None):
        result = module.run_pipeline(config, corpus, **options)
    else:
        with resumable.persisted(str(state_dir), final=final):
            result = module.run_pipeline(config, corpus, **options)

    # The two branches restore and checkpoint beside the composition, so a resumed run's health history and edge
    # memory continue from where the last run stopped, as the stages behind them do.
    groups = (route(segment, result) + health(module, config, result, state_dir, final) +
              edges(module, config, result, state_dir, final))

    return deliver(groups, output_dir, policy, kafka_bootstrap_servers, execution_mode)


def main(argv: typing.Optional[list] = None, segment: typing.Optional[str] = None) -> int:
    """Command line for `run(...)`; a `run_<segment>.py` wrapper fixes the segment."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0].strip())

    if (segment is None):
        parser.add_argument("segment", choices=sorted(SEGMENTS))

    parser.add_argument("--input", type=pathlib.Path, help="One JSON lines file per class. Defaults to the sample.")
    parser.add_argument("--output", type=pathlib.Path, help="Directory for one JSON lines file per sourcetype.")
    parser.add_argument("--state", type=pathlib.Path, help="Checkpoint directory; restored on start.")
    parser.add_argument("--not-final",
                        dest="final",
                        action="store_false",
                        help="Keep open windows and bindings for the next run instead of flushing them.")
    parser.add_argument("--context",
                        dest="context_dir",
                        type=pathlib.Path,
                        help="The estate's context records and extras. Defaults to the input's context/ directory.")
    parser.add_argument("--policy", type=pathlib.Path, help="Minimization policy YAML.")
    parser.add_argument("--kafka", dest="kafka_bootstrap_servers", help="Produce to Kafka at these brokers.")
    parser.add_argument("--execution-mode",
                        choices=EXECUTION_MODES,
                        default="cpu",
                        help="Run the composition and the delivery on the CPU (the default) or on a GPU.")
    arguments = parser.parse_args(argv)
    chosen = segment or arguments.segment

    logging.basicConfig(level=logging.INFO)
    written = run(chosen,
                  arguments.input or HERE / "samples" / chosen,
                  output_dir=arguments.output,
                  state_dir=arguments.state,
                  final=arguments.final,
                  policy_path=arguments.policy,
                  kafka_bootstrap_servers=arguments.kafka_bootstrap_servers,
                  context_dir=arguments.context_dir,
                  execution_mode=arguments.execution_mode)

    for (sourcetype, count) in sorted(written.items()):
        print(f"{sourcetype:<28} {count:>6} records")

    return 0


if (__name__ == "__main__"):
    sys.exit(main())
