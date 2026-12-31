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
Join what the network, transport and presentation segments each recorded of one connection, as `morpheus:edge` records.

    python examples/behavioral_analytics/join_connections.py out/network out/transport out/presentation \\
        --output out/connections --state state/connections

A segment runner writes the edges its own records make: each address to its lease and each interface to its machine. No
segment sees more than one layer, so the edge that says a handshake was carried by a flow is one none of them can write.
This reads the score records the runners delivered, puts every layer's through one `EdgeEmitStage`, and writes those.

The join is the one `morpheus.compositions.edge_stream.CONNECTION` describes: a Community ID within a tenant, or the one
the connection has beyond an address translation, for as long as the connection goes on being seen. A record that
arrives before the layer beneath it waits for it, within a run and, with `--state`, across runs, which is the ordinary
case: a router reports a flow after the handshake inside it. A record its segment marked late is read too. It is out of
the counts, and a long connection's flow is the record most likely to be one.

**An edge is written at least once, and a second copy is the same edge.** With `--state`, a run notes which records it
is about to read, delivers their edges, then checkpoints the open connections and how far it read, in one file. One that
dies part way leaves the next to read exactly those records again, from the memory the dead run started with, before it
reads anything newer. Given the same directories it therefore reaches the same edges: one can be written twice and none
is lost, and both copies carry the same `link_uid`, so a consumer that counts edges counts those.

In a deployment that delivers to Kafka this is one consumer of the three score topics, and it must be one: the join is
over every layer's records, and two instances would each see half of a connection unless both are given the same half.
"""

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import logging
import os
import pathlib
import sys
import typing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import segment_runner  # noqa: E402  # pylint: disable=wrong-import-position

LAYERS = ("morpheus:score:l3", "morpheus:score:l4", "morpheus:score:l6")
"""The sourcetypes whose records carry a Community ID."""

OSI_LAYERS = (3, 4, 6)
"""Their layers, which pick out the same records among the late ones, where every class shares one sourcetype."""

COLUMNS = ("event_uid",
           "osi_layer",
           "lineage_id",
           "event_time",
           "collector_id",
           "collector_seq",
           "tenant_id",
           "community_id",
           "community_id_translated",
           "clock_refused")
"""What the join reads of a record. Nothing else is taken from it."""

EDGES = "edges"
"""The checkpoints, in the state directory. Each holds the open connections and how far every file had been read."""

READING = "reading.json"
"""What the run under way, or the one that died, set out to read: from where to where in every file."""

logger = logging.getLogger(__name__)


def event_time_ns(rendered: str) -> int:
    """The nanoseconds behind an `event_time` as `morpheus.utils.siem_wire.render_event_time` writes it."""
    from morpheus.utils.siem_wire import EVENT_TIME_FORMAT  # pylint: disable=import-outside-toplevel

    moment = datetime.datetime.strptime(rendered.removesuffix("UTC"), EVENT_TIME_FORMAT)

    return (moment - datetime.datetime(1970, 1, 1)) // datetime.timedelta(microseconds=1) * 1000


def _first_line(handle: typing.BinaryIO) -> typing.Optional[str]:
    """A digest of the file's first line, which says which file it is, or `None` while that line has no end."""
    handle.seek(0)
    line = handle.readline()

    return hashlib.sha256(line).hexdigest() if line.endswith(b"\n") else None


def _resume_at(handle: typing.BinaryIO, name: str, positions: dict) -> int:
    """Leave the file where the last run stopped reading it, or at its start if it is not the file that run read."""
    digest = _first_line(handle)
    size = handle.seek(0, os.SEEK_END)
    known = positions.get(name)

    if (known is not None and known["offset"] > 0 and (known["first_line"] != digest or known["offset"] > size)):
        logger.warning(
            "%s is not the file the last run read %d bytes of; it is read from its start. What was added to the "
            "old one after that run was not read.",
            name,
            known["offset"])
        known = None

    positions[name] = {"offset": 0 if known is None else known["offset"], "first_line": digest}

    return handle.seek(positions[name]["offset"])


def read_sightings(directories: typing.Iterable[pathlib.Path],
                   positions: typing.Optional[dict] = None,
                   until: typing.Optional[dict] = None):
    """
    Every record in the directories that names a connection, with only the columns the join reads.

    Parameters
    ----------
    directories : iterable of pathlib.Path
        Segment runners' output directories.
    positions : dict, optional
        How far into each file an earlier run read, by path, with a digest of the file's first line. A runner appends to
        its files, so without this a second run would join the first one's records again. A file whose first line has
        changed, or that is shorter than what was read of it, is a new file and is read from its start. Updated in
        place.
    until : dict, optional
        Positions to stop at, for reading again what a run that died had set out to read. A file it does not name is
        left alone.

    Returns
    -------
    `pandas.DataFrame`
    """
    import pandas as pd  # pylint: disable=import-outside-toplevel

    from morpheus.utils.siem_wire import filename_for  # pylint: disable=import-outside-toplevel

    positions = {} if positions is None else positions
    rows = []

    for directory in directories:
        for sourcetype in (*LAYERS, segment_runner.LATE_SOURCETYPE):
            path = directory / filename_for(sourcetype)

            if (not path.exists()):
                continue

            name = str(path.resolve())

            if (until is not None and name not in until):
                continue

            with open(path, "rb") as handle:
                if (until is not None and until[name]["first_line"] != _first_line(handle)):
                    # Not the file the dead run was reading, so there is none of that left to read again.
                    continue

                offset = _resume_at(handle, name, positions)
                torn = 0

                for line in handle:
                    # A line still being written has no end yet, and is the next run's.
                    if (not line.endswith(b"\n") or (until is not None and offset >= until[name]["offset"])):
                        break

                    offset += len(line)

                    if (not line.strip()):
                        continue

                    try:
                        record = json.loads(line)

                        if (not record.get("community_id") or not record.get("event_uid")
                                or record.get("osi_layer") not in OSI_LAYERS):
                            continue

                        rows.append({
                            **{
                                column: record.get(column)
                                for column in COLUMNS
                            },
                            "event_time": event_time_ns(record["event_time"]),
                        })
                    except (AttributeError, KeyError, ValueError):
                        # A writer that died part way through a line leaves its successor to append to it, and a
                        # record with no time cannot be placed in any connection.
                        torn += 1

                positions[name]["offset"] = offset

                if (torn > 0):
                    logger.warning("%s holds %d lines that are not records with a time; they were skipped.", path, torn)

    return pd.DataFrame(rows, columns=list(COLUMNS))


def join(directories: typing.Sequence[pathlib.Path],
         output_dir: typing.Optional[pathlib.Path] = None,
         state_dir: typing.Optional[pathlib.Path] = None,
         kafka_bootstrap_servers: typing.Optional[str] = None,
         execution_mode: str = "cpu") -> int:
    """
    Write one edge per record that a lower layer's record of the same connection carried.

    Parameters
    ----------
    directories : sequence of pathlib.Path
        Segment runners' output directories.
    output_dir : pathlib.Path, optional
        Where the edges are written. A cold start refuses a directory that already holds records.
    state_dir : pathlib.Path, optional
        Where the open connections, and how far each file was read, are restored from and checkpointed to. Omitted, the
        run reads everything and remembers nothing.
    kafka_bootstrap_servers : str, optional
        Produce to Kafka instead of writing a file.
    execution_mode : str, default = "cpu"
        One of `segment_runner.EXECUTION_MODES`.

    Returns
    -------
    int
        Edges written.

    Raises
    ------
    FileNotFoundError
        If a directory is not there, or a cold start finds no record in any of them that names a connection.
    """
    for directory in directories:
        if (not directory.is_dir()):
            raise FileNotFoundError(f"no segment output at {directory}")

    checkpoints = None if state_dir is None else pathlib.Path(state_dir) / EDGES
    reading_file = None if state_dir is None else pathlib.Path(state_dir) / READING
    resuming = reading_file is not None and reading_file.exists()

    if (kafka_bootstrap_servers is None):
        if (output_dir is None):
            raise ValueError("give an output directory or Kafka brokers")

        output_dir.mkdir(parents=True, exist_ok=True)

        if (not resuming and any(output_dir.glob("*.jsonlines"))):
            raise FileExistsError(f"{output_dir} already holds records and this is a cold start; a resumed run "
                                  "appends, a new one needs an empty directory")

    config = segment_runner._config(execution_mode)  # pylint: disable=protected-access
    written = 0
    sightings_read = 0

    def emit_and_deliver(sightings, positions: dict) -> int:
        from morpheus.compositions import edge_stream  # pylint: disable=import-outside-toplevel
        from morpheus.compositions import resumable  # pylint: disable=import-outside-toplevel

        # The checkpoint is written when the block ends, so after the edges are out.
        with (contextlib.nullcontext() if checkpoints is None else resumable.persisted(str(checkpoints),
                                                                                       carried=positions)):
            edges = edge_stream.emit(config, sightings, **edge_stream.CONNECTION)

            if (len(edges) == 0):
                return 0

            return segment_runner.deliver([(segment_runner.EDGE_CLASS, segment_runner.EDGE_SOURCETYPE, edges)],
                                          output_dir,
                                          kafka_bootstrap_servers=kafka_bootstrap_servers,
                                          execution_mode=execution_mode)[segment_runner.EDGE_SOURCETYPE]

    for replaying in ([True, False] if resuming else [False]):
        start = {} if checkpoints is None else _read_so_far(checkpoints)
        until = None

        if (replaying):
            plan = json.loads(reading_file.read_text(encoding="utf-8"))

            if (plan["from"] != start):
                # The run that wrote it finished: its checkpoint is where this one starts.
                continue

            until = plan["to"]

        positions = copy.deepcopy(start)
        sightings = read_sightings(directories, positions, until)
        sightings_read += len(sightings)

        if (len(sightings) == 0):
            continue

        if (reading_file is not None and not replaying):
            # Before anything is written, so that a run that dies is resumed, and repeated, and not refused for what it
            # wrote.
            _save(reading_file, {"from": start, "to": positions})

        written += emit_and_deliver(sightings, positions)

    if (sightings_read == 0 and not resuming):
        raise FileNotFoundError(f"no record in {[str(directory) for directory in directories]} names a connection; the "
                                f"join reads {', '.join(LAYERS)}")

    return written


def _read_so_far(checkpoints: pathlib.Path) -> dict:
    """How far into each file the last run that finished had read."""
    from morpheus.compositions import resumable  # pylint: disable=import-outside-toplevel

    return (resumable.last_carried(str(checkpoints)) or {}) if checkpoints.is_dir() else {}


def _save(path: pathlib.Path, content: dict) -> None:
    """Replace the file in one step, so a run that dies here leaves the old one or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(content, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def main(argv: typing.Optional[list] = None) -> int:
    """Command line for `join(...)`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0].strip())
    parser.add_argument("segments", nargs="+", type=pathlib.Path, help="Segment runners' output directories.")
    parser.add_argument("--output", type=pathlib.Path, help="Directory for the edges.")
    parser.add_argument("--state",
                        type=pathlib.Path,
                        help="Checkpoint directory; restored on start and written on exit.")
    parser.add_argument("--kafka", dest="kafka_bootstrap_servers", help="Produce to Kafka at these brokers.")
    parser.add_argument("--execution-mode", choices=segment_runner.EXECUTION_MODES, default="cpu")
    arguments = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    written = join(arguments.segments,
                   output_dir=arguments.output,
                   state_dir=arguments.state,
                   kafka_bootstrap_servers=arguments.kafka_bootstrap_servers,
                   execution_mode=arguments.execution_mode)
    print(f"{segment_runner.EDGE_SOURCETYPE:<28} {written:>6} records")

    return 0


if (__name__ == "__main__"):
    sys.exit(main())
