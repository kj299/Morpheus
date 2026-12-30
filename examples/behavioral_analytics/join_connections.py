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

**An edge is written at least once.** With `--state`, a run delivers its edges, then checkpoints the open connections,
then records how far it read. One that dies part way leaves the next to read the same records again, which can write an
edge twice and never loses one. Both copies carry the same `link_uid`, so a consumer that counts edges counts those.

In a deployment that delivers to Kafka this is one consumer of the three score topics, and it must be one: the join is
over every layer's records, and two instances would each see half of a connection unless both are given the same half.
"""

import argparse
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

POSITIONS = "positions.json"
"""How far into each segment's files the last run read, in the state directory."""

logger = logging.getLogger(__name__)


def event_time_ns(rendered: str) -> int:
    """The nanoseconds behind an `event_time` as `morpheus.utils.siem_wire.render_event_time` writes it."""
    from morpheus.utils.siem_wire import EVENT_TIME_FORMAT  # pylint: disable=import-outside-toplevel

    moment = datetime.datetime.strptime(rendered.removesuffix("UTC"), EVENT_TIME_FORMAT)

    return (moment - datetime.datetime(1970, 1, 1)) // datetime.timedelta(microseconds=1) * 1000


def _resume_at(handle: typing.BinaryIO, name: str, positions: dict) -> int:
    """Leave the file where the last run stopped reading it, or at its start if it is not the file that run read."""
    first_line = handle.readline()
    digest = hashlib.sha256(first_line).hexdigest() if first_line.endswith(b"\n") else None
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


def read_sightings(directories: typing.Iterable[pathlib.Path], positions: typing.Optional[dict] = None):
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

            with open(path, "rb") as handle:
                offset = _resume_at(handle, name, positions)
                torn = 0

                for line in handle:
                    # A line still being written has no end yet, and is the next run's.
                    if (not line.endswith(b"\n")):
                        break

                    offset += len(line)

                    if (not line.strip()):
                        continue

                    try:
                        record = json.loads(line)

                        if (not record.get("community_id") or record.get("osi_layer") not in OSI_LAYERS):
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
    from morpheus.compositions import edge_stream  # pylint: disable=import-outside-toplevel

    for directory in directories:
        if (not directory.is_dir()):
            raise FileNotFoundError(f"no segment output at {directory}")

    positions_file = None if state_dir is None else pathlib.Path(state_dir) / POSITIONS
    resuming = positions_file is not None and positions_file.exists()
    positions = json.loads(positions_file.read_text(encoding="utf-8")) if resuming else {}

    if (kafka_bootstrap_servers is None):
        if (output_dir is None):
            raise ValueError("give an output directory or Kafka brokers")

        output_dir.mkdir(parents=True, exist_ok=True)

        if (not resuming and any(output_dir.glob("*.jsonlines"))):
            raise FileExistsError(f"{output_dir} already holds records and this is a cold start; a resumed run "
                                  "appends, a new one needs an empty directory")

    sightings = read_sightings(directories, positions)

    if (len(sightings) == 0 and resuming):
        return 0

    if (len(sightings) == 0):
        raise FileNotFoundError(f"no record in {[str(directory) for directory in directories]} names a connection; the "
                                f"join reads {', '.join(LAYERS)}")

    if (positions_file is not None and not resuming):
        # Before anything is written, so that a first run that dies is resumed and not refused for what it wrote.
        _save(positions_file, {})

    config = segment_runner._config(execution_mode)  # pylint: disable=protected-access

    def emit_and_deliver() -> int:
        edges = edge_stream.emit(config, sightings, **edge_stream.CONNECTION)

        if (len(edges) == 0):
            return 0

        return segment_runner.deliver([(segment_runner.EDGE_CLASS, segment_runner.EDGE_SOURCETYPE, edges)],
                                      output_dir,
                                      kafka_bootstrap_servers=kafka_bootstrap_servers,
                                      execution_mode=execution_mode)[segment_runner.EDGE_SOURCETYPE]

    # The checkpoint is written when this returns, so after the edges are out, and the positions after that.
    written = segment_runner._branch(  # pylint: disable=protected-access
        None if state_dir is None else pathlib.Path(state_dir) / "edges",
        False,
        emit_and_deliver)

    if (positions_file is not None):
        _save(positions_file, positions)

    return written


def _save(path: pathlib.Path, positions: dict) -> None:
    """Replace the positions in one step, so a run that dies here leaves the old ones or the new ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(positions, sort_keys=True), encoding="utf-8")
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
