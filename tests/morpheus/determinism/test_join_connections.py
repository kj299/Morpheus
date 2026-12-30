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
The join across segments: what `join_connections.py` writes from the runners' own output files.

Held to the campaign's edges, which one stage makes from every layer's rows in one frame: the records the script reads
back from files, with nothing but what the wire carries, have to give the same joins.
"""

import json
import os
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "examples" / "behavioral_analytics"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(EXAMPLE))

import campaign_pipeline  # noqa: E402
import edge_stream  # noqa: E402
import join_connections  # noqa: E402
import segment_runner  # noqa: E402

from morpheus.utils.siem_wire import filename_for  # noqa: E402

# The corpus and composition modules imported above replace themselves in sys.modules with the merged corpus and
# composition, which pylint cannot follow, so every attribute read through them looks missing to it.
# pylint: disable=no-member

EDGE_FILE = filename_for(segment_runner.EDGE_SOURCETYPE)


def _edges(directory: pathlib.Path) -> list[dict]:
    path = directory / EDGE_FILE

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _joins(edges: list[dict]) -> set:
    return {(edge["parent_event_uid"], edge["child_event_uid"], edge["child_osi_layer"], edge["join_method"])
            for edge in edges}


def _record(uid: str, layer: int, second: float, community: str = "1:a", tenant: str = "corp", **more) -> dict:
    micros = round(second * 1_000_000)

    return {
        "event_uid": uid,
        "osi_layer": layer,
        "lineage_id": f"chain-{uid}",
        "event_time": f"1970-01-01T00:{micros // 60_000_000:02d}:{micros % 60_000_000 / 1_000_000:09.6f}UTC",
        "collector_id": f"collector-{layer}",
        "collector_seq": micros,
        "tenant_id": tenant,
        "community_id": community,
        **more
    }


def _deliver(directory: pathlib.Path, *records: dict) -> pathlib.Path:
    """Append records to the files a runner would have written them to."""
    directory.mkdir(parents=True, exist_ok=True)

    for record in records:
        path = directory / filename_for(f"morpheus:score:l{record['osi_layer']}")

        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    return directory


@pytest.mark.cpu_mode
def test_the_join_over_files_is_the_join_over_one_stream(tmp_path):
    config = campaign_pipeline.build_pipeline_config()
    result = campaign_pipeline.run_pipeline(config, campaign_pipeline.build_corpus())
    directories = []

    # A runner per layer, each with its own output directory, as three segments leave them.
    for layer in (3, 4, 6):
        rows = result[(result["osi_layer"] == layer).fillna(False) & result["community_id"].notna()]
        directory = tmp_path / f"layer{layer}"
        directory.mkdir()
        segment_runner.deliver([("", f"morpheus:score:l{layer}", rows)], directory)
        directories.append(directory)

    written = join_connections.join(directories, output_dir=tmp_path / "out")
    expected = edge_stream.emit(config, result[result["osi_layer"].isin([3, 4, 6])], **edge_stream.CONNECTION)

    assert written == len(expected) > 0
    assert _joins(_edges(tmp_path / "out")) == _joins(expected.to_dict("records"))


@pytest.mark.cpu_mode
def test_a_flow_exported_after_the_handshake_inside_it_is_joined_in_the_next_run(tmp_path):
    # A router exports a flow when it ends or on a timer, so the packet sensor's record is a run ahead of it.
    (flows, packets) = (tmp_path / "network", tmp_path / "transport")
    options = {"output_dir": tmp_path / "out", "state_dir": tmp_path / "state"}
    _deliver(packets, _record("handshake", 4, 10))
    flows.mkdir()

    assert join_connections.join([flows, packets], **options) == 0

    _deliver(flows, _record("flow", 3, 9))
    _deliver(packets, _record("other", 4, 11, community="1:b"))

    assert join_connections.join([flows, packets], **options) == 1
    assert _joins(_edges(tmp_path / "out")) == {("flow", "handshake", 4, "hard:community_id")}

    # Nothing new to read, so nothing is joined twice.
    assert join_connections.join([flows, packets], **options) == 0
    assert len(_edges(tmp_path / "out")) == 1


@pytest.mark.cpu_mode
def test_two_tenants_with_one_private_tuple_are_two_connections(tmp_path):
    output = _deliver(tmp_path / "in", _record("flow", 3, 1), _record("elsewhere", 4, 2, tenant="acquired"))

    assert join_connections.join([output], output_dir=tmp_path / "out") == 0


@pytest.mark.cpu_mode
def test_a_handshake_beyond_the_translation_is_joined_to_the_flow_inside(tmp_path):
    output = _deliver(tmp_path / "in",
                      _record("flow", 3, 1, community_id_translated="1:outside"),
                      _record("handshake", 6, 2, community="1:outside"))

    assert join_connections.join([output], output_dir=tmp_path / "out") == 1
    assert _joins(_edges(tmp_path / "out")) == {("flow", "handshake", 6, "hard:community_id_translated")}


@pytest.mark.cpu_mode
def test_a_line_still_being_written_is_left_for_the_next_run(tmp_path):
    output = _deliver(tmp_path / "in", _record("flow", 3, 1))
    path = output / filename_for("morpheus:score:l4")
    line = json.dumps(_record("handshake", 4, 2)) + "\n"
    options = {"output_dir": tmp_path / "out", "state_dir": tmp_path / "state"}
    path.write_text(line[:40], encoding="utf-8")

    assert join_connections.join([output], **options) == 0

    path.write_text(line, encoding="utf-8")

    assert join_connections.join([output], **options) == 1


@pytest.mark.cpu_mode
def test_a_run_that_dies_before_delivering_loses_no_edge(tmp_path, monkeypatch):
    # REGRESSION: the open connections were checkpointed before the edges were delivered, so the next run read the flow
    # again and found nothing waiting for it.
    output = _deliver(tmp_path / "in", _record("handshake", 4, 10))
    options = {"output_dir": tmp_path / "out", "state_dir": tmp_path / "state"}

    assert join_connections.join([output], **options) == 0

    _deliver(output, _record("flow", 3, 9))

    with monkeypatch.context() as patched:
        patched.setattr(segment_runner, "deliver", lambda *_, **__: 1 / 0)

        with pytest.raises(ZeroDivisionError):
            join_connections.join([output], **options)

    assert join_connections.join([output], **options) == 1
    assert _joins(_edges(tmp_path / "out")) == {("flow", "handshake", 4, "hard:community_id")}


@pytest.mark.cpu_mode
@pytest.mark.parametrize("first_run", [True, False])
def test_a_run_that_dies_after_delivering_writes_the_same_edge_again(tmp_path, monkeypatch, first_run: bool):
    # At least once, and both copies say they are the same edge.
    output = _deliver(tmp_path / "in", _record("flow", 3, 9))
    options = {"output_dir": tmp_path / "out", "state_dir": tmp_path / "state"}

    if (not first_run):
        assert join_connections.join([output], **options) == 0

    _deliver(output, _record("handshake", 4, 10))
    save = join_connections._save  # pylint: disable=protected-access

    def die_on_the_last_step(path, positions):
        if (len(positions) > 0):
            raise OSError("no space left")

        save(path, positions)

    with monkeypatch.context() as patched:
        patched.setattr(join_connections, "_save", die_on_the_last_step)

        with pytest.raises(OSError, match="no space"):
            join_connections.join([output], **options)

    assert join_connections.join([output], **options) >= 1
    assert len({edge["link_uid"] for edge in _edges(tmp_path / "out")}) == 1


@pytest.mark.cpu_mode
def test_a_late_flow_is_joined(tmp_path):
    # REGRESSION: a long connection's flow is reported after its window sealed, and goes on the late sourcetype.
    output = _deliver(tmp_path / "in", _record("handshake", 4, 10))
    late = [_record("flow", 3, 9), _record("resolver-query", 7, 9)]
    path = output / filename_for(segment_runner.LATE_SOURCETYPE)
    path.write_text("".join(json.dumps(record) + "\n" for record in late), encoding="utf-8")

    assert join_connections.join([output], output_dir=tmp_path / "out") == 1
    assert _joins(_edges(tmp_path / "out")) == {("flow", "handshake", 4, "hard:community_id")}


@pytest.mark.cpu_mode
def test_a_line_a_dead_writer_left_half_written_is_skipped(tmp_path, caplog):
    # REGRESSION: the merged line failed to parse on that run and on every one after it.
    output = _deliver(tmp_path / "in", _record("flow", 3, 1))

    with open(output / filename_for("morpheus:score:l3"), "a", encoding="utf-8") as handle:
        handle.write('{"event_uid": "cut o')

    _deliver(output,
             _record("merged-into-it", 3, 2),
             _record("next", 3, 3, community="1:b"),
             _record("tls", 6, 4, community="1:b"))

    _deliver(output, {**_record("timeless", 4, 5, community="1:b"), "event_time": None})

    with caplog.at_level("WARNING", logger="join_connections"):
        assert join_connections.join([output], output_dir=tmp_path / "out") == 1

    assert caplog.text.count("1 lines that are not records") == 2


@pytest.mark.cpu_mode
@pytest.mark.parametrize("longer", [True, False])
def test_a_replaced_file_is_read_from_its_start(tmp_path, longer: bool):
    # REGRESSION: the old position was past the end of the rotated file, so a run read nothing and said nothing.
    output = _deliver(tmp_path / "in",
                      *(_record(f"flow-{index}", 3, index, community=f"1:{index}") for index in range(4)))
    options = {"output_dir": tmp_path / "out", "state_dir": tmp_path / "state"}

    assert join_connections.join([output], **options) == 0

    (output / filename_for("morpheus:score:l3")).unlink()
    _deliver(output,
             *(_record(f"new-{index}", 3, 50 + index, community=f"1:n{index}") for index in range(9 if longer else 1)))
    _deliver(output, _record("handshake", 4, 51, community="1:n0"))

    assert join_connections.join([output], **options) == 1


@pytest.mark.cpu_mode
@pytest.mark.parametrize("second", [0, 0.000001, 3599.999999])
def test_the_time_read_back_is_the_time_written(second: float):
    from morpheus.utils.siem_wire import render_event_time  # pylint: disable=import-outside-toplevel

    nanoseconds = round(second * 1_000_000) * 1000

    assert join_connections.event_time_ns(render_event_time(nanoseconds)) == nanoseconds


@pytest.mark.cpu_mode
def test_what_it_refuses(tmp_path):
    with pytest.raises(FileNotFoundError, match="no segment output"):
        join_connections.join([tmp_path / "absent"], output_dir=tmp_path / "out")

    empty = tmp_path / "in"
    empty.mkdir()

    with pytest.raises(FileNotFoundError, match="names a connection"):
        join_connections.join([empty], output_dir=tmp_path / "out")

    with pytest.raises(ValueError, match="output directory or Kafka"):
        join_connections.join([empty])

    output = _deliver(tmp_path / "full", _record("flow", 3, 1), _record("handshake", 4, 2))
    join_connections.join([output], output_dir=tmp_path / "out")

    with pytest.raises(FileExistsError, match="cold start"):
        join_connections.join([output], output_dir=tmp_path / "out")
