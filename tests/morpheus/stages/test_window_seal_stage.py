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

import pandas as pd
import pytest

from _utils.frames import drive_batches
from _utils.frames import every_cut
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.config import ExecutionMode
from morpheus.messages import ControlMessage
from morpheus.messages import MessageMeta
from morpheus.pipeline import LinearPipeline
from morpheus.pipeline.execution_mode_mixins import GpuAndCpuMixin
from morpheus.stages.input.in_memory_source_stage import InMemorySourceStage
from morpheus.stages.lineage.window_seal_stage import WindowSealStage
from morpheus.stages.output.in_memory_sink_stage import InMemorySinkStage
from morpheus.utils.column_assign import assign_nullable_int_column
from morpheus.utils.type_utils import get_df_class

SECOND_NS = 10**9

# period=100s, lateness=30s. The rows at 10s and 50s land in window 0 [0,100), the row at 120s in window 1
# [100,200), and the row at 400s in window 4 [400,500). The watermark reaching 400s seals windows 0 and 1
# (400 >= end + 30 for both), so the final row at 20s is late for window 0. Window 4 is still open at end of
# stream and seals on flush.
EVENT_TIMES_S = [10, 50, 120, 400, 20]

STREAM_DATA = {
    "event_time": [t * SECOND_NS for t in EVENT_TIMES_S],
    "entity": ["a", "b", "c", "d", "e"],
}


def make_stage(config: Config, **kwargs) -> WindowSealStage:
    defaults = {"period_seconds": 100, "lateness_seconds": 30}
    defaults.update(kwargs)

    return WindowSealStage(config, **defaults)


def _frames(messages: list) -> list[pd.DataFrame]:
    frames = []

    for message in messages:
        meta = message.payload() if isinstance(message, ControlMessage) else message
        df = meta.copy_dataframe()

        if (hasattr(df, "to_pandas")):
            df = df.to_pandas()

        frames.append(df)

    return frames


def test_execution_modes(config: Config):
    assert issubclass(WindowSealStage, GpuAndCpuMixin)

    stage = make_stage(config)

    assert set(stage.supported_execution_modes()) == {ExecutionMode.GPU, ExecutionMode.CPU}


def test_needed_columns(config: Config):
    stage = make_stage(config)

    assert stage.get_needed_columns() == {
        "clock_refused": TypeId.BOOL8,
        "window_id": TypeId.INT64,
        "window_start_ns": TypeId.INT64,
        "window_end_ns": TypeId.INT64,
        "revision": TypeId.INT64,
        "sealed_by": TypeId.STRING,
        "is_late": TypeId.BOOL8,
        "window_complete": TypeId.BOOL8,
    }


@pytest.mark.gpu_and_cpu_mode
def test_window_seal_stage_pipe(config: Config):
    df_class = get_df_class(config.execution_mode)

    pipe = LinearPipeline(config)
    pipe.set_source(InMemorySourceStage(config, dataframes=[df_class(STREAM_DATA)]))
    pipe.add_stage(make_stage(config))
    sink = pipe.add_stage(InMemorySinkStage(config))

    pipe.run()

    frames = _frames(sink.get_messages())

    by_kind = {}
    for frame in frames:
        key = (int(frame["window_id"].iloc[0]), bool(frame["is_late"].iloc[0]))
        by_kind[key] = frame

    # Windows 0 and 1 sealed by the watermark; the late row for window 0 is its own message; window 4 sealed by
    # the flush.
    assert set(by_kind) == {(0, False), (1, False), (0, True), (4, False)}

    window_zero = by_kind[(0, False)]
    assert sorted(window_zero["entity"]) == ["a", "b"]
    assert (window_zero["sealed_by"] == "watermark").all()
    assert (window_zero["window_complete"]).all()
    assert (window_zero["revision"] == 0).all()
    assert (window_zero["window_start_ns"] == 0).all()
    assert (window_zero["window_end_ns"] == 100 * SECOND_NS).all()

    assert by_kind[(1, False)]["entity"].tolist() == ["c"]

    late = by_kind[(0, True)]
    assert late["entity"].tolist() == ["e"]
    assert (late["revision"] == 1).all()
    assert not late["window_complete"].any()

    assert by_kind[(4, False)]["entity"].tolist() == ["d"]
    assert (by_kind[(4, False)]["sealed_by"] == "flush").all()


@pytest.mark.gpu_and_cpu_mode
def test_replay_is_deterministic(config: Config):
    df_class = get_df_class(config.execution_mode)

    def run_once() -> list[pd.DataFrame]:
        pipe = LinearPipeline(config)
        pipe.set_source(InMemorySourceStage(config, dataframes=[df_class(STREAM_DATA)]))
        pipe.add_stage(make_stage(config))
        sink = pipe.add_stage(InMemorySinkStage(config))
        pipe.run()

        return _frames(sink.get_messages())

    first = run_once()
    second = run_once()

    assert len(first) == len(second)

    for (left, right) in zip(first, second):
        pd.testing.assert_frame_equal(left, right)


@pytest.mark.gpu_and_cpu_mode
def test_batching_does_not_change_membership(config: Config):
    df_class = get_df_class(config.execution_mode)
    whole = df_class(STREAM_DATA)
    split = [whole.iloc[[i]].reset_index(drop=True) for i in range(len(EVENT_TIMES_S))]

    def run(dataframes) -> dict:
        pipe = LinearPipeline(config)
        pipe.set_source(InMemorySourceStage(config, dataframes=dataframes))
        pipe.add_stage(make_stage(config))
        sink = pipe.add_stage(InMemorySinkStage(config))
        pipe.run()

        rows = {}
        for frame in _frames(sink.get_messages()):
            for row in frame.itertuples(index=False):
                rows[row.entity] = (row.window_id, row.is_late, row.window_complete)

        return rows

    assert run([whole]) == run(split)


@pytest.mark.gpu_and_cpu_mode
def test_on_data_emits_sealed_window(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config)

    assert len(stage.on_data(MessageMeta(df_class({"event_time": [10 * SECOND_NS], "entity": ["a"]})))) == 0

    emissions = stage.on_data(MessageMeta(df_class({"event_time": [400 * SECOND_NS], "entity": ["b"]})))
    frames = _frames(emissions)

    assert len(frames) == 1
    assert frames[0]["entity"].tolist() == ["a"]
    assert frames[0]["window_id"].tolist() == [0]


@pytest.mark.gpu_and_cpu_mode
def test_sealing_keeps_a_nullable_integer_integral(config: Config):
    # Sealing does its buffering on the host, and the trip across that boundary is where an integer column holding
    # a gap used to become a float. A count that reads 2 on one mode and 2.0 on the other is a determinism defect,
    # so the emitted dtype is asserted here rather than left to the composed parity run to discover.
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config)

    df = df_class({"event_time": [10 * SECOND_NS, 400 * SECOND_NS], "entity": ["a", "b"]})
    assign_nullable_int_column(df, "count", [2, None])

    frames = _frames(stage.on_data(MessageMeta(df)))

    assert len(frames) == 1
    assert frames[0]["count"].dtype.kind == "i", f"sealed count carried as {frames[0]['count'].dtype}"
    assert frames[0]["count"].tolist() == [2]


@pytest.mark.gpu_and_cpu_mode
def test_control_message_in_control_message_out(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config)

    message = ControlMessage()
    message.payload(MessageMeta(df_class({"event_time": [10 * SECOND_NS, 400 * SECOND_NS], "entity": ["a", "b"]})))

    emissions = stage.on_data(message)

    assert len(emissions) == 1
    assert isinstance(emissions[0], ControlMessage)


@pytest.mark.gpu_and_cpu_mode
def test_late_rows_never_join_a_published_window(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config)

    stage.on_data(MessageMeta(df_class({"event_time": [10 * SECOND_NS, 400 * SECOND_NS], "entity": ["a", "b"]})))
    late = _frames(stage.on_data(MessageMeta(df_class({"event_time": [20 * SECOND_NS], "entity": ["c"]}))))

    assert len(late) == 1
    assert late[0]["is_late"].all()
    assert not late[0]["window_complete"].any()
    assert late[0]["revision"].tolist() == [1]

    # A second late arrival for the same window gets the next revision, never a repeat.
    again = _frames(stage.on_data(MessageMeta(df_class({"event_time": [30 * SECOND_NS], "entity": ["d"]}))))
    assert again[0]["revision"].tolist() == [2]


@pytest.mark.gpu_and_cpu_mode
def test_order_columns_apply_a_stable_total_order(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config, order_columns=["event_time", "entity"])

    stage.on_data(
        MessageMeta(
            df_class({
                "event_time": [50 * SECOND_NS, 10 * SECOND_NS, 50 * SECOND_NS], "entity": ["b", "c", "a"]
            })))
    frames = _frames(stage.on_completed())

    assert frames[0]["entity"].tolist() == ["c", "a", "b"]


@pytest.mark.gpu_and_cpu_mode
def test_invalid_times_are_flagged_not_dropped(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config, time_unit="s", time_column="when")

    frames = _frames(stage.on_data(MessageMeta(df_class({"when": ["not-a-time"], "entity": ["a"]}))))

    assert len(frames) == 1
    assert frames[0]["window_id"].tolist() == [-1]
    assert frames[0]["sealed_by"].tolist() == ["invalid"]
    assert not frames[0]["window_complete"].any()


@pytest.mark.gpu_and_cpu_mode
def test_invalid_times_can_be_fatal(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config, time_unit="s", raise_on_invalid=True)

    with pytest.raises(ValueError, match="cannot be interpreted"):
        stage.on_data(MessageMeta(df_class({"event_time": ["nope"], "entity": ["a"]})))


@pytest.mark.gpu_and_cpu_mode
def test_flush_can_be_disabled(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config, seal_on_complete=False)

    stage.on_data(MessageMeta(df_class({"event_time": [10 * SECOND_NS], "entity": ["a"]})))

    assert stage.on_completed() is None


@pytest.mark.gpu_and_cpu_mode
def test_missing_time_column_raises(config: Config):
    df_class = get_df_class(config.execution_mode)

    with pytest.raises(KeyError, match="event_time"):
        make_stage(config).on_data(MessageMeta(df_class({"entity": ["a"]})))


def test_constructor_validation(config: Config):
    with pytest.raises(ValueError):
        make_stage(config, period_seconds=0)

    with pytest.raises(ValueError):
        make_stage(config, lateness_seconds=-1)

    with pytest.raises(ValueError):
        make_stage(config, time_column="")


@pytest.mark.gpu_and_cpu_mode
def test_a_prefix_keeps_two_sealers_apart(config: Config):
    # A daily sealer behind an hourly one is how a trajectory is measured over days while the hourly windows
    # keep their identity. Without a prefix the second would overwrite the first's seven columns and nothing
    # would say it had; with one, both sets are on the row and the lineage column, named on its own, is not
    # touched.
    frame = get_df_class(config.execution_mode)({
        "event_time": [t * SECOND_NS for t in (10, 50, 120, 400)],
        "entity": ["a", "a", "a", "a"],
        "event_uid": ["u1", "u2", "u3", "u4"],
    })
    pipe = LinearPipeline(config)
    pipe.set_source(InMemorySourceStage(config, dataframes=[frame]))
    pipe.add_stage(make_stage(config, entity_key_column="entity"))
    pipe.add_stage(make_stage(config, period_seconds=1000, lateness_seconds=30, column_prefix="day_"))
    sink = pipe.add_stage(InMemorySinkStage(config))
    pipe.run()

    result = pd.concat(_frames(sink.get_messages()), ignore_index=True).sort_values("event_time")

    assert sorted(result["window_id"].unique()) == [0, 1, 4]
    assert sorted(result["day_window_id"].unique()) == [0]
    assert set(result["day_sealed_by"]) == {"flush"}

    for name in ("window_start_ns", "window_end_ns", "revision", "sealed_by", "is_late", "window_complete"):
        assert f"day_{name}" in result.columns, name

    assert "day_lineage_id" not in result.columns
    assert result["lineage_id"].notna().all()


def test_a_none_prefix_is_refused(config: Config):
    with pytest.raises(ValueError, match="column_prefix"):
        make_stage(config, column_prefix=None)


# --- The clock guard ------------------------------------------------------------------------------------------

YEARS_AHEAD_NS = 10 * 365 * 86400 * 10**9
"""A collector clock wrong by a decade: the failure an unset RTC produces, far beyond any gap a real feed has."""


def _one_frame(messages: list) -> pd.DataFrame:
    frames = _frames(messages)

    assert len(frames) == 1, [frame["sealed_by"].tolist() for frame in frames]

    return frames[0]


@pytest.mark.gpu_and_cpu_mode
def test_a_time_years_ahead_of_the_stream_is_refused_and_seals_nothing(config: Config):
    # The sealer keeps one watermark for every window. Admitted, the third row would carry it a decade forward and
    # seal window 0 at once, and the row at 60s would arrive late for a window already published.
    df_class = get_df_class(config.execution_mode)
    stage = make_stage(config)

    refused = _one_frame(
        stage.on_data(
            MessageMeta(
                df_class({
                    "event_time": [10 * SECOND_NS, 50 * SECOND_NS, YEARS_AHEAD_NS, 60 * SECOND_NS],
                    "entity": ["a", "b", "c", "d"],
                }))))

    assert refused["entity"].tolist() == ["c"]
    assert refused["sealed_by"].tolist() == ["refused"]
    assert refused["window_id"].tolist() == [-1]
    assert not refused["window_complete"].any()
    assert not refused["is_late"].any()
    assert refused["clock_refused"].tolist() == [True]

    # The watermark is where the believed rows left it, and window 0 is still open with the three of them in it.
    assert stage._sealer.watermark_ns == 60 * SECOND_NS  # pylint: disable=protected-access
    assert stage._sealer.open_window_ids == [0]  # pylint: disable=protected-access

    flushed = _one_frame(stage.on_completed())

    assert sorted(flushed["entity"]) == ["a", "b", "d"]
    assert (flushed["sealed_by"] == "flush").all()
    # Every message this stage emits carries the column, so a believed row reads False rather than nothing.
    assert flushed["clock_refused"].tolist() == [False] * 3


@pytest.mark.gpu_and_cpu_mode
def test_a_refused_row_is_refused_however_the_stream_is_batched(config: Config):
    # Refusal is a function of the row sequence alone, like everything else the sealer decides, so the same rows
    # delivered in one message or in two reach the same verdict and the same windows.
    df_class = get_df_class(config.execution_mode)
    times = [10 * SECOND_NS, 50 * SECOND_NS, YEARS_AHEAD_NS, 60 * SECOND_NS, 400 * SECOND_NS]
    entities = ["a", "b", "c", "d", "e"]

    def run(cuts: list) -> list:
        stage = make_stage(config)
        emitted = []

        for (start, stop) in cuts:
            emitted.extend(
                stage.on_data(MessageMeta(df_class({
                    "event_time": times[start:stop], "entity": entities[start:stop]
                }))))

        emitted.extend(stage.on_completed() or [])

        # A refused row leaves with the batch it arrived in, so the messages' order follows the cuts; their
        # contents must not.
        frames = [frame.sort_values("entity").reset_index(drop=True) for frame in _frames(emitted)]

        return sorted(frames, key=lambda frame: (frame["sealed_by"].iloc[0], frame["entity"].iloc[0]))

    whole = run([(0, 5)])
    split = run([(0, 2), (2, 3), (3, 5)])

    assert [frame["sealed_by"].tolist() for frame in whole] == [["flush"], ["refused"], ["watermark"] * 3]
    assert len(split) == len(whole)

    for (left, right) in zip(whole, split):
        pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_a_clock_bound_that_admits_nothing_is_refused(config: Config):
    with pytest.raises(ValueError, match="max_clock_skew_seconds"):
        make_stage(config, max_clock_skew_seconds=0)


@pytest.mark.gpu_and_cpu_mode
def test_a_stop_and_restore_round_trip_keeps_the_clock(config: Config):
    # A fresh instance believes the first time it is shown, so a decade-ahead row that opens a resumed process would
    # set its clock and seal nothing only because nothing was open. The clock travels with the snapshot.
    df_class = get_df_class(config.execution_mode)
    stopped = make_stage(config)
    stopped.on_data(MessageMeta(df_class({"event_time": [10 * SECOND_NS, 50 * SECOND_NS], "entity": ["a", "b"]})))
    stopped.suspend_end_of_stream()

    assert stopped.on_completed() is None

    resumed = make_stage(config)
    resumed.restore_state(stopped.checkpoint_state())

    refused = _one_frame(resumed.on_data(MessageMeta(df_class({"event_time": [YEARS_AHEAD_NS], "entity": ["c"]}))))

    assert refused["sealed_by"].tolist() == ["refused"]
    assert resumed._sealer.watermark_ns == 50 * SECOND_NS  # pylint: disable=protected-access
    assert resumed.sealed_through_window_id == stopped.sealed_through_window_id

    # And the windows the stopped instance was holding are still the resumed one's to publish.
    flushed = _one_frame(resumed.on_completed())

    assert sorted(flushed["entity"]) == ["a", "b"]


# --- Batching ---------------------------------------------------------------------------------------------------

# period=100s, lateness=30s, as above. A composed pipeline can put only large messages in front of this stage however
# its source is cut, so these drive the stage itself. Each window has one late row at most: late rows of one window
# that arrive together are one publication and share a revision, and apart they are two, so there the answer does
# follow the batches. `test_late_rows_never_join_a_published_window` holds the revisions.
ROWS = [
    # (event_uid, entity, seconds, whether a later answer depends on the stage having kept it)
    ("u01", "a", 10, True),
    ("u02", "b", 50, True),
    ("u03", "a", 120, True),
    ("u04", None, 40, True),
    ("u05", "b", 20, True),
    ("u06", "a", None, False),
    ("u07", "a", 115, True),
    ("u08", "b", 131, True),
    ("u09", "a", 30, False),
    ("u10", "b", 180, True),
    ("u11", "a", YEARS_AHEAD_NS // SECOND_NS, False),
    ("u12", "a", 231, True),
    ("u13", "b", 150, False),
    ("u14", "a", 210, True),
    ("u15", "b", 205, True),
    ("u16", "b", 390, True),
    ("u17", "a", 460, True),
    ("u18", "b", 455, True),
]
ROW_FRAME = {
    "event_uid": [row[0] for row in ROWS],
    "entity": [row[1] for row in ROWS],
    "event_time": [None if row[2] is None else row[2] * SECOND_NS for row in ROWS],
}


def _published(config: Config, sizes: list, forget: int = None, **kwargs) -> dict:
    """Every publication and its rows in the order they left. When a late, unreadable or refused row leaves follows the
    batch it came in, so the order of the publications is not compared."""
    publications = {}

    for row in drive_batches(config, make_stage(config, entity_key_column="entity", **kwargs), ROW_FRAME, sizes,
                             forget):
        publications.setdefault((row["window_id"], row["sealed_by"], row["is_late"]), []).append(row)

    return publications


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("order_columns", [None, ["event_time", "event_uid"]], ids=["arrival", "ordered"])
def test_windows_are_published_the_same_however_the_stream_is_batched(config: Config, order_columns: list):
    whole = _published(config, [len(ROWS)], order_columns=order_columns)

    assert {
        key: sorted(row["event_uid"] for row in rows)
        for (key, rows) in whole.items()
    } == {
        (0, "watermark", False): ["u01", "u02", "u04", "u05"],
        (1, "watermark", False): ["u03", "u07", "u08", "u10"],
        (2, "watermark", False): ["u12", "u14", "u15"],
        (3, "watermark", False): ["u16"],
        (4, "flush", False): ["u17", "u18"],
        (0, "watermark", True): ["u09"],
        (1, "watermark", True): ["u13"],
        (-1, "invalid", False): ["u06"],
        (-1, "refused", False): ["u11"],
    }

    for sizes in every_cut(len(ROWS)):
        assert _published(config, sizes, order_columns=order_columns) == whole, sizes


@pytest.mark.gpu_and_cpu_mode
def test_a_forgotten_row_would_be_seen(config: Config):
    alone = [1] * len(ROWS)
    whole = _published(config, alone)

    assert [_published(config, alone, forget=position) != whole
            for position in range(len(ROWS))] == [row[3] for row in ROWS]
