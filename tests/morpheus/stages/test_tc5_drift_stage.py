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

import io
import logging

import pytest

from _utils.frames import column_values
from _utils.frames import drive_batches
from _utils.frames import every_cut
from morpheus.config import Config
from morpheus.messages import ControlMessage
from morpheus.messages import MessageMeta
from morpheus.pipeline import LinearPipeline
from morpheus.stages.input.in_memory_source_stage import InMemorySourceStage
from morpheus.stages.output.in_memory_sink_stage import InMemorySinkStage
from morpheus.stages.telemetry import tc5_drift_stage
from morpheus.stages.telemetry.tc5_drift_stage import TC5DriftStage
from morpheus.utils.type_utils import get_df_class

ALICE = "alice@example.com"
BOB = "bob@example.com"

FLAT = [1.0, 1.02, 0.98, 1.0, 1.01, 1.0]
CLIMB = [1.2, 1.6, 2.1, 2.7]


def frame(scores: list, principals: list = None, windows: list = None) -> dict:
    count = len(scores)

    return {
        "user_principal": [ALICE] * count if principals is None else principals,
        "window_id": list(range(100, 100 + count)) if windows is None else windows,
        "mean_abs_z": scores,
    }


def run(config: Config, payload: dict, **kwargs) -> MessageMeta:
    meta = MessageMeta(get_df_class(config.execution_mode)(payload))
    TC5DriftStage(config, **kwargs).on_data(meta)

    return meta


@pytest.mark.gpu_and_cpu_mode
def test_the_predictive_shape_is_readable_off_the_last_row(config: Config):
    # R-P-L5-006: four consecutive rising windows and a rise above 1.5 of the principal's own standard
    # deviations, with no single window crossing the alerting threshold. Every part has to be on one row.
    meta = run(config, frame(FLAT + CLIMB))

    assert column_values(meta, "drift_rising_windows")[-1] >= 4
    assert column_values(meta, "drift_rise_sigmas")[-1] > 1.5
    assert column_values(meta, "drift_mature")[-1] is True
    # And the rule's other half: no single window is extreme on its own.
    assert max(FLAT + CLIMB) < 6.0


@pytest.mark.gpu_and_cpu_mode
def test_a_flat_principal_produces_no_run(config: Config):
    meta = run(config, frame(FLAT))

    assert max(value for value in column_values(meta, "drift_rising_windows") if value is not None) < 4


@pytest.mark.gpu_and_cpu_mode
def test_velocity_and_acceleration_are_the_two_differences(config: Config):
    meta = run(config, frame([1.0, 1.1, 1.5]))

    assert column_values(meta, "drift_velocity") == [None, pytest.approx(0.1), pytest.approx(0.4)]
    assert column_values(meta, "drift_acceleration")[-1] == pytest.approx(0.3)


@pytest.mark.gpu_and_cpu_mode
def test_a_gap_in_windows_restarts_the_run(config: Config):
    # A principal who did not authenticate for two days has not been rising for four consecutive windows.
    meta = run(config, frame([1.0, 1.2, 1.5], windows=[100, 101, 110]))

    assert column_values(meta, "drift_run_restarted") == [False, False, True]
    assert column_values(meta, "drift_rising_windows") == [1, 2, 1]


@pytest.mark.gpu_and_cpu_mode
def test_principals_do_not_share_a_trajectory(config: Config):
    payload = frame([1.0, 1.2, 5.0], principals=[ALICE, ALICE, BOB], windows=[100, 101, 102])

    meta = run(config, payload)

    assert column_values(meta, "drift_rising_windows") == [1, 2, 1]


@pytest.mark.gpu_and_cpu_mode
def test_a_pipeline_with_no_model_carries_nulls_rather_than_failing(config: Config):
    # A deployment without `TC5ScoreStage` or without a per-entity model: nothing produces mean_abs_z. The column
    # is absent, every drift column is null, and R-P-L5-006 fires on nothing until a model exists.
    payload = frame([1.0, 1.2])
    del payload["mean_abs_z"]

    meta = run(config, payload)

    assert column_values(meta, "drift_rising_windows") == [None, None]
    assert column_values(meta, "drift_rise_sigmas") == [None, None]


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("absent", [None, float("nan")], ids=["none", "nan"])
def test_an_unscored_window_breaks_the_run_rather_than_being_bridged(config: Config, absent):
    # The stronger half of the same rule. The unscored window carries no trajectory, and the window after it
    # starts a new run rather than continuing across the gap: a rise measured over a window nothing scored
    # would be a claim about a window nothing scored.
    meta = run(config, frame([1.0, absent, 1.5]))

    assert column_values(meta, "drift_rising_windows") == [1, None, 1]


@pytest.mark.gpu_and_cpu_mode
def test_a_principal_who_has_never_varied_reports_no_sigmas(config: Config):
    # Dividing by a zero spread would make the flattest history the most alarming.
    meta = run(config, frame([1.0] * 5 + [1.5]))

    assert column_values(meta, "drift_baseline_sigma")[-1] == 0.0
    assert column_values(meta, "drift_rise_sigmas")[-1] is None


@pytest.mark.gpu_and_cpu_mode
def test_a_nullable_score_column_carrying_pandas_na_does_not_raise(config: Config):
    # The shape this stage will actually be handed once TC5ScoreStage runs in front of it. That stage writes
    # `mean_abs_z` through `assign_nullable_float_column`, so the column is a pandas nullable Float64 and its
    # gaps are `pd.NA` rather than `float("nan")`.
    #
    # The distinction is not cosmetic. For `pd.NA`, `value is None` is False and `value != value` raises
    # "boolean value of NA is ambiguous" instead of returning True -- so the null check that worked on every
    # corpus tested until now killed the pipeline the first time a real scorer fed it. Only `pd.isna` handles
    # all three of None, NaN and NA.
    from morpheus.utils.column_assign import assign_nullable_float_column  # pylint: disable=import-outside-toplevel

    payload = frame([1.0, 1.0, 1.0])
    del payload["mean_abs_z"]
    df = get_df_class(config.execution_mode)(payload)
    assign_nullable_float_column(df, "mean_abs_z", [1.0, None, 2.0])
    meta = MessageMeta(df)

    TC5DriftStage(config).on_data(meta)

    assert column_values(meta, "drift_rising_windows") == [1, None, 1]


@pytest.mark.gpu_and_cpu_mode
def test_a_differently_named_score_column_is_honoured(config: Config):
    payload = frame(FLAT + CLIMB)
    payload["max_abs_z"] = payload.pop("mean_abs_z")

    meta = run(config, payload, score_column="max_abs_z")

    assert column_values(meta, "drift_rising_windows")[-1] >= 4


@pytest.mark.gpu_and_cpu_mode
def test_state_persists_across_messages(config: Config):
    stage = TC5DriftStage(config)

    first = MessageMeta(get_df_class(config.execution_mode)(frame(FLAT)))
    stage.on_data(first)

    second = MessageMeta(get_df_class(config.execution_mode)(frame(CLIMB, windows=[106, 107, 108, 109])))
    stage.on_data(second)

    assert column_values(second, "drift_rising_windows")[-1] >= 4
    assert stage.tracked_entities == 1


@pytest.mark.gpu_and_cpu_mode
def test_control_message_accepted(config: Config):
    message = ControlMessage()
    message.payload(MessageMeta(get_df_class(config.execution_mode)(frame([1.0, 1.2]))))

    TC5DriftStage(config).on_data(message)

    assert column_values(message.payload(), "drift_rising_windows") == [1, 2]


@pytest.mark.gpu_and_cpu_mode
def test_tc5_drift_stage_pipe(config: Config):
    source_df = get_df_class(config.execution_mode)(frame(FLAT + CLIMB))

    pipe = LinearPipeline(config)
    pipe.set_source(InMemorySourceStage(config, dataframes=[source_df]))
    pipe.add_stage(TC5DriftStage(config))
    sink = pipe.add_stage(InMemorySinkStage(config))

    pipe.run()

    messages = sink.get_messages()
    assert len(messages) == 1
    assert column_values(messages[0], "drift_rising_windows")[-1] >= 4


@pytest.mark.gpu_and_cpu_mode
def test_missing_column_raises(config: Config):
    # Matched against the stage's own message rather than just the column name: a KeyError raised deep inside a
    # column read would satisfy a looser assertion while telling an operator nothing about which stage wanted
    # what, and this is the wording that lists what the frame did carry.
    payload = frame([1.0])
    del payload["window_id"]

    with pytest.raises(KeyError, match="TC5DriftStage requires columns.*window_id"):
        run(config, payload)


def _warnings_from(work) -> str:
    """
    What the stage's logger wrote while `work` ran, read through a handler of this test's own: whether pytest's also
    hears a logger that does not propagate depends on pytest's version, and a record heard twice counts twice.
    """
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.WARNING)

    tc5_drift_stage.logger.addHandler(handler)
    try:
        work()
    finally:
        tc5_drift_stage.logger.removeHandler(handler)

    return stream.getvalue()


@pytest.mark.gpu_and_cpu_mode
def test_several_rows_for_one_window_are_reported(config: Config):
    # The trajectory counts windows, so a frame carrying one row per authentication rather than one row per
    # window reads four authentications in an afternoon as a four-window run -- exactly the shape R-P-L5-006
    # fires on. The stage cannot aggregate on the operator's behalf without guessing which score to keep, so it
    # says what it saw. Silence here would make the rule fire on a batching choice.
    payload = frame([1.0, 1.4, 1.9, 2.5], windows=[100, 100, 100, 100])

    assert "repeating an entity's window" in _warnings_from(lambda: run(config, payload))


@pytest.mark.gpu_and_cpu_mode
def test_one_row_per_window_is_not_reported(config: Config):
    # The negative control. A warning that fires on well-formed frames is a warning operators learn to ignore.
    assert "repeating an entity's window" not in _warnings_from(lambda: run(config, frame(CLIMB)))


@pytest.mark.cpu_mode
def test_the_scoreless_warning_is_said_once_rather_than_per_batch(config: Config):
    # In a deployment without `TC5ScoreStage` or without a model, nothing produces mean_abs_z, so the scoreless
    # branch is the branch it takes on every batch forever. Saying it once is what keeps it a notice rather than the
    # log, and a notice drowned in its own repetition is not a notice.
    stage = TC5DriftStage(config)
    payload = frame([1.0, 1.2])
    del payload["mean_abs_z"]

    def two_batches():
        for _ in range(2):
            stage.on_data(MessageMeta(get_df_class(config.execution_mode)(dict(payload))))

    assert _warnings_from(two_batches).count("found no mean_abs_z column") == 1


def test_constructor_validation(config: Config):
    with pytest.raises(ValueError, match="max_windows must be at least 2"):
        TC5DriftStage(config, max_windows=1)


@pytest.mark.cpu_mode
def test_an_out_of_order_window_does_not_join_the_trajectory(config: Config):
    stage = TC5DriftStage(config)

    first = MessageMeta(get_df_class(config.execution_mode)(frame([1.0, 1.2], windows=[110, 111])))
    stage.on_data(first)

    late = MessageMeta(get_df_class(config.execution_mode)(frame([9.0], windows=[100])))
    stage.on_data(late)

    after = MessageMeta(get_df_class(config.execution_mode)(frame([1.5], windows=[112])))
    stage.on_data(after)

    assert column_values(after, "drift_rising_windows") == [3]


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_mean_reduces_a_window_to_one_observation(config: Config):
    # Per-event scores, daily windows. Without the reduction the second row of a day is a repeat and reads as
    # nulls; with it, the day is one observation -- the mean -- and every row of the day carries its trajectory.
    scores = [1.0, 1.0, 1.2, 1.2, 1.5, 1.5, 1.9, 1.9]
    windows = [100, 100, 101, 101, 102, 102, 103, 103]
    meta = run(config, frame(scores, windows=windows), aggregate="mean")

    velocity = column_values(meta, "drift_velocity")
    rising = column_values(meta, "drift_rising_windows")

    # Both rows of one day say the same thing.
    for day in range(4):
        assert velocity[2 * day] == velocity[2 * day + 1]
        assert rising[2 * day] == rising[2 * day + 1]

    assert rising[-1] == 4
    assert velocity[-1] == pytest.approx(0.4)


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_mean_is_the_mean_and_not_the_first_or_last(config: Config):
    # A day whose events are 1.0 and 3.0 is a day at 2.0. If the first or the last had won, the next day's
    # velocity would say so.
    scores = [1.0, 3.0, 2.5]
    windows = [100, 100, 101]
    meta = run(config, frame(scores, windows=windows), aggregate="mean")

    assert column_values(meta, "drift_velocity")[-1] == pytest.approx(0.5)


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_max_takes_a_running_count_at_its_total(config: Config):
    # A running count of distinct things touched this week: 1, 2, 3 on the first week and 1, 4 on the next. The
    # week's figure is its last value, the maximum, and the mean of a running count is nobody's week.
    scores = [1.0, 2.0, 3.0, 1.0, 4.0]
    windows = [100, 100, 100, 101, 101]
    meta = run(config, frame(scores, windows=windows), aggregate="max")

    assert column_values(meta, "drift_velocity")[-1] == pytest.approx(1.0)
    assert column_values(meta, "drift_rising_windows") == [1, 1, 1, 2, 2]


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_mean_does_not_depend_on_row_order_inside_the_window(config: Config):
    # Membership decides the mean, not arrival order, so a reordered window gives the same trajectory.
    forward = run(config,
                  frame([1.0, 1.4, 1.2, 2.0, 2.2, 2.4], windows=[100, 100, 100, 101, 101, 101]),
                  aggregate="mean")
    reversed_rows = run(config,
                        frame([1.2, 1.4, 1.0, 2.4, 2.2, 2.0], windows=[100, 100, 100, 101, 101, 101]),
                        aggregate="mean")

    assert column_values(forward, "drift_velocity")[-1] == column_values(reversed_rows, "drift_velocity")[-1]
    assert column_values(forward, "drift_velocity")[-1] == pytest.approx(1.0)


@pytest.mark.gpu_and_cpu_mode
def test_without_aggregation_a_repeat_is_still_a_repeat(config: Config):
    # The default is unchanged: the second row of a window is out of order and reads as nulls, and the stage
    # warns. A caller who has per-event scores has to ask for the reduction.
    meta = run(config, frame([1.0, 1.0, 1.2], windows=[100, 100, 101]))

    assert column_values(meta, "drift_velocity")[1] is None


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_keeps_entities_apart(config: Config):
    scores = [1.0, 5.0, 1.5, 5.5]
    principals = [ALICE, BOB, ALICE, BOB]
    windows = [100, 100, 101, 101]
    meta = run(config, frame(scores, principals=principals, windows=windows), aggregate="mean")

    velocity = column_values(meta, "drift_velocity")

    assert velocity[2] == pytest.approx(0.5)
    assert velocity[3] == pytest.approx(0.5)


@pytest.mark.gpu_and_cpu_mode
def test_a_rising_run_is_projected_to_the_ceiling(config: Config):
    # Ten, sixteen, twenty-two, twenty-eight: six a window, and a ceiling of a hundred is twelve windows on.
    meta = run(config, frame([10.0, 16.0, 22.0, 28.0]), ceiling=100)

    assert column_values(meta, "drift_trend_per_window") == [None, None, pytest.approx(6.0), pytest.approx(6.0)]
    assert column_values(meta, "drift_forecast_next")[-1] == pytest.approx(34.0)
    assert column_values(meta, "drift_windows_to_ceiling") == [None, None, 13, 12]


@pytest.mark.gpu_and_cpu_mode
def test_a_window_at_the_ceiling_is_zero_windows_from_it(config: Config):
    meta = run(config, frame([80.0, 90.0, 100.0, 110.0]), ceiling=100)

    assert column_values(meta, "drift_windows_to_ceiling")[-2:] == [0, 0]


@pytest.mark.gpu_and_cpu_mode
def test_without_a_ceiling_the_trend_is_written_and_the_count_is_not(config: Config):
    meta = run(config, frame([10.0, 16.0, 22.0, 28.0]))

    assert column_values(meta, "drift_trend_per_window")[-1] == pytest.approx(6.0)
    assert column_values(meta, "drift_windows_to_ceiling") == [None] * 4


@pytest.mark.gpu_and_cpu_mode
def test_a_falling_window_is_no_distance_from_the_ceiling(config: Config):
    meta = run(config, frame([10.0, 16.0, 22.0, 12.0]), ceiling=100)

    assert column_values(meta, "drift_windows_to_ceiling")[-1] is None


@pytest.mark.gpu_and_cpu_mode
def test_aggregate_distinct_counts_the_values_a_window_takes(config: Config):
    # Breadth: the distinct process pairs a host started in a day, whatever the count of each.
    pairs = ["a", "a", "b", "a", "b", "c", "c"]
    windows = [100, 100, 100, 101, 101, 101, 101]
    meta = run(config, {
        "user_principal": [ALICE] * len(pairs), "window_id": windows, "endpoint_pair": pairs
    },
               score_column="endpoint_pair",
               aggregate="distinct")

    assert column_values(meta, "drift_velocity") == [None, None, None, 1.0, 1.0, 1.0, 1.0]


def test_an_unknown_aggregate_is_refused(config: Config):
    with pytest.raises(ValueError, match="aggregate"):
        TC5DriftStage(config, aggregate="median")


# A composed pipeline puts this stage behind a seal, which hands it a few whole windows however the source is cut, so a
# sweep over the source's batches never gives it a small one. These drive the stage itself. The rows that must leave no
# state behind are named.
SCORES = [
    # (principal, window, score, whether the stage keeps anything of it)
    (ALICE, 100, 1.0, True),
    (BOB, 100, 3.0, True),
    (ALICE, 101, 1.2, True),
    (BOB, 101, 2.5, True),
    (ALICE, 102, 1.6, True),
    (BOB, 102, None, False),
    (ALICE, 101, 9.0, False),
    (ALICE, 103, 2.1, True),
    (BOB, 103, 2.7, True),
    (ALICE, 104, 2.7, True),
    (None, 104, 5.0, False),
    (BOB, 104, 3.1, True),
    (ALICE, 107, 2.0, True),
    (BOB, 105, 3.6, True),
    (ALICE, 108, 2.4, True),
    (BOB, 106, 4.4, True),
]
SCORE_FRAME = {
    "user_principal": [row[0] for row in SCORES],
    "window_id": [row[1] for row in SCORES],
    "mean_abs_z": [row[2] for row in SCORES],
}


@pytest.mark.gpu_and_cpu_mode
def test_a_trajectory_is_the_same_however_the_stream_is_batched(config: Config):
    whole = drive_batches(config, TC5DriftStage(config, ceiling=6.0), SCORE_FRAME, [len(SCORES)])

    assert max(row["drift_rising_windows"] or 0 for row in whole) >= 4
    assert any(row["drift_run_restarted"] for row in whole)
    assert any(row["drift_windows_to_ceiling"] for row in whole)

    for sizes in every_cut(len(SCORES)):
        assert drive_batches(config, TC5DriftStage(config, ceiling=6.0), SCORE_FRAME, sizes) == whole, sizes


@pytest.mark.gpu_and_cpu_mode
def test_a_forgotten_window_would_be_seen(config: Config):
    alone = [1] * len(SCORES)
    whole = drive_batches(config, TC5DriftStage(config), SCORE_FRAME, alone)
    seen = [
        drive_batches(config, TC5DriftStage(config), SCORE_FRAME, alone, forget=position) != whole
        for position in range(len(SCORES))
    ]

    # Nothing follows a principal's last window to miss it: the last two rows.
    assert seen == [row[3] for row in SCORES[:-2]] + [False, False]


# Three events a window: two of one principal and one of another. An aggregate reads a window from one message, which
# is what the seal in front of it provides, so these batches are cut between windows and never inside one.
WINDOW_ROWS = 3
SEALED_SCORES = [1.0, 1.4, 3.0, 1.1, 1.9, 2.5, 2.0, 2.0, 2.9, 2.6, 2.2, 3.3, 2.1, 2.3, 3.8, 3.0, 3.6, 3.1]
SEALED_WINDOWS = len(SEALED_SCORES) // WINDOW_ROWS
SEALED_FRAME = {
    "user_principal": [ALICE, ALICE, BOB] * SEALED_WINDOWS,
    "window_id": [100 + position // WINDOW_ROWS for position in range(len(SEALED_SCORES))],
    "mean_abs_z": SEALED_SCORES,
}


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("aggregate", ["mean", "max", "distinct"])
def test_sealed_windows_give_one_trajectory_however_many_arrive_together(config: Config, aggregate: str):

    def _rows(sizes: list, forget: int = None) -> list:
        return drive_batches(config,
                             TC5DriftStage(config, aggregate=aggregate),
                             SEALED_FRAME, [WINDOW_ROWS * size for size in sizes],
                             forget=forget)

    whole = _rows([SEALED_WINDOWS])

    for sizes in every_cut(SEALED_WINDOWS):
        assert _rows(sizes) == whole, sizes

    # And a window forgotten would be seen, except the last, which nothing follows.
    alone = [1] * SEALED_WINDOWS
    assert [_rows(alone, forget=position) != whole
            for position in range(SEALED_WINDOWS)] == [True] * (SEALED_WINDOWS - 1) + [False]
