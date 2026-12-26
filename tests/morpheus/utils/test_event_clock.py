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

import json
import logging

import pandas as pd
import pytest

from morpheus.utils.event_clock import CLOCK_REFUSED_COLUMN
from morpheus.utils.event_clock import DEFAULT_MAX_SKEW_SECONDS
from morpheus.utils.event_clock import NS_PER_SECOND
from morpheus.utils.event_clock import RESUME_ADVANCES
from morpheus.utils.event_clock import EventClock
from morpheus.utils.event_clock import clock_for_skew_seconds
from morpheus.utils.event_clock import event_times_ns
from morpheus.utils.event_clock import refuse_rows

HOUR_NS = 3600 * NS_PER_SECOND
YEAR_NS = 365 * 24 * HOUR_NS


def clock(skew_seconds: int = 3600) -> EventClock:
    return EventClock(max_skew_ns=skew_seconds * NS_PER_SECOND)


def test_the_first_time_establishes_the_clock():
    subject = clock()

    assert subject.value_ns is None
    assert subject.accept(1000 * NS_PER_SECOND) is True
    assert subject.value_ns == 1000 * NS_PER_SECOND


def test_a_time_inside_the_skew_is_believed_and_advances_the_clock():
    subject = clock(skew_seconds=3600)
    subject.accept(1000 * NS_PER_SECOND)

    assert subject.accept(1000 * NS_PER_SECOND + HOUR_NS) is True
    assert subject.value_ns == 1000 * NS_PER_SECOND + HOUR_NS


def test_a_time_beyond_the_skew_is_refused_and_leaves_the_clock_alone():
    # The defect this exists for: a device whose clock is wrong by years must not drag the stream's clock with it,
    # because every stateful stage expires its own state against that clock.
    subject = clock(skew_seconds=3600)
    subject.accept(1000 * NS_PER_SECOND)

    assert subject.accept(1000 * NS_PER_SECOND + 10 * YEAR_NS) is False
    assert subject.value_ns == 1000 * NS_PER_SECOND


def test_refusing_a_time_does_not_wedge_the_clock():
    # The second half of the defect. The stages skip an expiry whose horizon has not advanced, so a clock left
    # stranded in the far future would silently disable expiry for the rest of the run.
    subject = clock(skew_seconds=3600)
    subject.accept(1000 * NS_PER_SECOND)
    subject.accept(1000 * NS_PER_SECOND + 10 * YEAR_NS)

    assert subject.accept(1000 * NS_PER_SECOND + 60 * NS_PER_SECOND) is True
    assert subject.value_ns == 1060 * NS_PER_SECOND


def test_an_earlier_time_is_believed_but_does_not_move_the_clock_backwards():
    # A late row is ordinary; it is the stages' own out-of-order guards that decide what to do with it. The clock
    # only ever tracks the furthest the stream has got.
    subject = clock()
    subject.accept(1000 * NS_PER_SECOND)

    assert subject.accept(500 * NS_PER_SECOND) is True
    assert subject.value_ns == 1000 * NS_PER_SECOND


def test_the_boundary_is_inclusive():
    subject = clock(skew_seconds=3600)
    subject.accept(0)

    assert subject.accept(HOUR_NS) is True, "exactly at the skew is still believable"

    subject = clock(skew_seconds=3600)
    subject.accept(0)

    assert subject.accept(HOUR_NS + 1) is False, "one nanosecond past it is not"


def test_the_clock_is_a_function_of_the_sequence_not_of_batching():
    # Determinism control 13 checks that dividing the stream differently does not change the output. The clock is
    # fed row by row in stream order, so the same rows must leave it in the same place however they were grouped.
    times = [t * NS_PER_SECOND for t in (0, 30, 10, 90, 60)]

    whole = clock()
    for value in times:
        whole.accept(value)

    split = clock()
    for value in times[:2]:
        split.accept(value)
    for value in times[2:]:
        split.accept(value)

    assert whole.value_ns == split.value_ns == 90 * NS_PER_SECOND


def test_the_default_admits_an_operational_gap_and_refuses_a_broken_clock():
    # The default is a week: long enough that a pipeline stopped over a weekend, or a replay of an archive with
    # holes in it, is ordinary; short enough that a year is not.
    subject = EventClock()
    subject.accept(0)

    assert DEFAULT_MAX_SKEW_SECONDS == 7 * 24 * 3600
    assert subject.accept(3 * 24 * HOUR_NS) is True, "a long weekend is not a broken clock"
    assert subject.accept(YEAR_NS) is False, "a year is"


@pytest.mark.parametrize("skew", [0, -1])
def test_a_non_positive_skew_is_refused(skew: int):
    with pytest.raises(ValueError):
        EventClock(max_skew_ns=skew)


# --- A clock left behind ----------------------------------------------------------------------------------------

DAY_NS = 24 * HOUR_NS
START = pd.Timestamp("2026-12-01").value


def _refused(subject: EventClock, times) -> int:
    return sum(not subject.accept(int(value)) for value in times)


def _polls(start: int, count: int, every: int = 30 * NS_PER_SECOND, ports: int = 1) -> list:
    """`count` polls, each of `ports` rows at one moment."""
    return [start + index * every for index in range(count) for _ in range(ports)]


@pytest.mark.parametrize("unset", ["1970-01-01T00:00:07", "1980-01-01", "1993-03-01T00:04:00"])
def test_a_clock_nobody_set_does_not_hold_the_stream_to_its_time(unset: str):
    subject = EventClock()
    subject.accept(pd.Timestamp(unset).value)

    # The device goes on reporting its own time. Its rows are late ones from here on.
    times = [value for poll in _polls(START, 20) for value in (poll, pd.Timestamp(unset).value + poll - START)]

    assert _refused(subject, times) == 0
    assert subject.value_ns == START + 19 * 30 * NS_PER_SECOND


def test_a_stream_numbered_from_zero_is_guarded_as_any_other():
    subject = EventClock()

    assert _refused(subject, [0, HOUR_NS, 10 * YEAR_NS, 2 * HOUR_NS]) == 1
    assert subject.value_ns == 2 * HOUR_NS


def test_a_stream_quiet_for_longer_than_the_bound_resumes():
    subject = EventClock()
    _refused(subject, _polls(START, 5000))
    resumed = _polls(START + 9 * DAY_NS, 500, ports=8)

    # Sixty-four moments, whatever the number of rows at each: the last of them is believed.
    assert _refused(subject, resumed) == 8 * (RESUME_ADVANCES - 1)
    assert subject.value_ns == resumed[-1]


def test_a_poll_of_many_ports_is_one_moment():
    subject = EventClock()
    subject.accept(START)

    assert _refused(subject, [START + 30 * DAY_NS] * 5000) == 5000


@pytest.mark.parametrize("ahead", [10 * YEAR_NS, 2 * YEAR_NS])
def test_a_clock_wrong_by_years_never_moves_the_stream_however_much_it_sends(ahead: int):
    subject = EventClock()

    for hour in range(5):
        # A batch arrives sorted, so all of the broken collector's rows stand together at its end.
        good = _polls(START + hour * HOUR_NS, 60, ports=4)
        broken = _polls(START + ahead + hour * HOUR_NS, 3000, every=NS_PER_SECOND)

        assert _refused(subject, good) == 0
        assert _refused(subject, broken) == len(broken)

    assert subject.value_ns == START + 4 * HOUR_NS + 59 * 30 * NS_PER_SECOND


def test_a_clock_wrong_by_weeks_does_not_move_a_stream_that_goes_on():
    subject = EventClock()
    good = _polls(START, 5000)
    broken = _polls(START + 30 * DAY_NS, 500, every=300 * NS_PER_SECOND, ports=48)
    times = sorted([(value, value) for value in good] + [(value - 30 * DAY_NS, value) for value in broken])

    assert _refused(subject, [value for (_, value) in times]) == len(broken)
    assert subject.value_ns == good[-1]


def test_a_stream_resumes_past_a_collector_that_is_further_ahead():
    subject = EventClock()
    subject.accept(START)
    resumed = _polls(START + 9 * DAY_NS, 400)
    further = [value + 60 * DAY_NS for value in resumed[::10]]
    times = [further[index // 10] if index % 10 == 0 else value for (index, value) in enumerate(resumed)]
    _refused(subject, times)

    assert subject.value_ns == resumed[-1]


def test_a_clock_part_way_to_resuming_survives_a_restart_and_a_quiet_one_is_snapshotted_as_before():
    subject = EventClock()
    subject.accept(START)

    assert [name for (name, _) in subject.to_state()["attrs"]] == ["_max_skew_ns", "_value_ns"]

    resumed = _polls(START + 9 * DAY_NS, RESUME_ADVANCES)
    _refused(subject, resumed[:40])
    restored = EventClock.from_state(json.loads(json.dumps(subject.to_state())))

    assert _refused(restored, resumed[40:]) == RESUME_ADVANCES - 41
    assert restored.value_ns == resumed[-1]
    assert [name for (name, _) in restored.to_state()["attrs"]] == ["_max_skew_ns", "_value_ns"]


def test_moving_the_clock_is_said_in_the_log(caplog, monkeypatch):
    # Morpheus's own loggers stop propagating once a pipeline has configured them.
    monkeypatch.setattr("morpheus.utils.event_clock._LOGGER", logging.getLogger("clock"))
    subject = EventClock()

    with caplog.at_level(logging.WARNING):
        subject.accept(0)
        subject.accept(START)

    (record, ) = caplog.records
    assert "set by a time from before 2001" in record.getMessage()


# --- The stage-side helpers -------------------------------------------------------------------------------------


def test_the_stage_parameter_builds_the_clock_and_names_itself_when_refused():
    subject = clock_for_skew_seconds(2)
    subject.accept(0)

    assert subject.accept(2 * NS_PER_SECOND) is True
    assert subject.accept(4 * NS_PER_SECOND + 1) is False

    with pytest.raises(ValueError, match="max_clock_skew_seconds"):
        clock_for_skew_seconds(0)


def test_event_times_are_read_per_row_with_none_for_a_null_or_an_unreadable_value():
    df = pd.DataFrame({"when": ["1970-01-01T00:00:10Z", None, "not a time", float("nan"), "1970-01-01T00:00:20Z"]})

    assert event_times_ns(df, "when") == [10 * NS_PER_SECOND, None, None, None, 20 * NS_PER_SECOND]


def test_numeric_event_times_are_scaled_by_the_unit():
    df = pd.DataFrame({"when": [10, 20]})

    assert event_times_ns(df, "when", "s") == [10 * NS_PER_SECOND, 20 * NS_PER_SECOND]
    assert event_times_ns(df, "when", "ms") == [10 * 10**6, 20 * 10**6]


def test_refusing_rows_marks_every_frame_and_warns_only_when_a_row_was_refused(caplog):
    # The mark is unconditional: a frame with nothing refused carries False on every row, so the health record's
    # count is 0 however the stream was batched, where a missing column would read as unanswered.
    quiet = pd.DataFrame({"x": [1, 2]})

    with caplog.at_level(logging.WARNING):
        count = refuse_rows(quiet, [False, False], logger=logging.getLogger("t"), stage="S", what="rows", outcome="o.")

    assert count == 0
    assert quiet[CLOCK_REFUSED_COLUMN].tolist() == [False, False]
    assert caplog.records == []

    loud = pd.DataFrame({"x": [1, 2, 3]})

    with caplog.at_level(logging.WARNING):
        count = refuse_rows(loud, [False, True, True],
                            logger=logging.getLogger("t"),
                            stage="TC3TtlStage",
                            what="flows",
                            outcome="they joined no reference.")

    assert count == 2
    assert loud[CLOCK_REFUSED_COLUMN].tolist() == [False, True, True]
    assert [record.getMessage() for record in caplog.records] == [
        "TC3TtlStage refused 2 of 3 flows whose event time was further ahead of the stream than "
        "max_clock_skew_seconds allows; they joined no reference."
    ]


def test_refusing_rows_keeps_an_earlier_stage_mark():
    df = pd.DataFrame({"x": [1, 2, 3], CLOCK_REFUSED_COLUMN: [True, False, None]})

    refuse_rows(df, [False, True, False], logger=logging.getLogger("t"), stage="S", what="rows", outcome="o.")

    assert [bool(value) for value in df[CLOCK_REFUSED_COLUMN]] == [True, True, False]
