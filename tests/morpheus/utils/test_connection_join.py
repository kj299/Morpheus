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

import itertools

import pytest

from morpheus.utils.connection_join import NS_PER_SECOND
from morpheus.utils.connection_join import ConnectionJoinTracker
from morpheus.utils.connection_join import Sighting

IDLE_NS = 3600 * NS_PER_SECOND


def seen(uid: str, layer: int, key: str = "k") -> Sighting:
    return Sighting(uid=uid, layer=layer, key=key)


def pairs(joins: list) -> list:
    return [(join.parent.uid, join.child.uid) for join in joins]


def run(tracker: ConnectionJoinTracker, *rows: tuple) -> list:
    """Every join completed over `(sighting, seconds[, alias])` rows, in order."""
    return [
        pair for (sighting, seconds, *alias) in rows
        for pair in pairs(tracker.observe(sighting, seconds * NS_PER_SECOND, *alias))
    ]


def test_a_reused_tuple_is_a_new_connection():
    # REGRESSION: the first row to carry a value was its parent forever, so next week's connection on the same
    # ports was joined to this week's.
    rows = ((seen("monday", 3), 0), (seen("next-week", 6), 7 * 86400), (seen("next-week-flow", 3), 7 * 86400 + 5))

    assert run(ConnectionJoinTracker(), *rows) == [("next-week-flow", "next-week")]


def test_a_long_connection_lasts_as_long_as_it_is_reported():
    # Thirty hours, reported every half hour: no silence is as long as the idle bound.
    rows = [(seen(f"flow-{index}", 3), index * 1800) for index in range(60)]

    assert run(ConnectionJoinTracker(), *rows, (seen("packet", 4), 60 * 1800)) == [("flow-0", "packet")]


def test_a_lower_layer_that_arrives_last_is_still_the_parent():
    # REGRESSION: an exporter reports a flow when it ends, after the handshake inside it, and the pair was missed.
    assert run(ConnectionJoinTracker(), (seen("handshake", 6), 2), (seen("flow", 3), 0)) == [("flow", "handshake")]


def test_two_layers_join_whatever_order_they_arrive_in():
    rows = [(seen("flow", 3), 0), (seen("packet-1", 4), 1), (seen("packet-2", 4), 2)]

    for order in itertools.permutations(rows):
        assert sorted(run(ConnectionJoinTracker(), *order)) == [("flow", "packet-1"), ("flow", "packet-2")]


def test_every_row_above_the_lowest_layer_is_joined_once_in_any_order():
    rows = [(seen("flow", 3), 0), (seen("packet", 4), 1), (seen("handshake", 6), 2)]

    for order in itertools.permutations(rows):
        joined = run(ConnectionJoinTracker(), *order)

        assert sorted(child for (_, child) in joined) == ["handshake", "packet"]
        assert ("flow", "packet") in joined


def test_a_translation_record_joins_what_was_seen_on_either_side():
    inside = (seen("packet", 4, "inside"), 1)
    translated = (seen("firewall", 3, "inside"), 0, "outside")
    outside = (seen("handshake", 6, "outside"), 2)

    for order in itertools.permutations((inside, translated, outside)):
        joined = run(ConnectionJoinTracker(), *order)

        assert sorted(child for (_, child) in joined) == ["handshake", "packet"], order


def test_a_join_says_whether_it_needed_the_translation():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("firewall", 3, "inside"), 0, "outside")
    (same, ) = tracker.observe(seen("packet", 4, "inside"), 1)
    (across, ) = tracker.observe(seen("handshake", 6, "outside"), 2)

    assert not same.translated and across.translated


def test_a_translated_port_used_again_does_not_join_two_clients():
    # The gateway gives the same outside port to another client later on. Both connections are to one server.
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("first-client", 3, "inside-1"), 0, "outside")
    tracker.observe(seen("second-client", 3, "inside-2"), 2 * IDLE_NS, "outside")

    assert pairs(tracker.observe(seen("handshake", 6, "outside"), 2 * IDLE_NS + 1)) == [("second-client", "handshake")]
    assert pairs(tracker.observe(seen("late-packet", 4, "inside-1"), 2 * IDLE_NS + 1)) == []


def test_an_outside_port_given_to_another_client_within_minutes_does_not_merge_them():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("first-client", 3, "inside-1"), 0, "outside")
    tracker.observe(seen("second-client", 3, "inside-2"), 60 * NS_PER_SECOND, "outside")

    assert pairs(tracker.observe(seen("handshake", 6, "outside"),
                                 61 * NS_PER_SECOND)) == [("second-client", "handshake")]
    # The first client's connection goes on under its own tuple.
    assert pairs(tracker.observe(seen("packet", 4, "inside-1"), 62 * NS_PER_SECOND)) == [("first-client", "packet")]


def test_a_translation_reported_late_does_not_take_the_port_back():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("second-client", 3, "inside-2"), 60 * NS_PER_SECOND, "outside")
    tracker.observe(seen("first-client", 3, "inside-1"), 0, "outside")

    assert pairs(tracker.observe(seen("handshake", 6, "outside"),
                                 61 * NS_PER_SECOND)) == [("second-client", "handshake")]


def test_a_translation_reported_seconds_late_does_not_take_the_port_back():
    # Close enough to the second client's flow that only the contradiction says the port is no longer the first's.
    rows = ((seen("second-client", 3,
                  "inside-2"), 60, "outside"), (seen("first-client", 3,
                                                     "inside-1"), 40, "outside"), (seen("handshake", 6, "outside"), 61))

    assert run(ConnectionJoinTracker(), *rows) == [("second-client", "handshake")]


def test_a_flow_reported_late_is_still_the_parent_of_what_was_seen_inside():
    # Its outside port is another connection's by now, which says nothing about its inside one.
    rows = ((seen("second-client", 3,
                  "outside"), 600), (seen("first-client", 3,
                                          "inside-1"), 0, "outside"), (seen("handshake", 4, "inside-1"), 1))

    assert run(ConnectionJoinTracker(), *rows) == [("first-client", "handshake")]


def test_a_tuple_translated_to_a_new_port_is_a_new_connection():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("first-use", 3, "inside"), 0, "outside-1")
    tracker.observe(seen("second-use", 3, "inside"), 60 * NS_PER_SECOND, "outside-2")

    assert pairs(tracker.observe(seen("packet", 4, "inside"), 61 * NS_PER_SECOND)) == [("second-use", "packet")]


@pytest.mark.parametrize("arrival", list(itertools.permutations(range(3))))
def test_a_handshake_reported_before_its_own_translation_is_not_the_last_clients(arrival: tuple):
    # REGRESSION: the gateway gave the outside port to a second client five minutes on, whose handshake was reported
    # before the flow that says whose it is. It was joined to the first client's flow, and stayed there.
    rows = ((seen("flow-a", 3,
                  "inside-a"), 0, "outside"), (seen("handshake-b", 4,
                                                    "outside"), 300), (seen("flow-b", 3, "inside-b"), 300, "outside"))
    joins = run(ConnectionJoinTracker(), *(rows[index] for index in arrival))

    assert joins == [("flow-b", "handshake-b")]


def test_a_translated_connection_goes_on_beyond_the_translation_bound():
    # The bound is on the join across the translation. Inside, the tuple is the client's own for as long as it is used.
    tracker = ConnectionJoinTracker()
    rows = ((seen("flow", 3, "inside"), 0, "outside"), (seen("inspected", 6, "inside"), 600),
            (seen("later-report", 3, "inside"), 1200, "outside"), (seen("beyond", 4, "outside"), 1201))

    assert run(tracker, *rows) == [("flow", "inspected"), ("flow", "beyond")]


def test_the_parent_is_the_earliest_record_of_its_layer_and_not_the_first_to_arrive():
    exporters = [(seen("core", 3), 2), (seen("access", 3), 1)]

    for rows in (exporters, exporters[::-1]):
        assert run(ConnectionJoinTracker(), *rows, (seen("handshake", 4), 3)) == [("access", "handshake")]


def test_two_translations_in_a_row_are_one_connection():
    # A branch gateway and then a provider's. The middle tuple is the first's outside and the second's inside.
    rows = ((seen("branch", 3,
                  "inside"), 0, "middle"), (seen("carrier", 3,
                                                 "middle"), 1, "outside"), (seen("handshake", 6, "outside"), 2))

    assert run(ConnectionJoinTracker(), *rows) == [("branch", "handshake")]
    assert run(ConnectionJoinTracker(), rows[2], rows[1], rows[0]) == [("carrier", "handshake")]


def test_a_row_from_an_earlier_use_of_the_tuple_does_not_disturb_the_current_one():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("now", 3), 10 * IDLE_NS)

    assert tracker.observe(seen("long-ago", 6), 0) == []
    assert pairs(tracker.observe(seen("packet", 4), 10 * IDLE_NS + 1)) == [("now", "packet")]


def test_memory_is_bounded_and_an_eviction_misses_a_join():
    tracker = ConnectionJoinTracker(max_connections=2)

    for index in range(100):
        tracker.observe(seen(f"flow-{index}", 3, f"k{index}"), index, f"outside-{index}")

    assert len(tracker) == 2
    # Both keys of a forgotten connection go with it.
    assert len(tracker._by_key) == 4  # pylint: disable=protected-access
    assert tracker.observe(seen("packet", 4, "k0"), 100) == []


def test_waiting_rows_are_bounded_and_the_oldest_is_dropped():
    tracker = ConnectionJoinTracker(max_waiting=2)
    rows = [(seen(f"packet-{index}", 4), index) for index in range(5)]

    assert run(tracker, *rows, (seen("flow", 3), 5)) == [("flow", "packet-3"), ("flow", "packet-4")]


def test_the_tracker_resumes_where_it_stopped():
    tracker = ConnectionJoinTracker()
    tracker.observe(seen("handshake", 6, "outside"), 1)
    resumed = ConnectionJoinTracker.from_state(tracker.to_state())

    assert pairs(resumed.observe(seen("firewall", 3, "inside"), 2, "outside")) == [("firewall", "handshake")]


@pytest.mark.parametrize("bound", ["idle_ns", "max_connections", "max_waiting", "translation_ns"])
def test_a_bound_must_be_positive(bound: str):
    with pytest.raises(ValueError, match=bound):
        ConnectionJoinTracker(**{bound: 0})
