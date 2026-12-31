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

import pytest

from morpheus.utils.flow_stitch import INITIATOR
from morpheus.utils.flow_stitch import NS_PER_SECOND
from morpheus.utils.flow_stitch import RESPONDER
from morpheus.utils.flow_stitch import FlowStitchTracker
from morpheus.utils.flow_stitch import answers_from

CLIENT = "10.0.0.5"
SERVER = "10.0.1.53"


def request(tracker, seconds: float, exporter: str = "access", client: str = CLIENT, port: int = 50000, **kwargs):
    return tracker.observe(f"{client}:{port}",
                           client,
                           SERVER,
                           int(seconds * NS_PER_SECOND),
                           exporter=exporter,
                           src_port=port,
                           dst_port=53,
                           **kwargs)


def reply(tracker, seconds: float, exporter: str = "access", client: str = CLIENT, port: int = 50000, **kwargs):
    return tracker.observe(f"{client}:{port}",
                           SERVER,
                           client,
                           int(seconds * NS_PER_SECOND),
                           exporter=exporter,
                           src_port=53,
                           dst_port=port,
                           **kwargs)


def test_a_flow_seen_by_a_second_exporter_is_a_repeat():
    tracker = FlowStitchTracker()

    assert request(tracker, 0).counted
    assert request(tracker, 0.02, exporter="core").duplicate
    assert request(tracker, 0.03, exporter="datacentre").duplicate


def test_the_same_exporter_reporting_again_is_not_a_repeat():
    # A long flow's next report, or a new flow on the same ports.
    tracker = FlowStitchTracker()
    request(tracker, 0)

    assert request(tracker, 1).counted
    assert request(tracker, 60).counted


def test_the_next_flow_of_a_pair_is_counted_once_whoever_reports_it_first():
    tracker = FlowStitchTracker()
    counted = [
        request(tracker, start + offset, exporter=exporter).counted for start in range(0, 3000, 300)
        for (offset, exporter) in ((0, "access"), (0.02, "core"))
    ]

    assert counted == [True, False] * 10


def test_exporters_further_apart_than_the_tolerance_are_two_flows():
    tracker = FlowStitchTracker(tolerance_ns=NS_PER_SECOND)
    request(tracker, 0)

    assert not request(tracker, 1.5, exporter="core").duplicate


def test_a_record_with_no_exporter_is_never_a_repeat():
    tracker = FlowStitchTracker()
    request(tracker, 0, exporter=None)

    assert not request(tracker, 0, exporter=None).duplicate


def test_the_reply_is_the_other_end():
    tracker = FlowStitchTracker()

    assert request(tracker, 0, one_way=True).role == INITIATOR
    assert reply(tracker, 0.001, one_way=True).role == RESPONDER


def test_a_reply_that_arrives_first_is_still_the_reply():
    # REGRESSION: both directions of a short exchange fall in one millisecond, and either can sort first.
    tracker = FlowStitchTracker()
    first = reply(tracker, 0, one_way=True)

    assert first.role == RESPONDER and first.presumed and not first.counted
    assert request(tracker, 0, one_way=True).role == INITIATOR


def test_a_record_of_both_directions_is_never_presumed_a_reply():
    # An exporter that writes biflows says the source opened it, whatever port it used.
    assert reply(FlowStitchTracker(), 0, one_way=False).role == INITIATOR


def test_a_server_answering_hundreds_keeps_the_presumption():
    tracker = FlowStitchTracker()

    for index in range(300):
        client = f"10.0.{2 + index // 200}.{index % 200}"

        assert not reply(tracker, index, client=client, one_way=True).counted
        assert request(tracker, index, client=client, one_way=True).counted


@pytest.mark.parametrize("client_port, server_port", [(800, 2049), (443, 5900), (1000, 20048)],
                         ids=["nfs", "vnc-from-443", "nfs-mount"])
def test_a_client_on_a_low_port_opened_its_connection(client_port: int, server_port: int):
    # REGRESSION: every port below 1024 was a server's, so thirty NFS clients were thirty replies and the file server
    # had opened thirty connections.
    tracker = FlowStitchTracker()

    for index in range(30):
        client = f"10.0.3.{index}"
        (own, far) = (client_port + (index if client_port != 443 else 0), server_port)

        asked = tracker.observe(f"k{index}", client, SERVER, index, src_port=own, dst_port=far, one_way=True)
        answered = tracker.observe(f"k{index}", SERVER, client, index, src_port=far, dst_port=own, one_way=True)

        assert asked.counted
        assert answered.role == RESPONDER


def test_a_scan_from_a_service_port_loses_the_presumption():
    # The evasion the presumption invites: send from port 53 and be taken for a server.
    tracker = FlowStitchTracker(max_unanswered=5)
    counted = [reply(tracker, index * 20, client=f"10.0.7.{index}", one_way=True).counted for index in range(60)]

    assert not any(counted[:6]) and all(counted[12:])


def test_a_connection_after_a_silence_can_be_opened_by_the_other_end():
    tracker = FlowStitchTracker()
    request(tracker, 0)

    assert reply(tracker, 2 * 3600).role == INITIATOR


@pytest.mark.parametrize("src_port, dst_port, answers",
                         [(53, 50000, True), (50000, 53, False), (53, 53, False), (50000, 50001, False),
                          (3389, 50000, True), (None, 50000, False), (0, 50000, False), (53, None, False),
                          (800, 2049, False), (2049, 800, True), (443, 5900, False), (800, 20048, False),
                          (20, 50000, False)])
def test_the_ports_name_a_server_only_when_one_end_is_one(src_port, dst_port, answers: bool):
    assert answers_from(src_port, dst_port) is answers


def test_a_server_whose_requests_were_missed_gets_the_presumption_back():
    # REGRESSION: once eight replies had gone unmatched, every reply was counted and the request that came with each was
    # taken for the answer, so the resolver was a source that reached every client it had.
    tracker = FlowStitchTracker()

    for index in range(8):
        reply(tracker, index, client=f"10.0.2.{index}", one_way=True)

    exchanges = [(reply(tracker, 200 + index, client=f"10.0.3.{index}", one_way=True),
                  request(tracker, 200 + index, client=f"10.0.3.{index}", one_way=True)) for index in range(100)]

    assert all(asked.counted for (_, asked) in exchanges)
    assert sum(answer.counted for (answer, _) in exchanges) <= 3


def test_a_scan_from_a_service_port_that_a_few_answer_does_not_get_it_back():
    tracker = FlowStitchTracker()
    counted = 0

    for index in range(200):
        client = f"10.0.{index}.5"
        counted += reply(tracker, index * 2, client=client, one_way=True).counted

        if (index % 20 == 0):
            request(tracker, index * 2 + 0.01, client=client, one_way=True)

    assert counted > 100


@pytest.mark.parametrize("one_way, role", [(False, INITIATOR), (True, RESPONDER)])
def test_between_equal_ports_a_record_of_both_directions_says_who_opened_it(one_way: bool, role: str):
    # REGRESSION: NetBIOS, IKE and NTP peers use one port at both ends, so the other end's own connection minutes later
    # has the same Community ID, and it was taken for a reply to the first.
    tracker = FlowStitchTracker()

    def record(source: str, destination: str, seconds: float, exporter: str = "access"):
        return tracker.observe("k",
                               source,
                               destination,
                               int(seconds * NS_PER_SECOND),
                               exporter=exporter,
                               src_port=137,
                               dst_port=137,
                               one_way=one_way)

    record(CLIENT, SERVER, 0)

    assert record(SERVER, CLIENT, 600).role == role
    # A second exporter that saw the first flow the other way round has not seen another.
    assert record(SERVER, CLIENT, 0.01, exporter="core").role == RESPONDER


def test_a_flow_seen_beyond_its_translation_is_a_repeat():
    # REGRESSION: the router outside the gateway reports the same flow from the gateway's address, and the server had
    # two sources.
    tracker = FlowStitchTracker()
    flow = {"src_port": 50000, "dst_port": 443, "one_way": True}
    second = NS_PER_SECOND

    assert tracker.observe("inside", CLIENT, SERVER, 0, exporter="access", **flow).counted
    assert tracker.observe("inside", CLIENT, SERVER, 10, exporter="gateway", alias="outside", **flow).duplicate
    assert tracker.observe("outside", "198.51.100.1", SERVER, 20, exporter="border", **flow).duplicate
    # The port is another client's an hour later, and that flow is its own.
    assert tracker.observe("outside", "198.51.100.1", SERVER, 3600 * second, exporter="border", **flow).counted


def test_a_flow_first_seen_beyond_its_translation_is_counted_once():
    # REGRESSION: the outside router's clock was five milliseconds ahead of the gateway's, and both records counted.
    tracker = FlowStitchTracker()
    flow = {"src_port": 50000, "dst_port": 443, "one_way": True}
    milli = NS_PER_SECOND // 1000

    # The connection's record is repeated every minute while it lasts, by each router.
    for start in range(0, 600 * NS_PER_SECOND, 60 * NS_PER_SECOND):
        assert tracker.observe("outside", "198.51.100.1", SERVER, start, exporter="border", **flow).counted
        assert tracker.observe("inside", CLIENT, SERVER, start + 5 * milli, exporter="gateway", alias="outside",
                               **flow).duplicate
        assert tracker.observe("inside", CLIENT, SERVER, start + 8 * milli, exporter="access", **flow).duplicate


def test_two_flows_a_second_apart_are_two_on_either_side_of_a_translation():
    # The first is counted inside and repeated outside, which does not make the second, inside, a repeat of that.
    tracker = FlowStitchTracker()
    flow = {"src_port": 50000, "dst_port": 443, "one_way": True}
    counted = []

    for start in (0, NS_PER_SECOND):
        counted.append(
            tracker.observe("inside", CLIENT, SERVER, start, exporter="gateway", alias="outside", **flow).counted)
        counted.append(tracker.observe("outside", "198.51.100.1", SERVER, start + 9, exporter="border", **flow).counted)

    assert counted == [True, False, True, False]


def test_a_translated_reply_does_not_make_its_request_a_repeat():
    # The gateway's record of the reply is keyed on the outside tuple and translated to the inside one.
    tracker = FlowStitchTracker()
    answer = tracker.observe("outside",
                             SERVER,
                             "198.51.100.1",
                             5,
                             exporter="gateway",
                             src_port=443,
                             dst_port=61000,
                             one_way=True,
                             alias="inside")

    assert answer.role == RESPONDER
    assert tracker.observe("inside", CLIENT, SERVER, 10, exporter="access", src_port=50000, dst_port=443,
                           one_way=True).counted


def test_a_record_from_an_earlier_connection_does_not_end_the_current_one():
    # REGRESSION: it replaced the connection being reported, whose next copy was then counted again.
    tracker = FlowStitchTracker()
    request(tracker, 10_000)

    assert request(tracker, 100).counted
    assert request(tracker, 10_000.01, exporter="core").duplicate


def test_a_record_from_an_earlier_connection_is_not_read_against_the_current_one():
    # The same two ports two hours before, when the other end opened the connection.
    tracker = FlowStitchTracker()
    now = 7200
    request(tracker, now)
    earlier = tracker.observe(f"{CLIENT}:50000", SERVER, CLIENT, 0, exporter="access", src_port=53, dst_port=50000)

    assert earlier.counted


def test_unmatched_replies_are_bounded_and_a_fast_scan_is_still_found_out():
    tracker = FlowStitchTracker()

    for index in range(3000):
        reply(tracker, index / 100, client=f"10.1.{index // 250}.{index % 250}", one_way=True)

    assert len(tracker._unmatched[SERVER]) == 1024  # pylint: disable=protected-access
    assert reply(tracker, 95, client="10.2.0.1", one_way=True).counted


def test_memory_is_bounded():
    tracker = FlowStitchTracker(max_connections=10, max_sources=5)

    for index in range(1000):
        tracker.observe(f"k{index}", f"10.1.0.{index % 250}", CLIENT, index, src_port=53, dst_port=50000, one_way=True)

    assert len(tracker._conversations) == 10  # pylint: disable=protected-access
    assert len(tracker._unmatched) == 5  # pylint: disable=protected-access


def test_the_tracker_resumes_where_it_stopped():
    tracker = FlowStitchTracker()
    request(tracker, 0)
    resumed = FlowStitchTracker.from_state(tracker.to_state())

    assert request(resumed, 0.02, exporter="core").duplicate
    assert reply(resumed, 0.03).role == RESPONDER


@pytest.mark.parametrize("bound, value",
                         [("idle_ns", 0), ("max_connections", 0), ("max_sources", 0), ("tolerance_ns", -1),
                          ("grace_ns", -1), ("max_unanswered", -1)])
def test_a_bound_that_cannot_be_met_is_refused(bound: str, value: int):
    with pytest.raises(ValueError, match=bound):
        FlowStitchTracker(**{bound: value})
