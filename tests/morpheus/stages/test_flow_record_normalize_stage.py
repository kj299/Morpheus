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

from morpheus.messages import MessageMeta
from morpheus.stages.telemetry.flow_record_normalize_stage import OUTPUT_COLUMNS
from morpheus.stages.telemetry.flow_record_normalize_stage import FlowRecordNormalizeStage
from morpheus.utils.tracker_state import from_bytes
from morpheus.utils.tracker_state import to_bytes


def _records(**overrides) -> pd.DataFrame:
    base = {
        "flowStartMilliseconds": [1000, 2000],
        "sourceIPv4Address": ["10.0.0.1", "10.0.0.2"],
        "sourceTransportPort": [49152, 49153],
        "destinationIPv4Address": ["10.0.1.1", "10.0.1.2"],
        "destinationTransportPort": [443, 53],
        "protocolIdentifier": [6, 17],
        "minimumTTL": [64, 128],
        "octetDeltaCount": [100, 74],
        "reverseOctetDeltaCount": [2000, 180],
        "bgpDestinationAsNumber": [64500, 0],
        "exporter_address": ["192.0.2.11", "192.0.2.12"],
        "observation_domain_id": [256, 512],
        "export_time": [1, 2],
        "received_ns": [1_500_000_000, 2_500_000_000],
    }
    base.update(overrides)

    return pd.DataFrame(base)


def _stage(config, **kwargs) -> FlowRecordNormalizeStage:
    return FlowRecordNormalizeStage(config,
                                    collector_id=kwargs.pop("collector_id", "netflow-01"),
                                    tenant_id=kwargs.pop("tenant_id", "corp"),
                                    **kwargs)


@pytest.mark.cpu_mode
def test_a_record_becomes_the_tc3_contract_and_nothing_else(config):
    out = _stage(config, clock_offset_ms=17, exporter_names={"192.0.2.11": "rtr-access-1"}).normalize(_records())

    assert list(out.columns) == list(OUTPUT_COLUMNS)
    assert out.to_dict("records")[0] == {
        "collector_id": "netflow-01",
        "schema_version": "tc3.v1",
        "origin_hash": "10.0.0.1->10.0.1.1",
        "collector_seq": 0,
        "exporter_id": "rtr-access-1:256",
        "event_time": 1_000_000_000,
        "src_ip": "10.0.0.1",
        "src_port": 49152,
        "dst_ip": "10.0.1.1",
        "dst_port": 443,
        "protocol": "tcp",
        "ip_ttl": 64,
        "bytes_out": 100,
        "bytes_in": 2000,
        "bgp_as_dst": "64500",
        "nat_src_ip": None,
        "nat_src_port": None,
        "nat_dst_ip": None,
        "nat_dst_port": None,
        "observed_time": 1_500_000_000,
        "clock_source": "ntp_disciplined",
        "clock_offset_ms": 17,
        "sampling_policy": "full",
        "tenant_id": "corp",
    }


@pytest.mark.cpu_mode
def test_as_zero_is_no_as_and_an_unnamed_exporter_keeps_its_address(config):
    second = _stage(config).normalize(_records()).iloc[1]

    assert second["bgp_as_dst"] is None
    assert second["exporter_id"] == "192.0.2.12:512"
    assert second["protocol"] == "udp"


@pytest.mark.cpu_mode
def test_ipv6_and_an_unnamed_protocol_number(config):
    out = _stage(config).normalize(
        _records(sourceIPv4Address=[None, None],
                 destinationIPv4Address=[None, None],
                 sourceIPv6Address=["2001:db8::1", "2001:db8::2"],
                 destinationIPv6Address=["2001:db8::9", "2001:db8::a"],
                 protocolIdentifier=[132, 89]))

    assert list(out["src_ip"]) == ["2001:db8::1", "2001:db8::2"]
    assert list(out["protocol"]) == ["sctp", "89"]


@pytest.mark.cpu_mode
def test_a_record_without_a_start_is_timed_by_its_export_and_without_addresses_refused(config):
    stage = _stage(config)
    timed = stage.normalize(_records(flowStartMilliseconds=[None, None], received_ns=[None, None]))

    assert list(timed["event_time"]) == [1_000_000_000, 2_000_000_000]
    assert list(timed["observed_time"]) == list(timed["event_time"])

    with pytest.raises(KeyError, match="no source or no destination"):
        stage.normalize(_records(sourceIPv4Address=[None, None]))


@pytest.mark.cpu_mode
def test_the_sequence_continues_across_frames_and_a_restart(config):
    stage = _stage(config, first_seq=10)

    assert list(stage.normalize(_records())["collector_seq"]) == [10, 11]

    resumed = _stage(config)
    resumed.restore_state(from_bytes(to_bytes(stage.checkpoint_state())))

    assert list(resumed.normalize(_records())["collector_seq"]) == [12, 13]


@pytest.mark.cpu_mode
def test_a_translated_flow_carries_both_of_its_tuples(config):
    out = _stage(config).normalize(
        _records(postNATSourceIPv4Address=["198.18.40.1", "10.0.0.2"],
                 postNAPTSourceTransportPort=[61000, 49153],
                 postNATDestinationIPv4Address=["10.0.1.1", "10.0.1.2"],
                 postNAPTDestinationTransportPort=[443, 53]))

    assert out.iloc[0][["src_ip", "src_port", "nat_src_ip",
                        "nat_src_port"]].tolist() == ["10.0.0.1", 49152, "198.18.40.1", 61000]
    # The end that was not translated, and the flow that was not, say nothing.
    assert out[["nat_dst_ip", "nat_dst_port"]].isna().all().all()
    assert out.iloc[1][["nat_src_ip", "nat_src_port"]].isna().all()


@pytest.mark.cpu_mode
@pytest.mark.parametrize("said, turned", [(None, False), (1, False), (2, True), (0, False), (3, False)])
def test_the_source_is_the_end_the_exporter_says_opened_it(config, said, turned: bool):
    record = _stage(config).normalize(_records(biflowDirection=[said, said], bgpSourceAsNumber=[64999, 0])).iloc[0]

    assert record["src_ip"] == ("10.0.1.1" if turned else "10.0.0.1")
    assert record["dst_port"] == (49152 if turned else 443)
    assert record["bytes_out"] == (2000 if turned else 100)
    assert record["bgp_as_dst"] == ("64999" if turned else "64500")
    # The TTL the exporter kept was the other end's.
    assert pd.isna(record["ip_ttl"]) == turned


@pytest.mark.cpu_mode
@pytest.mark.parametrize("said", [0, 3])
def test_where_the_exporter_does_not_say_the_ports_do(config, said: int):
    # A perimeter exporter writes the outside end first: here a web server, answering a client inside.
    out = _stage(config).normalize(
        _records(sourceTransportPort=[443, 40000],
                 destinationTransportPort=[49152, 40001],
                 biflowDirection=[said, said]))

    assert list(out["src_ip"]) == ["10.0.1.1", "10.0.0.2"]


@pytest.mark.cpu_mode
def test_a_collector_must_say_who_it_is(config):
    with pytest.raises(ValueError, match="collector_id and a tenant_id"):
        _stage(config, tenant_id="")

    with pytest.raises(ValueError, match="first_seq"):
        _stage(config, first_seq=-1)


@pytest.mark.cpu_mode
def test_on_data_replaces_the_frame(config):
    out = _stage(config).on_data(MessageMeta(_records()))

    assert list(out.copy_dataframe().columns) == list(OUTPUT_COLUMNS)


@pytest.mark.cpu_mode
def test_a_zero_port_beside_a_template_without_one_is_no_translation(config):
    # REGRESSION: two templates in one batch make the column a float, and 0.0 was a translation to port zero.
    out = _stage(config).normalize(
        _records(postNAPTSourceTransportPort=[0, None], postNAPTDestinationTransportPort=[None, 0]))

    assert out[["nat_src_port", "nat_dst_port"]].isna().all().all()

    moved = _stage(config).normalize(_records(postNAPTSourceTransportPort=[61000, None]))

    assert moved["nat_src_port"].iloc[0] == 61000


def test_a_translation_filled_with_zeros_is_no_translation(config):
    # A template that always carries the elements has something to put in them for a flow nothing translated.
    out = _stage(config).normalize(
        _records(postNATSourceIPv4Address=["0.0.0.0", "0.0.0.0"],
                 postNAPTSourceTransportPort=[0, 0],
                 postNATDestinationIPv6Address=["::", "::"],
                 postNAPTDestinationTransportPort=[0, 0]))

    assert out[["nat_src_ip", "nat_src_port", "nat_dst_ip", "nat_dst_port"]].isna().all().all()
