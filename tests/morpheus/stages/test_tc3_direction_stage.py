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

from morpheus.config import Config
from morpheus.messages import MessageMeta
from morpheus.stages.telemetry.tc3_direction_stage import TC3DirectionStage
from morpheus.stages.telemetry.tc3_reach_stage import TC3ReachStage
from morpheus.utils.type_utils import get_df_class

NETWORKS = [
    {
        "cidr": "10.0.0.0/24", "zone": "workstations"
    },
    {
        "cidr": "10.0.1.0/24", "zone": "servers"
    },
    {
        "cidr": "2001:db8:40::/48", "zone": "servers"
    },
]


def run(config: Config, rows: dict, *stages) -> pd.DataFrame:
    message = MessageMeta(get_df_class(config.execution_mode)(rows))

    for stage in stages:
        message = stage.on_data(message)

    df = message.copy_dataframe()

    return df.to_pandas() if hasattr(df, "to_pandas") else df


def values(frame: pd.DataFrame, column: str) -> list:
    return [None if pd.isna(value) else value for value in frame[column]]


def flows() -> dict:
    return {
        "src_ip": ["10.0.0.5", "10.0.0.5", "8.8.8.8", "10.0.0.5", "10.0.0.5", "nowhere"],
        "dst_ip": ["10.0.1.9", "10.0.0.6", "10.0.1.9", "8.8.8.8", "2001:db8:40::9", "10.0.0.5"],
    }


@pytest.mark.gpu_and_cpu_mode
def test_each_flow_says_which_way_it_runs_and_between_what(config: Config):
    result = run(config, flows(), TC3DirectionStage(config, estate_networks=NETWORKS))

    assert values(result, "traffic_direction") == [
        "east_west", "east_west", "north_south_in", "north_south_out", "east_west", None
    ]
    assert values(result, "src_zone") == ["workstations", "workstations", None, "workstations", "workstations", None]
    assert values(result, "dst_zone") == ["servers", "workstations", "servers", None, "servers", "workstations"]
    assert values(result, "crosses_zones") == [True, False, None, None, True, None]
    assert values(result, "dst_is_estate") == [True, True, True, False, True, True]
    assert set(result["direction_basis"]) == {"estate_networks"}


@pytest.mark.gpu_and_cpu_mode
def test_a_reply_runs_the_way_its_connection_did(config: Config):
    rows = {
        "src_ip": ["8.8.8.8", "10.0.1.9"], "dst_ip": ["10.0.1.9", "8.8.8.8"], "flow_role": ["initiator", "responder"]
    }
    result = run(config, rows, TC3DirectionStage(config, estate_networks=NETWORKS))

    assert values(result, "traffic_direction") == ["north_south_in", "north_south_in"]
    # The zones stay with the addresses they describe.
    assert values(result, "src_zone") == [None, "servers"] and values(result, "dst_zone") == ["servers", None]
    del rows["flow_role"]
    assert values(run(config, rows, TC3DirectionStage(config, estate_networks=NETWORKS)),
                  "traffic_direction") == ["north_south_in", "north_south_out"]


@pytest.mark.gpu_and_cpu_mode
def test_a_forwarded_port_leads_to_the_machine_behind_it(config: Config):
    # REGRESSION: the firewall's record of a port forward names a public address nobody put on the list, so the flow ran
    # between two strangers, and the workstation that answered was nowhere on it. The second row is its reply and the
    # third was not translated.
    rows = {
        "src_ip": ["8.8.8.8", "10.0.0.5", "8.8.8.8"],
        "dst_ip": ["198.18.41.1", "8.8.8.8", "10.0.1.9"],
        "dst_port": [13389, 40000, 443],
        "nat_dst_ip": ["10.0.0.5", None, None],
        "nat_dst_port": [3389, None, None],
        "flow_role": ["initiator", "responder", "initiator"],
    }
    result = run(config, rows, TC3DirectionStage(config, estate_networks=NETWORKS))

    assert values(result, "traffic_direction") == ["north_south_in"] * 3
    assert values(result, "dst_reached_ip") == ["10.0.0.5", "8.8.8.8", "10.0.1.9"]
    assert values(result, "dst_reached_port") == [3389, 40000, 443]
    assert values(result, "dst_zone") == ["workstations", None, "servers"]
    assert values(result, "dst_is_estate") == [True, False, True]

    # Nothing about where the record says it went is changed, and a port forwarded unchanged is the port it was.
    assert values(result, "dst_ip") == rows["dst_ip"] and values(result, "dst_port") == rows["dst_port"]
    rows["nat_dst_port"] = [None] * 3
    assert values(run(config, rows, TC3DirectionStage(config, estate_networks=NETWORKS)),
                  "dst_reached_port") == rows["dst_port"]


@pytest.mark.gpu_and_cpu_mode
def test_a_reply_to_a_translated_client_runs_the_way_the_client_opened_it(config: Config):
    # As an outside interface reports it: from the server, to the address the estate shares, translated back.
    rows = {"src_ip": ["8.8.8.8"], "dst_ip": ["198.18.41.1"], "nat_dst_ip": ["10.0.0.5"], "flow_role": ["responder"]}
    result = run(config, rows, TC3DirectionStage(config, estate_networks=NETWORKS))

    assert values(result, "traffic_direction") == ["north_south_out"]
    assert values(result, "dst_reached_port") == [None]


@pytest.mark.gpu_and_cpu_mode
def test_without_a_list_the_answer_says_it_is_a_guess(config: Config):
    result = run(config, flows(), TC3DirectionStage(config))

    assert set(result["direction_basis"]) == {"private_ranges"}
    # What the guess gets wrong: the estate's own IPv6 servers are outside.
    assert values(result, "traffic_direction")[4] == "north_south_out"


@pytest.mark.gpu_and_cpu_mode
def test_reach_measures_the_estate_and_not_what_looks_private(config: Config):
    # REGRESSION: an IPv6 scan inside the estate had an internal proportion of zero and could not reach R-B-L3-001.
    rows = {
        "src_ip": ["2001:db8:40::5"] * 20,
        "dst_ip": [f"2001:db8:40::{index:x}" for index in range(16, 36)],
        "event_time": [10**18 + index * 10**9 for index in range(20)],
    }
    direction = TC3DirectionStage(config, estate_networks=NETWORKS)
    told = run(config, rows, direction, TC3ReachStage(config, internal_column="dst_is_estate"))

    assert float(told["internal_dst_ratio"].iloc[-1]) == 1.0
    assert float(run(config, rows, TC3ReachStage(config))["internal_dst_ratio"].iloc[-1]) == 0.0


@pytest.mark.gpu_and_cpu_mode
def test_a_service_is_new_to_a_source_once(config: Config):
    rows = {
        "src_ip": ["10.0.0.5"] * 6,
        "dst_ip": ["10.0.1.1", "10.0.1.2", "10.0.1.3", "8.8.8.8", "10.0.1.3", "10.0.0.9"],
        "protocol": ["tcp"] * 6,
        "dst_port": [443, 443, 3389, 3389, 3389, 3389],
        "event_time": [10**18 + index * 10**9 for index in range(6)],
    }
    services = ["dst_zone", "protocol", "dst_port"]
    result = run(config,
                 rows,
                 TC3DirectionStage(config, estate_networks=NETWORKS),
                 TC3ReachStage(config, service_columns=services))

    # The first flow has no history to be new against. Remote desktop into the servers is new, once; outside the estate
    # there is no zone and no question; and the same port into another zone is another service.
    assert values(result, "dst_service_first_seen") == [None, False, True, None, False, True]
    assert run(config, rows, TC3ReachStage(config))["dst_service_first_seen"].isna().all()


@pytest.mark.gpu_and_cpu_mode
def test_a_list_with_host_bits_is_refused(config: Config):
    with pytest.raises(ValueError, match="not a network"):
        TC3DirectionStage(config, estate_networks=[{"cidr": "10.0.0.5/24"}])
