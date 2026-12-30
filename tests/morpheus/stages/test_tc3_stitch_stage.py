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
from morpheus.messages import ControlMessage
from morpheus.messages import MessageMeta
from morpheus.stages.telemetry.tc3_beacon_stage import TC3BeaconStage
from morpheus.stages.telemetry.tc3_cardinality_stage import TC3CardinalityStage
from morpheus.stages.telemetry.tc3_reach_stage import TC3ReachStage
from morpheus.stages.telemetry.tc3_stitch_stage import TC3StitchStage
from morpheus.utils.community_id import community_id
from morpheus.utils.type_utils import get_df_class

SECOND = 10**9
START = 1_790_000_000 * SECOND


def flow(source: str, destination: str, src_port: int, dst_port: int, at_ns: int, **fields) -> dict:
    return {
        "src_ip": source,
        "dst_ip": destination,
        "src_port": src_port,
        "dst_port": dst_port,
        "event_time": START + at_ns,
        "bytes_out": 500,
        "bytes_in": 900,
        "exporter_id": "rtr-access-1:256",
        "tenant_id": "corp",
        "community_id": community_id(source, destination, 6, src_port, dst_port),
        **fields
    }


def run(config: Config, rows: list, *stages) -> pd.DataFrame:
    message = MessageMeta(get_df_class(config.execution_mode)(rows))

    for stage in stages:
        message = stage.on_data(message)

    df = message.copy_dataframe()

    return df.to_pandas() if hasattr(df, "to_pandas") else df


def beacon(exporters: int) -> list:
    """Forty check-ins five minutes apart, each reported by every router on the path, twenty milliseconds apart."""
    return [
        flow("10.0.0.7",
             "10.0.1.7",
             49152 + index,
             443,
             index * 300 * SECOND + hop * 20_000_000,
             exporter_id=f"rtr-{hop}:1") for index in range(40) for hop in range(exporters)
    ]


@pytest.mark.gpu_and_cpu_mode
def test_a_beacon_two_routers_report_is_still_a_beacon(config: Config):
    # REGRESSION: every interval was followed by one of twenty milliseconds, and the variation went from 0 to 1.
    rows = beacon(exporters=3)
    result = run(config, rows, TC3StitchStage(config), TC3BeaconStage(config, counted_column="flow_counted"))
    counted = result[result["flow_counted"].astype(bool)]

    assert len(counted) == 40 and result["flow_duplicate"].astype(bool).sum() == 80
    assert float(counted["flow_interval_cv"].iloc[-1]) < 0.01
    assert result.loc[~result["flow_counted"].astype(bool), "flow_interval_cv"].isna().all()
    # The control: counting every record hides it.
    assert float(run(config, rows, TC3BeaconStage(config))["flow_interval_cv"].iloc[-1]) > 0.5


@pytest.mark.gpu_and_cpu_mode
def test_a_server_answering_its_clients_has_not_reached_them(config: Config):
    # REGRESSION: with one record a direction, a DNS server with three hundred clients had a fan-out of three hundred.
    rows = []

    for index in range(300):
        client = f"10.0.{index // 200}.{index % 200 + 1}"
        ends = [
            flow(client, "10.0.9.9", 40000 + index, 53, index * SECOND, bytes_in=None),
            flow("10.0.9.9", client, 53, 40000 + index, index * SECOND, bytes_in=None)
        ]
        # Both start in one millisecond, and either can sort first.
        rows += ends if index % 2 == 0 else ends[::-1]

    result = run(config, rows, TC3StitchStage(config), TC3CardinalityStage(config, counted_column="flow_counted"))
    answers = result[result["src_ip"] == "10.0.9.9"]
    asked = result[result["src_ip"] != "10.0.9.9"]

    assert set(answers["flow_role"]) == {"responder"} and answers["dsts_per_src"].isna().all()
    assert set(asked["flow_role"]) == {"initiator"} and int(asked["srcs_per_dst"].max()) == 300
    assert int(run(config, rows, TC3CardinalityStage(config))["dsts_per_src"].max()) == 300


@pytest.mark.gpu_and_cpu_mode
def test_a_scan_is_counted_in_full(config: Config):
    rows = [flow("10.0.0.66", f"10.0.1.{index}", 50000, 445, index * SECOND, bytes_in=None) for index in range(1, 80)]
    result = run(config, rows, TC3StitchStage(config), TC3CardinalityStage(config, counted_column="flow_counted"))

    assert int(result["dsts_per_src"].max()) == 79


@pytest.mark.gpu_and_cpu_mode
def test_two_tenants_with_one_tuple_are_two_flows(config: Config):
    rows = [
        flow("10.0.0.5", "10.0.0.9", 50000, 443, 0, exporter_id=f"rtr-{name}:1", tenant_id=name)
        for name in ("north", "south")
    ]

    assert not run(config, rows, TC3StitchStage(config, scope_columns=["tenant_id"]))["flow_duplicate"].any()
    assert run(config, rows, TC3StitchStage(config))["flow_duplicate"].astype(bool).tolist() == [False, True]


@pytest.mark.gpu_and_cpu_mode
def test_a_row_nothing_can_be_matched_to_is_counted_and_has_no_role(config: Config):
    rows = [flow("10.0.0.5", "10.0.0.9", 50000, 443, 0), flow("10.0.0.5", "10.0.0.9", 50000, 443, 0, community_id=None)]
    result = run(config, rows, TC3StitchStage(config))

    assert result["flow_role"].isna().tolist() == [False, True]
    assert result["flow_counted"].astype(bool).all()


@pytest.mark.gpu_and_cpu_mode
def test_a_stage_told_to_leave_rows_out_refuses_to_guess_which(config: Config):
    with pytest.raises(KeyError, match="Place TC3StitchStage before it"):
        run(config, beacon(1), TC3BeaconStage(config, counted_column="flow_counted"))


@pytest.mark.gpu_and_cpu_mode
def test_one_ipv6_address_spelled_two_ways_is_one_address(config: Config):
    # REGRESSION: the Community ID reads the address and the source was compared as text, so the second exporter's copy
    # of a flow was the other end's reply and its direction was turned round.
    (short, spelled) = ("2001:db8:41::5", "2001:DB8:0041:0:0:0:0:5")
    result = run(config,
                 [
                     flow(short, "2001:db8:42::7", 50000, 443, 0),
                     flow(spelled, "2001:db8:42::7", 50000, 443, 5_000_000, exporter_id="rtr-core-1:256")
                 ],
                 TC3StitchStage(config))

    assert list(result["flow_role"]) == ["initiator", "initiator"]
    assert list(result["flow_duplicate"]) == [False, True]


@pytest.mark.gpu_and_cpu_mode
def test_a_server_behind_a_translation_has_the_clients_it_has(config: Config):
    # REGRESSION: the gateway's address was a second source of every connection it translated.
    outside = community_id("198.51.100.1", "10.0.1.7", 6, 61000, 443)
    rows = [
        flow("10.0.0.7", "10.0.1.7", 50000, 443, 0, community_id_translated=None),
        flow("10.0.0.7", "10.0.1.7", 50000, 443, 3_000_000, exporter_id="fw-1:1", community_id_translated=outside),
        flow("198.51.100.1",
             "10.0.1.7",
             61000,
             443,
             6_000_000,
             exporter_id="rtr-border-1:256",
             community_id_translated=None)
    ]
    result = run(config,
                 rows,
                 TC3StitchStage(config, scope_columns=["tenant_id"]),
                 TC3CardinalityStage(config, counted_column="flow_counted"))

    assert list(result["flow_counted"]) == [True, False, False]
    assert result["srcs_per_dst"].dropna().max() == 1


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("access_first", [True, False])
def test_a_new_network_is_found_whichever_router_is_first_by_a_millisecond(config: Config, access_first: bool):
    # REGRESSION: an access router carries no routes to the internet and reports no autonomous system. Its copy was the
    # one read whenever its clock was ahead of the border router's, and no network was ever new.
    rows = []

    for (index, asn) in enumerate(["64500", "64500", "64501"]):
        copies = [("rtr-access-1:256", None), ("rtr-border-1:256", asn)]
        rows += [
            flow("10.0.0.7",
                 f"8.8.8.{index}",
                 50000 + index,
                 443,
                 index * 60 * SECOND + hop * 5_000_000,
                 exporter_id=exporter,
                 bgp_as_dst=number) for (hop, (exporter, number)) in enumerate(copies if access_first else copies[::-1])
        ]

    result = run(config,
                 rows,
                 TC3StitchStage(config),
                 TC3ReachStage(config, counted_column="flow_counted", role_column="flow_role"))
    novel = result[result["dst_asn_first_seen"].astype("boolean").fillna(False).astype(bool)]

    assert list(novel["bgp_as_dst"]) == ["64501"]
    assert int(result["internal_dsts_in_window"].notna().sum()) == 3


@pytest.mark.gpu_and_cpu_mode
def test_what_a_server_sent_in_answer_is_not_what_it_uploaded(config: Config):
    rows = [
        flow("10.0.0.7", "10.0.1.7", 50000, 443, 0),
        flow("10.0.1.7", "10.0.0.7", 443, 50000, 1_000_000, bytes_out=9_900_000, bytes_in=999)
    ]
    result = run(config,
                 rows,
                 TC3StitchStage(config),
                 TC3ReachStage(config, counted_column="flow_counted", role_column="flow_role"))

    assert list(result["byte_asymmetry"].isna()) == [False, True]


@pytest.mark.gpu_and_cpu_mode
def test_control_message_and_missing_column(config: Config):
    message = ControlMessage()
    message.payload(MessageMeta(get_df_class(config.execution_mode)(beacon(1)[:2])))

    assert "flow_role" in TC3StitchStage(config).on_data(message).payload().copy_dataframe().columns

    with pytest.raises(KeyError, match="community_id"):
        run(config, [{
            key: value
            for (key, value) in beacon(1)[0].items() if key != "community_id"
        }],
            TC3StitchStage(config))
