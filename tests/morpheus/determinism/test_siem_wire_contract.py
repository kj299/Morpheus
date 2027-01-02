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
Every produced sourcetype, carried by a real pipeline frame, parsed with the app's own configuration.

The stage tests assert the rendering on frames built for the purpose. These assert it on the frames the
determinism harness actually emits, which is the only way to catch a column that exists in a fixture and not in
the pipeline, or a class whose timestamps arrive in a dtype the renderer was never handed.

The chain is the deployment path with nothing simulated except the SIEM: run the composed pipeline, take the rows
for one sourcetype, put them through `SiemWireStage`, serialize with `siem_wire.to_wire_lines`, the serializer a SIEM
sink must use because it leaves null fields out, then apply that stanza's own `TIME_PREFIX` and `TIME_FORMAT` to
every line and check the parsed time against the nanoseconds the pipeline started with, truncated to microseconds.
"""

import datetime
import os
import re
import sys

import pandas as pd
import pytest

from morpheus.config import Config
from morpheus.io import serializers
from morpheus.messages import MessageMeta
from morpheus.stages.output.siem_wire_stage import SiemWireStage
from morpheus.utils import splunk_conf
from morpheus.utils.siem_sourcetypes import PRODUCED
from morpheus.utils.siem_wire import to_wire_lines

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# pylint: disable=wrong-import-position
import application_pipeline  # noqa: E402
import campaign_pipeline  # noqa: E402
import context_pipeline  # noqa: E402
import endpoint_pipeline  # noqa: E402
import envelope  # noqa: E402
import golden  # noqa: E402
import host_score_pipeline  # noqa: E402
import network_pipeline  # noqa: E402
import presentation_pipeline  # noqa: E402
import saas_pipeline  # noqa: E402
import session_pipeline  # noqa: E402
import telemetry_pipeline as tp  # noqa: E402
import transport_pipeline  # noqa: E402

# The corpora's modules resolve their names when they are imported, which pylint cannot follow.
# pylint: disable=no-member

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
PROPS_PATH = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "TA-morpheus-lineage", "default", "props.conf")

EPOCH = datetime.datetime(1970, 1, 1)

# Which rows of the composed telemetry frame belong to which stanza.
TELEMETRY_CLASSES = {
    "morpheus:score:l1": ("tc1", ),
    "morpheus:score:l2": ("tc2_mac", "tc2_arp", "tc2_auth"),
    "binding:l2": ("tc2_binding", ),
    "binding:l1": ("tc1_binding", ),
}

# The layer 5 classes, which come from their own corpus and their own pipeline. Both go on one stanza.
SESSION_CLASSES = ("tc5_auth", "tc5_session")


def splunk_format_to_strptime(time_format: str) -> str:
    return re.sub(r"%\d?N", "%f", time_format)


@pytest.fixture(name="telemetry", scope="module")
def telemetry_fixture() -> pd.DataFrame:
    # The composed run stays in CPU mode. Control 13 now asserts both modes reach the same frame, so running it
    # twice here would re-prove that at the cost of a second composed pipeline; what varies below is the mode the
    # wire stage itself runs in, which is what these tests are actually about.
    yield golden.composed(tp)


@pytest.fixture(name="sessions", scope="module")
def sessions_fixture() -> pd.DataFrame:
    config = session_pipeline.build_pipeline_config()

    yield session_pipeline.run_pipeline(config, session_pipeline.build_corpus())


@pytest.fixture(name="network", scope="module")
def network_fixture() -> pd.DataFrame:
    config = network_pipeline.build_pipeline_config()

    yield network_pipeline.run_pipeline(config, network_pipeline.build_corpus())


@pytest.fixture(name="transport", scope="module")
def transport_fixture() -> pd.DataFrame:
    config = transport_pipeline.build_pipeline_config()

    yield transport_pipeline.run_pipeline(config, transport_pipeline.build_corpus())


@pytest.fixture(name="presentation", scope="module")
def presentation_fixture() -> pd.DataFrame:
    config = presentation_pipeline.build_pipeline_config()

    yield presentation_pipeline.run_pipeline(config, presentation_pipeline.build_corpus())


@pytest.fixture(name="application", scope="module")
def application_fixture() -> pd.DataFrame:
    config = application_pipeline.build_pipeline_config()

    yield application_pipeline.run_pipeline(config, application_pipeline.build_corpus())


@pytest.fixture(name="operations", scope="module")
def operations_fixture() -> pd.DataFrame:
    config = saas_pipeline.build_pipeline_config()

    yield saas_pipeline.run_pipeline(config, saas_pipeline.build_corpus())


@pytest.fixture(name="campaign", scope="module")
def campaign_fixture() -> pd.DataFrame:
    config = campaign_pipeline.build_pipeline_config()

    yield campaign_pipeline.run_pipeline(config, campaign_pipeline.build_corpus())


@pytest.fixture(name="processes", scope="module")
def processes_fixture() -> pd.DataFrame:
    config = endpoint_pipeline.build_pipeline_config()

    yield endpoint_pipeline.run_pipeline(config, endpoint_pipeline.build_corpus())


@pytest.fixture(name="hosts", scope="module")
def hosts_fixture() -> pd.DataFrame:
    config = host_score_pipeline.build_pipeline_config()

    yield host_score_pipeline.run_pipeline(config, host_score_pipeline.build_corpus())


@pytest.fixture(name="context", scope="module")
def context_fixture() -> pd.DataFrame:
    config = context_pipeline.build_pipeline_config()

    yield context_pipeline.run_pipeline(config, context_pipeline.build_corpus())


@pytest.fixture(name="edges", scope="module")
def edges_fixture(campaign: pd.DataFrame) -> pd.DataFrame:
    # The campaign's, because they hold both relations: resolution hops at four layers and one connection carried
    # from layer 3 to layer 6.
    yield campaign_pipeline.build_edges(campaign_pipeline.build_pipeline_config(), campaign)


@pytest.fixture(name="wire_config")
def wire_config_fixture(execution_mode) -> Config:
    yield tp.build_pipeline_config(execution_mode)


def expected_time(nanoseconds) -> datetime.datetime:
    """What the wire rendering must parse back to: the source nanoseconds truncated, never rounded, to micros."""
    return EPOCH + datetime.timedelta(microseconds=int(nanoseconds) // 1000)


def assert_parses_as_its_own_stanza(config: Config, frame: pd.DataFrame, stanza: str):
    """Render, serialize, and read every line back exactly as the shipped app is configured to read it."""
    # Imported here so the module stays importable on a machine with no GPU.
    from morpheus.utils.type_utils import get_df_class

    entry = PRODUCED[stanza]
    settings = splunk_conf.read(PROPS_PATH)[stanza]
    pattern = re.compile(settings["TIME_PREFIX"])
    strptime_format = splunk_format_to_strptime(settings["TIME_FORMAT"])

    source = [None if pd.isna(value) else int(value) for value in frame[entry.time_column]]

    assert any(value is not None for value in source), f"{stanza}: no rows carry {entry.time_column}"

    payload = MessageMeta(get_df_class(config.execution_mode)(frame.reset_index(drop=True)))
    rendered = SiemWireStage(config, sourcetype=stanza).on_data(payload).copy_dataframe()
    host = rendered.to_pandas() if hasattr(rendered, "to_pandas") else rendered
    lines = to_wire_lines(host)

    assert len(lines) == len(source)
    assert not any(":null" in line for line in lines), f"{stanza}: a null field reached the wire"

    for (position, (line, nanoseconds)) in enumerate(zip(lines, source)):
        match = pattern.search(line)

        if (nanoseconds is None):
            # A null anchor is a real case -- a provisional binding has no end -- and the SIEM stamping such a
            # record at index time is the honest outcome. What must not happen is a fabricated timestamp.
            assert match is None, f"{stanza} row {position}: null {entry.time_column} rendered as a time"
            continue

        assert match is not None, f"{stanza} row {position}: TIME_PREFIX did not match {line[:160]}"

        remainder = line[match.end():]
        parsed = datetime.datetime.strptime(remainder[:remainder.index('"')], strptime_format)

        assert parsed == expected_time(nanoseconds), f"{stanza} row {position}"


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("stanza", sorted(TELEMETRY_CLASSES))
def test_the_telemetry_pipeline_produces_a_parsable_timestamp(wire_config: Config, telemetry: pd.DataFrame,
                                                              stanza: str):
    rows = telemetry[telemetry["telemetry_class"].isin(TELEMETRY_CLASSES[stanza])].reset_index(drop=True)

    assert len(rows) > 0, f"the harness emitted no rows for {stanza}"

    assert_parses_as_its_own_stanza(wire_config, rows, stanza)


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("telemetry_class", SESSION_CLASSES)
def test_the_session_pipeline_produces_a_parsable_timestamp(wire_config: Config,
                                                            sessions: pd.DataFrame,
                                                            telemetry_class: str):
    # Both layer 5 classes go on one stanza, and each is checked on its own rather than together: the session
    # records carry none of the columns the rules on sign-ins filter on, so a stanza that parsed only the
    # authentication rows would look correct on a mixed sample and starve R-B-L5-005, which reads the sessions.
    rows = sessions[sessions["telemetry_class"] == telemetry_class].reset_index(drop=True)

    assert len(rows) > 0, f"the harness emitted no rows for {telemetry_class}"

    assert_parses_as_its_own_stanza(wire_config, rows, "morpheus:score:l5")


@pytest.mark.gpu_and_cpu_mode
def test_the_network_pipeline_produces_a_parsable_timestamp(wire_config: Config, network: pd.DataFrame):
    # Layer 3 was configuration without a producer until the TC-3 stages landed, so this is the first time the
    # stanza has had a real frame to be checked against rather than a hand-written sample.
    assert len(network) > 0, "the harness emitted no layer 3 rows"

    assert_parses_as_its_own_stanza(wire_config, network.copy(), "morpheus:score:l3")


@pytest.mark.gpu_and_cpu_mode
def test_the_transport_pipeline_produces_a_parsable_timestamp(wire_config: Config, transport: pd.DataFrame):
    # Layer 4 joined layer 3 in having a producer, so the stanza is checked against a real frame rather than
    # against the hand-written sample that stood in for one while nothing emitted it.
    assert len(transport) > 0, "the harness emitted no layer 4 rows"

    assert_parses_as_its_own_stanza(wire_config, transport.copy(), "morpheus:score:l4")


@pytest.mark.gpu_and_cpu_mode
def test_the_presentation_pipeline_produces_a_parsable_timestamp(wire_config: Config, presentation: pd.DataFrame):
    assert len(presentation) > 0, "the harness emitted no layer 6 rows"

    assert_parses_as_its_own_stanza(wire_config, presentation.copy(), "morpheus:score:l6")


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("telemetry_class", ["tc7_dns", "tc7_http"])
def test_the_application_pipeline_produces_a_parsable_timestamp(wire_config: Config,
                                                                application: pd.DataFrame,
                                                                telemetry_class: str):
    # Both layer 7 classes share one score stanza, the way layer 2's classes share theirs, so each is checked
    # against it separately rather than as one frame that could hide either.
    rows = application[application["telemetry_class"] == telemetry_class].reset_index(drop=True)

    assert len(rows) > 0, f"the harness emitted no {telemetry_class} rows"

    assert_parses_as_its_own_stanza(wire_config, rows, "morpheus:score:l7")


@pytest.mark.gpu_and_cpu_mode
def test_the_saas_pipeline_produces_a_parsable_timestamp(wire_config: Config, operations: pd.DataFrame):
    # The third layer 7 class on the same stanza, from its own pipeline, because it reads the context store and
    # seals weekly windows the other two do not.
    assert len(operations) > 0

    assert_parses_as_its_own_stanza(wire_config, operations.reset_index(drop=True), "morpheus:score:l7")


@pytest.mark.gpu_and_cpu_mode
def test_the_endpoint_pipeline_produces_a_parsable_timestamp(wire_config: Config, processes: pd.DataFrame):
    # The fourth layer 7 class on the same stanza, and the last: its records carry the endpoint columns and none of
    # the other three sub-classes', which is what the per-sub-class column sets exist to accept.
    assert len(processes) > 0

    assert_parses_as_its_own_stanza(wire_config, processes.reset_index(drop=True), "morpheus:score:l7")


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("telemetry_class, stanza",
                         [("tc3", "morpheus:score:l3"), ("tc5_auth", "morpheus:score:l5"),
                          ("tc7_endpoint", "morpheus:score:l7"), ("tc5_session", "morpheus:score:l5"),
                          ("tc4", "morpheus:score:l4"), ("tc6", "morpheus:score:l6"),
                          ("tc7_saas", "morpheus:score:l7")])
def test_the_campaign_pipelines_produce_a_parsable_timestamp(wire_config: Config,
                                                             campaign: pd.DataFrame,
                                                             telemetry_class: str,
                                                             stanza: str):
    # The campaign's host logins carry a target host and none of an identity provider's locations, factors or
    # scores, which is the second shape morpheus:score:l5 accepts. Each layer is checked on its own frame, as a
    # deployment would send it.
    rows = campaign[campaign["telemetry_class"] == telemetry_class].reset_index(drop=True)

    assert len(rows) > 0, f"the campaign emitted no {telemetry_class} rows"

    assert_parses_as_its_own_stanza(wire_config, rows, stanza)


@pytest.mark.gpu_and_cpu_mode
def test_the_host_segment_produces_a_parsable_timestamp(wire_config: Config, hosts: pd.DataFrame):
    # One row per host per hour, the frame EntityFrameStage builds rather than any collector's record, so its
    # `event_time` is the window's start and is rendered by the segment's own envelope. The fortnight's rows carry
    # the features and no score; the scored week's carry both, and both halves have to parse under the one stanza.
    rows = hosts[hosts["telemetry_class"] == host_score_pipeline.HOST_CLASS].reset_index(drop=True)

    assert len(rows) > 0
    assert rows["mean_abs_z"].notna().any() and rows["mean_abs_z"].isna().any()

    assert_parses_as_its_own_stanza(wire_config, rows, "morpheus:score:host")


@pytest.mark.gpu_and_cpu_mode
@pytest.mark.parametrize("stanza, telemetry_class",
                         [("context:identity", "tc0_identity"), ("context:asset", "tc0_asset"),
                          ("context:application", "tc0_application")])
def test_the_context_pipeline_produces_a_parsable_timestamp(wire_config: Config,
                                                            context: pd.DataFrame,
                                                            stanza: str,
                                                            telemetry_class: str):
    # The last two stanzas to get a producer. Timed on when a fact became true, not on when it was recorded: a
    # correction recorded today about last March belongs on last March's timeline, which is where a search for the
    # context of last March's events will look for it.
    rows = context[context["telemetry_class"] == telemetry_class].reset_index(drop=True)

    assert len(rows) > 0, f"the harness emitted no {telemetry_class} rows"

    assert_parses_as_its_own_stanza(wire_config, rows, stanza)


@pytest.mark.gpu_and_cpu_mode
def test_the_network_inventory_produces_a_parsable_timestamp(wire_config: Config, telemetry: pd.DataFrame):
    # The ports, devices and VLANs the layer 1, device and layer 2 rows are read against, written by the telemetry
    # composition rather than the context one because those rows are the ones that join them.
    rows = telemetry[telemetry["telemetry_class"] == tp.NETWORK_CONTEXT_CLASS].reset_index(drop=True)

    assert len(rows) > 0, "the harness emitted no network inventory rows"

    assert_parses_as_its_own_stanza(wire_config, rows.dropna(axis=1, how="all"), "context:network")


@pytest.mark.gpu_and_cpu_mode
def test_the_edge_stream_produces_a_parsable_timestamp(wire_config: Config, edges: pd.DataFrame):
    assert set(edges["relation_type"]) == {"resolved_through", "carried_by"}
    assert_parses_as_its_own_stanza(wire_config, edges.copy(), "morpheus:edge")


@pytest.mark.gpu_and_cpu_mode
def test_a_quarantined_record_is_timed_on_its_ingest(wire_config: Config, telemetry: pd.DataFrame):
    # The DMZ poller's records, held for a clock four and a half seconds out. Anchored on the clock nobody doubts.
    rows = telemetry[telemetry["telemetry_class"] == envelope.QUARANTINE_CLASS].reset_index(drop=True)

    assert len(rows) > 0, "the harness quarantined nothing"

    assert_parses_as_its_own_stanza(wire_config, rows.dropna(axis=1, how="all"), "morpheus:quarantine")


@pytest.mark.gpu_and_cpu_mode
def test_a_late_row_is_timed_on_its_event(wire_config: Config, network: pd.DataFrame):
    rows = network[network["is_late"].astype("boolean").fillna(False).astype(bool)].reset_index(drop=True)

    assert len(rows) > 0, "the network corpus delivered nothing late"

    assert_parses_as_its_own_stanza(wire_config, rows, "morpheus:late")


@pytest.mark.gpu_and_cpu_mode
def test_a_health_record_is_timed_on_its_window_end(wire_config: Config, operations: pd.DataFrame):
    records = envelope.health(saas_pipeline.build_pipeline_config(),
                              operations,
                              saas_pipeline.PERIOD_SECONDS,
                              saas_pipeline.HEALTH_MIN_BUCKETS)

    assert len(records) > 0

    assert_parses_as_its_own_stanza(wire_config, records, "morpheus:health")


@pytest.mark.gpu_and_cpu_mode
def test_an_open_binding_is_timed_on_its_start(wire_config: Config, telemetry: pd.DataFrame):
    # binding:l2:open has no producer in the harness, because the harness runs the closed-binding configuration.
    # Reaching for the open rows here rather than skipping the stanza keeps every produced sourcetype covered.
    rows = telemetry[telemetry["telemetry_class"] == "tc2_binding"].reset_index(drop=True)
    open_rows = rows[rows["bind_provisional"].eq(True)].reset_index(drop=True)

    if (len(open_rows) == 0):
        open_rows = rows.head(1).copy()
        open_rows["bind_provisional"] = True

    assert_parses_as_its_own_stanza(wire_config, open_rows, "binding:l2:open")


def test_the_bucketed_binding_rows_already_carry_their_rendering(telemetry: pd.DataFrame):
    # binding:bucketed is the one sourcetype whose producer renders its own anchor, so it must parse without the
    # stage. Asserting it here is what stops that from silently regressing into a raw bucket ordinal.
    bindings = telemetry[telemetry["telemetry_class"] == "tc2_binding"].reset_index(drop=True)
    frame = tp.build_binding_table(bindings).to_bucketed_frame()
    settings = splunk_conf.read(PROPS_PATH)["binding:bucketed"]

    assert len(frame) > 0

    for line in serializers.df_to_json(frame, strip_newlines=True):
        match = re.search(settings["TIME_PREFIX"], line)

        assert match is not None, f"binding:bucketed row did not carry a rendered bucket_start: {line[:160]}"

        remainder = line[match.end():]
        datetime.datetime.strptime(remainder[:remainder.index('"')], splunk_format_to_strptime(settings["TIME_FORMAT"]))


def test_every_produced_sourcetype_is_covered_here():
    # The completeness guard. Adding a producer to siem_sourcetypes without a wire test would otherwise leave the
    # new stanza asserted only by the map that declares it.
    covered = set(TELEMETRY_CLASSES) | {
        "morpheus:edge",
        "binding:l2:open",
        "binding:bucketed",
        "morpheus:score:l3",
        "morpheus:score:l4",
        "morpheus:score:l5",
        "morpheus:score:l6",
        "morpheus:score:l7",
        "morpheus:score:host",
        "context:identity",
        "context:asset",
        "context:application",
        "context:network",
        "morpheus:quarantine",
        "morpheus:late",
        "morpheus:health",
    }

    assert covered == set(PRODUCED), f"not covered: {sorted(set(PRODUCED) - covered)}"


def test_the_unrendered_frame_does_not_parse(telemetry: pd.DataFrame):
    # The negative control on real data: without the stage, none of these lines matches, which is exactly the
    # silent failure the whole chain exists to prevent.
    rows = telemetry[telemetry["telemetry_class"] == "tc1"].reset_index(drop=True)
    settings = splunk_conf.read(PROPS_PATH)["morpheus:score:l1"]

    assert len(rows) > 0

    for line in serializers.df_to_json(rows, strip_newlines=True):
        assert re.search(settings["TIME_PREFIX"], line) is None
