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
Control 13's six checks against the composed layer 3 pipeline, and the layer 3 rules' predicates over its corpus.

Layer 3 is the first layer in this fork above 2, and the first whose entity is an address rather than a piece of
hardware or a person. Everything the other harnesses assert about determinism applies here unchanged; what is new
is what the corpus has to prove, which is that each rule fires on the thing it names and stays quiet on the thing
beside it. Both halves are asserted for every rule, because a fan-out rule that also flagged the browser would be
worse than no rule -- volume nobody can triage is how a detection stops being read at all.
"""

import os
import re
import sys

import pandas as pd
import pytest

from morpheus.config import Config
from morpheus.utils.determinism import diff_frames
from morpheus.utils.determinism import frame_digest
from morpheus.utils.flow_stitch import DEFAULT_SERVICE_PORTS
from morpheus.utils.lineage import window_id_from_timestamp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# pylint: disable=wrong-import-position
import golden  # noqa: E402
import network_pipeline as np_  # noqa: E402
from rule_text import compared  # noqa: E402
from rule_text import search  # noqa: E402

# The corpus and composition modules imported above replace themselves in sys.modules with the merged corpus and
# composition, which pylint cannot follow, so every attribute read through them looks missing to it.
# pylint: disable=no-member

FAN_OUT = "R-B-L3-001 - Fan-out expansion"
BEACONING = "R-B-L3-002 - Beaconing"
FAN_IN = "R-B-L3-006 - Fan-in onto a workstation"
UPLOAD = "R-B-L3-007 - First-contact upload"
SWEEP = "R-D-L3-008 - Port sweep"
ADMINISTRATION = "R-B-L3-010 - First administration across zones"
ADMINISTRATION_PORTS = (22, 23, 135, 139, 445, 1433, 3389, 5900, 5985, 5986)
"""R-B-L3-010's ports. The Splunk package's test reads them from the stanza."""

BEACON_CV_THRESHOLD = compared(BEACONING, "flow_interval_cv", "<")
"""R-B-L3-002's own figure, read from its stanza so these tests evaluate the rule rather than something near it.
The search holds the interval and the size to the one ceiling, which `test_the_beacon_ceilings_are_one_figure`
asserts."""

INTERNAL_MAJORITY = compared(FAN_OUT, "internal_dst_ratio", ">")
"""What "predominantly internal" is taken to mean, as R-B-L3-001 states it. The guide does not give a number, and a
rule whose threshold lives only in prose is a rule two people implement differently."""

FAN_OUT_FLOOR = compared(FAN_OUT, "dsts_per_src", ">")
"""The literal R-B-L3-001 shipped with, which it now keeps as a floor beneath the step."""

FAN_IN_FLOOR = int(compared(FAN_IN, "srcs_per_dst", ">="))
"""R-B-L3-006's floor: sources a workstation must be reached by before a step is a finding."""

UPLOAD_FLOOR = compared(UPLOAD, "byte_asymmetry", ">=")
"""R-B-L3-007's floor: bytes out for each byte back."""

SWEEP_PORTS_THRESHOLD = compared(SWEEP, "dst_ports_per_src", ">=")
"""R-D-L3-008's threshold. Not `np_.SWEEP_PORTS`, which is how many ports the corpus's sweeper tries."""


@pytest.fixture(name="corpus", scope="module")
def corpus_fixture() -> dict[str, pd.DataFrame]:
    yield np_.build_corpus()


# One composed run per execution mode, reused by every check in that mode.
_RESULTS: dict = {}


@pytest.fixture(name="pipeline_config")
def pipeline_config_fixture(execution_mode) -> Config:
    yield np_.build_pipeline_config(execution_mode)


@pytest.fixture(name="result")
def result_fixture(pipeline_config: Config, corpus: dict[str, pd.DataFrame]) -> pd.DataFrame:
    mode = pipeline_config.execution_mode

    if (mode not in _RESULTS):
        _RESULTS[mode] = np_.run_pipeline(pipeline_config, corpus)

    yield _RESULTS[mode]


def _for(result: pd.DataFrame, source: str) -> pd.DataFrame:
    return result[result["src_ip"] == source]


def _to(result: pd.DataFrame, destination: str) -> pd.DataFrame:
    return result[result["dst_ip"] == destination]


def _scored(result: pd.DataFrame) -> pd.DataFrame:
    return result[result["event_time"].astype("int64") >= np_.at(0)]


def _history(result: pd.DataFrame) -> pd.DataFrame:
    return result[result["event_time"].astype("int64") < np_.at(0)]


def _scored_window(hour: int) -> int:
    return window_id_from_timestamp(np_.at(hour), np_.PERIOD_SECONDS * np_.NS_PER_SECOND)


def fan_out_expansion(frame: pd.DataFrame) -> pd.DataFrame:
    """R-B-L3-001's predicate, row by row, as the stanza states it."""
    return frame[golden.flags(frame, "src_is_estate") & golden.flags(frame, "dsts_per_src_baseline_mature")
                 & (frame["dsts_per_src_step"] > 0)
                 & (frame["dsts_per_src"] > FAN_OUT_FLOOR) & (frame["internal_dst_ratio"] > INTERNAL_MAJORITY)]


def fan_in_onto_a_workstation(frame: pd.DataFrame) -> pd.DataFrame:
    """R-B-L3-006's predicate."""
    return frame[(frame["dst_ctx_device_role"] == "workstation").fillna(False)
                 & golden.flags(frame, "srcs_per_dst_baseline_mature") & (frame["srcs_per_dst_step"] > 0)
                 & (frame["srcs_per_dst"] >= FAN_IN_FLOOR)
                 & (frame["dst_ip"] == frame["dst_reached_ip"]).fillna(False)]


def first_contact_upload(frame: pd.DataFrame) -> pd.DataFrame:
    """R-B-L3-007's predicate."""
    return frame[golden.flags(frame, "dst_asn_first_seen") & golden.flags(frame, "byte_asymmetry_baseline_mature")
                 & (frame["byte_asymmetry_step"] > 0) & (frame["byte_asymmetry"] >= UPLOAD_FLOOR)]


def port_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    """R-D-L3-008's predicate."""
    return frame[(frame["dst_ports_per_src"] >= SWEEP_PORTS_THRESHOLD) & golden.flags(frame, "src_is_estate")
                 & golden.flags(frame, "dst_is_estate")]


def first_administration(frame: pd.DataFrame) -> pd.DataFrame:
    """R-B-L3-010's predicate."""
    return frame[(frame["direction_basis"] == "estate_networks").fillna(False)
                 & (frame["traffic_direction"] == "east_west").fillna(False) & golden.flags(frame, "crosses_zones")
                 & golden.flags(frame, "dst_service_first_seen") & golden.flags(frame, "dsts_per_src_baseline_mature")
                 & frame["dst_port"].isin(ADMINISTRATION_PORTS)]


def answered_inbound(frame: pd.DataFrame) -> pd.DataFrame:
    """R-D-L3-011's predicate."""
    return frame[(frame["traffic_direction"] == "north_south_in").fillna(False)
                 & (frame["dst_ctx_device_role"] == "workstation").fillna(False)
                 & (frame["bytes_in"] > 0).fillna(False)]


# --- Check 1: the corpus is fixed and shaped like a flow exporter ----------------------------------------------


def test_corpus_is_fixed(corpus: dict[str, pd.DataFrame]):
    again = np_.build_corpus()

    assert set(again) == set(corpus)

    for name in corpus:
        pd.testing.assert_frame_equal(corpus[name], again[name])


def test_corpus_is_shaped_like_a_flow_exporter(corpus: dict[str, pd.DataFrame]):
    flows = corpus[np_.TELEMETRY_CLASS]

    # One record per flow, carrying both directions' byte counts and the fields Part 2 lists as required.
    for column in ("src_ip",
                   "src_port",
                   "dst_ip",
                   "dst_port",
                   "protocol",
                   "ip_ttl",
                   "bytes_out",
                   "bytes_in",
                   "bgp_as_dst"):
        assert column in flows.columns, column

    assert set(np_.ID_COLUMNS) <= set(flows.columns)
    assert flows["collector_seq"].is_monotonic_increasing
    assert flows["event_time"].is_monotonic_increasing

    # A fortnight of history, then four scored hours, so an hourly window has three predecessors, a trajectory has
    # somewhere to go and a host has a fortnight to be measured against.
    first_scored = flows[flows["event_time"] >= np_.at(0)]
    span_hours = (first_scored["event_time"].max() - first_scored["event_time"].min()) / (np_.NS_PER_SECOND * 3600)
    assert span_hours > 3
    assert flows["event_time"].min() < np_.history_at(1, 0)


def test_the_documentation_ranges_are_not_used_for_the_public_internet():
    # The trap this corpus fell into once. `192.0.2.0/24`, `198.51.100.0/24` and `203.0.113.0/24` are reserved
    # for documentation, so the classifier calls them private -- and a corpus built from them reports a browser
    # on the public internet as a host that never left the estate, which is the exact condition R-B-L3-001
    # distinguishes a scan by. The external hosts here are outside those ranges for that reason.
    from morpheus.parsers import ip  # pylint: disable=import-outside-toplevel

    external = pd.Series(list(np_.EXTERNAL_HOSTS) + [np_.BEACON_SERVER])

    assert all(ip.is_global(external))
    assert not any(ip.is_private(external))


# --- Checks 2 through 6: determinism ---------------------------------------------------------------------------


@pytest.mark.gpu_and_cpu_mode
def test_double_run_diff(pipeline_config: Config, corpus: dict[str, pd.DataFrame], result: pd.DataFrame):
    second = np_.run_pipeline(pipeline_config, corpus)

    assert diff_frames(result, second) is None
    assert frame_digest(result) == frame_digest(second)


@pytest.mark.slow
@pytest.mark.gpu_and_cpu_mode
def test_cross_restart_diff(execution_mode, tmp_path):
    outputs = golden.cross_restart_outputs("network", execution_mode, tmp_path)

    assert outputs[0] == outputs[1]


@pytest.mark.gpu_and_cpu_mode
def test_against_golden(result: pd.DataFrame):
    golden.assert_matches_golden("network", np_.render(result))


@pytest.mark.gpu_and_cpu_mode
def test_batch_split_sweep(pipeline_config: Config, corpus: dict[str, pd.DataFrame], result: pd.DataFrame):
    thirds = {name: golden.split(frame, 3) for (name, frame) in corpus.items()}
    by_row = {name: golden.split(frame, len(frame)) for (name, frame) in corpus.items()}

    assert diff_frames(result, np_.run_pipeline(pipeline_config, corpus, batches=thirds)) is None
    assert diff_frames(result, np_.run_pipeline(pipeline_config, corpus, batches=by_row)) is None


@pytest.mark.gpu_and_cpu_mode
def test_permutation_within_windows(pipeline_config: Config, corpus: dict[str, pd.DataFrame], result: pd.DataFrame):
    for seed in (1, 2, 3):
        shuffled = np_.run_pipeline(pipeline_config, golden.permuted(corpus, seed, np_.PERIOD_SECONDS))

        assert diff_frames(result, shuffled) is None, seed


@pytest.mark.gpu_and_cpu_mode
def test_permutation_check_has_teeth(pipeline_config: Config, corpus: dict):
    # The negative control for the check above. Every stage here is cumulative -- a count, a proportion, a
    # rhythm and a reference are all functions of what came before -- so removing the imposed order has to
    # change the answer, or the check is passing over a pipeline that never needed it.
    ordered = np_.run_pipeline(pipeline_config, corpus, impose_order=False)
    shuffled = np_.run_pipeline(pipeline_config, golden.permuted(corpus, 5, np_.PERIOD_SECONDS), impose_order=False)

    assert diff_frames(ordered, shuffled) is not None


# --- The rules, each with the case beside it that must stay quiet -----------------------------------------------


@pytest.mark.cpu_mode
def test_the_scan_fans_out_and_the_browser_does_not(result: pd.DataFrame):
    # R-B-L3-001. Both hosts reach a comparable number of addresses; only one of them reaches them inside the
    # estate, and that is the whole of the difference between a scan and a lunch break.
    scanner = _for(result, np_.SCANNER)
    browser = _for(result, np_.BROWSER)

    assert scanner["dsts_per_src"].max() == np_.SCAN_PER_HOUR[-1]
    assert browser["dsts_per_src"].max() == np_.BROWSE_PER_HOUR[-1]

    assert scanner["internal_dst_ratio"].max() > INTERNAL_MAJORITY
    assert browser["internal_dst_ratio"].max() < INTERNAL_MAJORITY


@pytest.mark.cpu_mode
def test_the_scan_rises_across_windows_and_the_browser_holds_level(result: pd.DataFrame):
    # R-P-L3-005 reads the shape rather than the level, and fires during the expansion rather than at the peak.
    # A corpus whose scan arrived all at once would satisfy R-B-L3-001 and say nothing about this.
    peaks = _scored(result).groupby(["src_ip", "window_id"])["dsts_per_src"].max().unstack(fill_value=0)

    scan = list(peaks.loc[np_.SCANNER])
    browse = list(peaks.loc[np_.BROWSER])

    assert scan == list(np_.SCAN_PER_HOUR)
    assert all(later > earlier for (earlier, later) in zip(scan, scan[1:]))
    assert browse == list(np_.BROWSE_PER_HOUR)
    assert len(set(browse)) == 1


@pytest.mark.cpu_mode
def test_the_beacon_is_regular_and_the_worker_is_not(result: pd.DataFrame):
    # R-B-L3-002, both halves. The worker makes plenty of flows to one server, which is what a coefficient over
    # a count rather than over the intervals would have called a beacon.
    beacon = _for(result, np_.BEACONER)
    worker = _for(result, np_.WORKER)

    mature_beacon = beacon[beacon["flow_regularity_mature"].astype(bool)]
    mature_worker = worker[worker["flow_regularity_mature"].astype(bool)]

    assert len(mature_beacon) > 0
    assert len(mature_worker) > 0

    assert mature_beacon["flow_interval_cv"].max() < BEACON_CV_THRESHOLD
    assert mature_beacon["flow_size_cv"].max() < BEACON_CV_THRESHOLD
    assert mature_worker["flow_interval_cv"].min() > BEACON_CV_THRESHOLD


def test_the_beacon_ceilings_are_one_figure():
    # The tests above hold the interval and the size to `BEACON_CV_THRESHOLD`, which is read from the interval's
    # comparison. That is the rule only while the search holds both to the same ceiling.
    assert compared(BEACONING, "flow_size_cv", "<") == BEACON_CV_THRESHOLD


@pytest.mark.cpu_mode
def test_the_beacon_is_one_pair_rather_than_one_host(result: pd.DataFrame):
    # The reason the rhythm is keyed on the directed pair. Every flow the beaconing host makes is to one server,
    # and the key on the row says so rather than the row merely belonging to a host that happens to beacon.
    beacon = _for(result, np_.BEACONER)

    assert set(beacon["flow_pair_key"]) == {f"{np_.BEACONER}:{np_.BEACON_SERVER}"}


@pytest.mark.cpu_mode
def test_the_stray_flow_to_a_reserved_range_is_the_only_one(result: pd.DataFrame):
    # R-D-L3-003. Low volume and high signal by nature, which is only true if the classification is right about
    # everything else -- so the assertion is that exactly one flow in the corpus is reserved, not that one is.
    reserved = result[result["dst_is_reserved"].astype("boolean").fillna(False)]

    assert len(reserved) == 1
    assert list(reserved["src_ip"]) == [np_.STRAY]
    assert list(reserved["dst_ip"]) == [np_.RESERVED_DESTINATION]


@pytest.mark.cpu_mode
def test_the_tapped_host_loses_a_hop_and_the_quiet_one_does_not(result: pd.DataFrame):
    # R-B-L3-004. One hop is what an interposed device costs, which is why the threshold is one and not more.
    tapped = _for(result, np_.TAPPED)
    quiet = _for(result, np_.QUIET)

    shifted = tapped[tapped["ip_ttl_shifted"].astype("boolean").fillna(False)]

    assert len(shifted) > 0
    assert set(shifted["ip_ttl_shift"]) == {-1}
    assert not any(quiet["ip_ttl_shifted"].astype("boolean").fillna(False))


@pytest.mark.cpu_mode
def test_the_hop_is_lost_when_the_device_arrives_and_not_before(result: pd.DataFrame):
    # The reference is trailing, so a genuine change is an anomaly while it is new and a fact afterwards. What
    # must not happen is the shift being reported in the hours before the device existed.
    tapped = _for(result, np_.TAPPED)
    shifted = tapped[tapped["ip_ttl_shifted"].astype("boolean").fillna(False)]

    assert shifted["window_id"].min() >= _scored_window(np_.TAP_AT_HOUR)


@pytest.mark.cpu_mode
def test_every_row_is_stamped_at_layer_three_and_keyed_on_its_source(result: pd.DataFrame):
    # Layer 3's entity is the address, which is what Part 2 names and what a chain at this layer roots on.
    assert set(result["osi_layer"]) == {np_.OSI_LAYER}
    assert set(result["telemetry_class"]) == {np_.TELEMETRY_CLASS}
    assert list(result["entity_key"]) == list(result["src_ip"])
    assert result["lineage_id"].notna().all()
    assert result["window_id"].notna().all()


# --- Measured against the host's own fortnight -----------------------------------------------------------------


@pytest.mark.cpu_mode
def test_the_history_is_quiet(result: pd.DataFrame):
    # The fortnight is ordinary hosts on ordinary days, and the corpus is only a test of the rules if nothing in
    # it fires. Every predicate the harness evaluates is checked over it, the literal R-B-L3-001 used to read
    # included, which fired on every Monday the DHCP server had.
    history = _history(result)

    assert len(fan_out_expansion(history)) == 0
    assert len(fan_in_onto_a_workstation(history)) == 0
    assert len(first_contact_upload(history)) == 0
    assert len(port_sweep(history)) == 0
    assert len(first_administration(history)) == 0
    assert len(answered_inbound(history)) == 0
    assert not golden.flags(history, "dst_is_reserved").any()
    assert not golden.flags(history, "ip_ttl_shifted").any()

    literal = history[(history["dsts_per_src"] > FAN_OUT_FLOOR) & (history["internal_dst_ratio"] > INTERNAL_MAJORITY)]
    assert set(literal["src_ip"]) == {np_.DHCP_SERVER}


@pytest.mark.cpu_mode
def test_every_host_with_a_fortnight_has_a_mature_baseline(result: pd.DataFrame):
    first_hour = result[result["window_id"] == _scored_window(0)]

    for host in (np_.SCANNER, np_.DHCP_SERVER, np_.UPLOADER):
        rows = _for(first_hour, host)
        assert len(rows) > 0, host
        assert golden.flags(rows, "dsts_per_src_baseline_mature").all(), host

    for host in (np_.DNS_SERVER, np_.REACHED_WORKSTATION, np_.APP_SERVER):
        rows = _to(result[result["window_id"] >= _scored_window(0)], host)
        assert golden.flags(rows, "srcs_per_dst_baseline_mature").all(), host


@pytest.mark.cpu_mode
def test_the_scan_is_a_step_and_the_dhcp_server_is_not(result: pd.DataFrame):
    # R-B-L3-001. Both hosts reach more than fifty internal addresses in a scored hour; only the scanner has never
    # done so before. The DHCP server's Monday checks reach sixty, and its own Mondays reach sixty-four.
    scanner = _for(result, np_.SCANNER)
    dhcp = _scored(_for(result, np_.DHCP_SERVER))

    assert dhcp["dsts_per_src"].max() == np_.DHCP_CHECKS_TODAY
    assert set(dhcp["dsts_per_src_baseline_max"].dropna()) >= {np_.DHCP_CHECKS_MONDAY}
    assert (dhcp["dsts_per_src_step"].dropna() <= 0).all()

    # The scanner's fortnight never reached more than its three servers; each scored hour joins the history as the
    # next one opens, so the last hour is measured against the forty-five before it.
    first_hour = scanner[scanner["window_id"] == _scored_window(0)]
    assert set(first_hour["dsts_per_src_baseline_max"]) == {len(np_.SCANNER_SERVERS)}

    fired = fan_out_expansion(result)
    assert set(fired["src_ip"]) == {np_.SCANNER}
    assert set(fired["window_id"]) == {_scored_window(3)}


@pytest.mark.cpu_mode
def test_a_workstation_reached_by_many_and_the_servers_that_are_not_findings(result: pd.DataFrame):
    # R-B-L3-006, both controls. The DNS server is reached by eighteen clients this morning and by twenty on its
    # own Mondays, so it never steps; the application server steps when a new service is pointed at it, and is a
    # server. Only the workstation, reached by fourteen where its fortnight held one, fires.
    dns = _scored(_to(result, np_.DNS_SERVER))
    app = _scored(_to(result, np_.APP_SERVER))
    workstation = _scored(_to(result, np_.REACHED_WORKSTATION))

    assert (dns["srcs_per_dst_step"].dropna() <= 0).all()
    assert app["srcs_per_dst_step"].max() > 0
    assert set(app["dst_ctx_device_role"]) == {"server"}
    assert workstation["srcs_per_dst"].max() == np_.REACHING_SOURCES
    assert workstation["srcs_per_dst_baseline_max"].max() == 1

    fired = fan_in_onto_a_workstation(result)
    assert set(fired["dst_ip"]) == {np_.REACHED_WORKSTATION}
    assert set(fired["srcs_per_dst"]) == set(range(FAN_IN_FLOOR, np_.REACHING_SOURCES + 1))


@pytest.mark.cpu_mode
def test_a_first_contact_upload_and_each_half_alone(result: pd.DataFrame):
    # R-B-L3-007. The upload to a network the host has never reached fires; the download from another new network
    # is first contact without the shape, and the heavier nightly copy is the shape without first contact.
    uploader = _scored(_for(result, np_.UPLOADER))
    by_network = uploader.set_index("bgp_as_dst")

    assert golden.flags(uploader, "dst_asn_first_seen").sum() == 2
    assert by_network.loc[np_.DOWNLOAD_ASN, "byte_asymmetry_step"] < 0
    assert not bool(by_network.loc[np_.BACKUP_ASN, "dst_asn_first_seen"])
    assert by_network.loc[np_.BACKUP_ASN, "byte_asymmetry_step"] > 0

    fired = first_contact_upload(result)
    assert list(fired["src_ip"]) == [np_.UPLOADER]
    assert list(fired["bgp_as_dst"]) == [np_.UPLOAD_ASN]


@pytest.mark.cpu_mode
def test_a_port_sweep_inside_the_estate_and_media_outside_it(result: pd.DataFrame):
    # R-D-L3-008. Both hosts reach more than twenty-five ports in the hour; the conferencing client's are on a
    # relay on the internet. The horizontal scan reaches eighty addresses on one port and is not this rule's.
    assert _for(result, np_.CONFERENCING)["dst_ports_per_src"].max() == np_.MEDIA_PORTS
    assert _for(result, np_.SCANNER)["dst_ports_per_src"].max() == 1

    fired = port_sweep(result)
    assert set(fired["src_ip"]) == {np_.SWEEPER}
    assert fired["dst_ports_per_src"].max() == np_.SWEEP_PORTS


# --- Which way it runs, and how often it was reported ---------------------------------------------------------


def test_every_port_administration_is_read_on_is_one_a_server_is_known_by():
    # The rule asks for the source's first use of the service, and a server's reply is its client's flow only while the
    # port says which end is the server. A port in the rule and not in that list would have servers opening sessions.
    listed = re.search(r"dst_port IN \(([\d, ]+)\)", search(ADMINISTRATION)).group(1)
    ports = {int(port) for port in listed.split(",")}

    assert ports == set(ADMINISTRATION_PORTS)
    assert ports <= set(DEFAULT_SERVICE_PORTS)


@pytest.mark.cpu_mode
def test_the_first_administration_across_zones_and_each_ordinary_way_of_doing_the_same(result: pd.DataFrame):
    # R-B-L3-010. The mover opens remote desktop to three servers and the service is new once, so the first is the
    # finding. Each control differs from it in one condition, asserted on the control rather than by its silence.
    fired = first_administration(result)

    assert list(zip(fired["src_ip"], fired["dst_ip"], fired["dst_port"])) == [(np_.MOVER, np_.MOVER_TARGETS[0], 3389)]
    assert set(fired["src_zone"]) == {"workstations"} and set(fired["dst_zone"]) == {"servers"}

    mover = _scored(_for(result, np_.MOVER))
    port = mover[mover["dst_port"] == 8443]
    neighbour = mover[mover["dst_ip"] == "10.0.0.151"]
    assert golden.flags(port, "dst_service_first_seen").all() and golden.flags(port, "crosses_zones").all()
    assert golden.flags(neighbour,
                        "dst_service_first_seen").all() and not golden.flags(neighbour, "crosses_zones").any()

    administrator = _scored(_for(result, np_.ADMINISTRATOR))
    assert len(administrator) > 0 and golden.flags(administrator, "crosses_zones").all()
    assert not golden.flags(administrator, "dst_service_first_seen").any()

    laptop = _for(result, np_.NEW_LAPTOP)
    laptop = laptop[laptop["dst_port"] == 3389]
    assert golden.flags(laptop, "dst_service_first_seen").all()
    assert not golden.flags(laptop, "dsts_per_src_baseline_mature").any()


@pytest.mark.cpu_mode
def test_an_answered_connection_from_outside_and_the_two_that_are_not_findings(result: pd.DataFrame):
    # R-D-L3-011: the attempt nothing answered is the internet's background, and the server is there to be reached.
    inbound = result[(result["traffic_direction"] == "north_south_in").fillna(False)]
    routed = inbound[inbound["src_ip"] == np_.OUTSIDE_CALLER]

    assert set(routed["dst_ip"]) == {np_.EXPOSED_WORKSTATION, np_.UNANSWERED_WORKSTATION, np_.APP_SERVER}
    assert not golden.flags(inbound, "src_is_estate").any()

    fired = answered_inbound(result)
    assert sorted(zip(fired["dst_reached_ip"], fired["dst_reached_port"])) == [(np_.EXPOSED_WORKSTATION, 3389),
                                                                               (np_.FORWARDED_WORKSTATION, 3389)]


@pytest.mark.cpu_mode
def test_a_port_forward_only_the_firewall_reports_is_a_connection_to_the_workstation(result: pd.DataFrame):
    # REGRESSION: the only record names an address nobody put on the list and carries the workstation as the translated
    # destination. Read from the first, the flow ran from a stranger to a stranger and reached a machine nobody knows.
    records = _to(result, np_.FORWARDED_ADDRESS)
    assert set(records["exporter_id"]) == {np_.FIREWALL_EXPORTER}
    assert set(records["traffic_direction"]) == {"north_south_in"}

    [forwarded] = records[records["src_ip"] == np_.FORWARDED_CALLER].to_dict("records")
    assert (forwarded["dst_reached_ip"], forwarded["dst_reached_port"]) == (np_.FORWARDED_WORKSTATION, 3389)
    assert (forwarded["dst_port"], forwarded["dst_ctx_device_role"]) == (np_.FORWARDED_PORT, "workstation")
    assert forwarded["event_uid"] in set(answered_inbound(result)["event_uid"])

    # The server published behind the same address is answered just as much, and is there to be.
    published = records[records["src_ip"] != np_.FORWARDED_CALLER]
    assert set(published["dst_ctx_device_role"]) == {"server"} and (published["bytes_in"] > 0).all()


@pytest.mark.cpu_mode
def test_a_published_servers_clients_are_not_a_fan_in_onto_the_workstation_behind_its_address(result: pd.DataFrame):
    # Sources are counted at the address the record names, which the two share, and it steps: the workstation's record
    # carries the server's crowd and, since the address leads to it, the workstation's role.
    records = _scored(_to(result, np_.FORWARDED_ADDRESS))
    [forwarded] = records[records["src_ip"] == np_.FORWARDED_CALLER].to_dict("records")

    assert forwarded["srcs_per_dst"] == np_.PUBLISHED_CLIENTS_TODAY + 1 >= FAN_IN_FLOOR
    assert forwarded["srcs_per_dst_baseline_mature"] and forwarded["srcs_per_dst_step"] > 0
    assert np_.FORWARDED_ADDRESS not in set(fan_in_onto_a_workstation(result)["dst_ip"])


@pytest.mark.cpu_mode
def test_the_internet_scanning_the_public_range_is_not_a_host_inside_scanning(result: pd.DataFrame):
    # REGRESSION: the estate's public addresses are the estate, so once the two scan rules asked for that rather than
    # for a private address, every sweep of them from the internet was a finding. This one meets every other condition.
    knocking = _scored(_for(result, np_.INTERNET_SCANNER))

    assert golden.flags(knocking, "dst_is_estate").all() and not golden.flags(knocking, "src_is_estate").any()
    assert golden.flags(knocking, "dsts_per_src_baseline_mature").all() and knocking["dsts_per_src_step"].max() > 0
    assert knocking["dsts_per_src"].max() == np_.KNOCKED_TODAY > FAN_OUT_FLOOR
    assert knocking["internal_dst_ratio"].max() > INTERNAL_MAJORITY
    assert knocking["dst_ports_per_src"].max() > SWEEP_PORTS_THRESHOLD

    assert np_.INTERNET_SCANNER not in set(fan_out_expansion(result)["src_ip"]) | set(port_sweep(result)["src_ip"])


@pytest.mark.cpu_mode
def test_a_flow_two_routers_report_is_counted_once(result: pd.DataFrame):
    # The beacon inside the estate reaches the collector twice, twenty milliseconds apart. Counted twice its intervals
    # alternate between nothing and five minutes, a coefficient of variation near one, and R-B-L3-002 never sees it.
    beacon = _for(result, np_.INTERNAL_BEACONER)
    repeats = golden.flags(beacon, "flow_duplicate")

    assert repeats.sum() == len(beacon) / 2 == np_.CORPUS_SECONDS // np_.BEACON_PERIOD_SECONDS
    assert set(beacon[repeats]["exporter_id"]) == {np_.DATACENTRE_EXPORTER}

    mature = beacon[golden.flags(beacon, "flow_regularity_mature")]
    assert len(mature) > 0 and (mature["flow_interval_cv"] < BEACON_CV_THRESHOLD).all()

    # Every record is on the row it arrived as: marked, not dropped.
    assert beacon["event_uid"].is_unique and beacon["community_id"].notna().all()


@pytest.mark.cpu_mode
def test_a_servers_answers_are_not_places_it_went(result: pd.DataFrame):
    # Sixty clients' queries, each direction a record of its own, half of them with the answer listed first.
    resolver = _scored(_for(result, np_.ONE_WAY_RESOLVER))
    queries = _scored(_to(result, np_.ONE_WAY_RESOLVER))

    assert len(resolver) == len(queries) == np_.ONE_WAY_CLIENTS_TODAY > FAN_OUT_FLOOR
    assert set(resolver["flow_role"]) == {"responder"} and set(queries["flow_role"]) == {"initiator"}
    assert resolver["dsts_per_src"].isna().all()
    assert queries["srcs_per_dst"].max() == np_.ONE_WAY_CLIENTS_TODAY
    # An answer to a client in another zone is that client's connection, and runs the way the client's query did.
    assert set(resolver["traffic_direction"]) == {"east_west"}


@pytest.mark.cpu_mode
def test_a_translated_flow_names_the_connection_beyond_the_firewall(result: pd.DataFrame):
    from morpheus.utils.community_id import community_id  # pylint: disable=import-outside-toplevel

    flows = _for(result, np_.TRANSLATED)
    beyond = flows[flows["community_id_translated"].notna()]

    assert len(flows) == 2 and list(beyond["exporter_id"]) == [np_.FIREWALL_EXPORTER]
    assert beyond["community_id_translated"].iloc[0] == \
        community_id(np_.PUBLIC_ADDRESS, np_.TRANSLATED_SERVER, 6, np_.PUBLIC_PORT, 443)
    # The firewall's records of the ports it forwards are the only others, and name the connection inside.
    others = result[result["community_id_translated"].notna() & (result["src_ip"] != np_.TRANSLATED)]
    assert set(others["dst_ip"]) == {np_.FORWARDED_ADDRESS}


@pytest.mark.cpu_mode
def test_an_ipv6_conversation_inside_the_estate_is_inside_it(result: pd.DataFrame):
    # Globally routable on both ends, which the private ranges call two strangers.
    flows = _for(result, np_.V6_CLIENT)

    assert len(flows) == 3 and not golden.flags(flows, "dst_is_private").any()
    assert set(flows["traffic_direction"]) == {"east_west"} and golden.flags(flows, "crosses_zones").all()


@pytest.mark.cpu_mode
def test_every_flow_carries_its_community_id(result: pd.DataFrame):
    # The equality join key across layers 3, 4 and 6. Every flow here has the ports it needs, so none is null.
    golden.assert_every_row_carries_a_community_id(result)
