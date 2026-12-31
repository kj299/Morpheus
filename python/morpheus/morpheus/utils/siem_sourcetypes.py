# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
What produces each sourcetype the shipped Splunk app is configured to parse, or what is missing where nothing does.

The app's `props.conf` declares a stanza per sourcetype. Each names the field its `TIME_PREFIX` anchors `_time` on, and
each of those fields has to reach the wire as a quoted string in the app's `TIME_FORMAT` or Splunk stamps the
event at index time instead -- silently, with no error anywhere, turning every windowed detection into a rule
about when the pipeline happened to be busy.

That is a contract with two halves, and only one of them lived in this repository. `props.conf` said what the
SIEM would look for; nothing said what this fork actually emits, so a stanza could anchor on a field no producer
writes and nothing would notice. This module is the other half. Every stanza is listed here exactly once, either
as a `Sourcetype` naming its producer and the columns it must carry, or as an `Unproduced` naming what does not
exist yet. `tests/morpheus/utils/test_siem_sourcetypes.py` asserts the two halves agree: every stanza in the
configuration file appears here, every entry here corresponds to a stanza, and each declared time column is the
one that stanza's own `TIME_PREFIX` regex anchors on.

Being unproduced is a fact worth recording rather than a gap worth hiding. Eight of the app's first fourteen stanzas
were once configuration for producers this fork had not built, and saying so in one place is what kept "the app supports
seven layers" from reading as "seven layers are implemented". None is any longer -- the TC-0 context store was the
last -- and `UNPRODUCED` stays, empty, so that the next stanza shipped ahead of its producer is recorded the same way.

On nanoseconds. Wire rendering is microsecond precision, because that is what Splunk's `%6N` reads. Columns whose
names end in `_ns` -- `window_start_ns`, `window_end_ns`, `bind_gap_ns` -- are deliberately left as numbers: they
are the exact values a consumer computes with, they are not what `_time` is taken from, and rounding them to fit
a timestamp format would quietly change arithmetic that depends on them.
"""

import dataclasses
import typing

from morpheus.utils.determinism_envelope import CONFIG_HASH_COLUMN
from morpheus.utils.determinism_envelope import FINGERPRINT_COLUMN
from morpheus.utils.determinism_envelope import REFERENCE_DATA_COLUMN
from morpheus.utils.determinism_envelope import RESUMED_FROM_COLUMN
from morpheus.utils.determinism_envelope import TIER_COLUMN
from morpheus.utils.model_manifest import MODEL_FALLBACK_COLUMN
from morpheus.utils.model_manifest import MODEL_VERSION_COLUMN


@dataclasses.dataclass(frozen=True)
class Sourcetype:
    """A sourcetype something in this fork actually emits."""

    name: str
    """The stanza name in `props.conf`."""

    time_column: str
    """The column that stanza's `TIME_PREFIX` anchors `_time` on. Must be present and must be rendered."""

    time_columns: tuple
    """
    Every column rendered into wire format for this sourcetype, `time_column` among them.

    A record often carries more than one timestamp, and the anchor is only the one Splunk reads. Rendering the
    rest is not decoration: a consumer reading `bind_start` off a `binding:l2` record should not have to know that
    one field on the record is a string and its sibling is a nineteen-digit integer.
    """

    producer: str
    """What emits it, named concretely enough to go and read."""

    required_columns: tuple
    """
    Columns a record must carry beyond its timestamps, because the app's own searches read them.

    Deliberately the fields the shipped searches name, not every field a producer happens to emit. A producer is
    free to add columns; it is not free to drop these.
    """

    variant_columns: tuple = ()
    """
    For a sourcetype several sub-classes share, the columns each sub-class's records carry. A record must carry
    `required_columns` and one of these sets in full.

    Without it, a shared sourcetype's required columns are the union of every sub-class's, and a deployment
    emitting only one sub-class is refused for lacking the others' fields. The union is what `morpheus:score:l7`
    carried for its first two classes; the harness never noticed, because a composed frame carries every column,
    and the third class is what made a frame with only its own columns reach the check.
    """


@dataclasses.dataclass(frozen=True)
class Unproduced:
    """A sourcetype the app is configured to parse and nothing in this fork emits."""

    name: str
    """The stanza name in `props.conf`."""

    time_column: str
    """The column that stanza's `TIME_PREFIX` anchors on. Recorded so the contract test can check it regardless."""

    missing: str
    """What would have to exist. Specific, so it reads as a work item rather than an apology."""


PROVENANCE_COLUMNS = (TIER_COLUMN, FINGERPRINT_COLUMN, CONFIG_HASH_COLUMN, REFERENCE_DATA_COLUMN, RESUMED_FROM_COLUMN)
"""Control 12 at the delivery boundary: the determinism envelope every scored event carries.

Written by `DeterminismStampStage`, which every composed pipeline places behind its feature stages, so a consumer
comparing two events can tell whether they came out of the same configuration under the same rules, from
`reference_data`, which copy of each reference dataset split its fields, and, from `resumed_from_state`, whether
the process that scored them began cold or resumed a saved history. The commit, image digest, feature schema
version and seed travel beside these and are not required, because a corpus
records `unknown` for the first two honestly and a deployment is what supplies them.
"""

ENVELOPE_COLUMNS = ("collector_id", "tenant_id", "window_complete")
"""What every scored event says about where it came from and whether its window was whole.

`collector_id` and `tenant_id` are the two scoping fields of Part 2's envelope, and every health and platform search
groups by them, so a scored event without them could be counted nowhere. `window_complete` is here because every
detection's base search filters on it: a row that arrived after its window sealed belongs on `morpheus:late`, and a
detection that read one would be reading a window it had already reported on.
"""

ENVELOPE_TIME_COLUMNS = ("event_time", "observed_time", "ingest_time")
"""The three timestamps the envelope carries, all rendered. `_time` is anchored on the first; the other two are what
a lag is measured from, and a consumer comparing them should not have to convert one of three."""

MODEL_COLUMNS = (MODEL_VERSION_COLUMN, MODEL_FALLBACK_COLUMN)
"""Control 1 on the row: the model a scored event was scored against, and whether that was a fallback."""

DAILY_DRIFT_COLUMNS = ("day_window_id",
                       "drift_mature",
                       "drift_rising_windows",
                       "drift_total_rise",
                       "drift_rise_sigmas",
                       "drift_baseline_sigma",
                       "drift_velocity",
                       "drift_acceleration",
                       "drift_trend_per_window",
                       "drift_forecast_next",
                       "drift_windows_to_ceiling")
"""The daily trajectory TC5DriftStage stamps behind a daily seal, with its forecast, which the layer 7 trajectory rules
read off a DNS, an HTTP and an endpoint row alike."""

L1_PORT_COLUMNS = ("port_id",
                   "transceiver_serial",
                   "transceiver_serial_changed",
                   "link_flaps",
                   "oper_status",
                   "optical_rx_dbm_forecast_status",
                   "optical_rx_dbm_days_to_floor",
                   "optical_rx_dbm_floor_dbm",
                   "optical_rx_dbm_trend_db_per_day",
                   "optical_rx_dbm_trend_samples",
                   "optical_rx_dbm",
                   "optical_rx_dbm_baseline",
                   "optical_rx_dbm_baseline_samples",
                   "optical_rx_dbm_deviation",
                   "optical_tx_dbm_deviation",
                   "link_flaps_in_window",
                   "link_flap_device_reset",
                   "counter_reset",
                   "interval_seconds",
                   "crc_errors_delta",
                   "symbol_errors_delta",
                   "input_discards_delta",
                   "output_discards_delta",
                   "if_hc_in_octets_delta",
                   "if_hc_out_octets_delta",
                   "error_rate",
                   "error_rate_baseline_max",
                   "error_rate_baseline_mature",
                   "error_rate_step",
                   "discard_rate",
                   "bits_per_second",
                   "bits_per_second_baseline_max",
                   "bits_per_second_baseline_min",
                   "bits_per_second_baseline_mature",
                   "utilization",
                   "lldp_neighbor_chassis_id",
                   "lldp_neighbor_chassis_id_changed",
                   "lldp_neighbor_chassis_id_first_seen",
                   "lldp_neighbor_port_id",
                   "link_key",
                   "resolution_method")
"""What every port poll on `morpheus:score:l1` carries; see the variants of that stanza."""

L1_PORT_CONTEXT_COLUMNS = ("ctx_port_found",
                           "ctx_port_commissioning_rx_dbm",
                           "ctx_port_designation",
                           "ctx_port_owner",
                           "ctx_port_version_uids")
"""What a port poll carries when the network inventory was joined onto it, which R-D-L1-010 reads."""

PRODUCED: dict = {
    "morpheus:score:l1":
        Sourcetype(
            name="morpheus:score:l1",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-1 stages (normalize, rate, optical, forecast, flap, change) behind WindowSealStage, the "
            "`tc1` class of `tests/morpheus/determinism/telemetry_pipeline.py` and of "
            "`tests/morpheus/determinism/campaign_pipeline.py`; and TC1DeviceStage behind the same seal, the "
            "`tc1_device` class of `tests/morpheus/determinism/telemetry_pipeline.py`.",
            # Two sub-classes share the stanza: a port's poll and a device's. Both are keyed on the site and the device,
            # and a port's key is the device's with the port appended, so the 'Device restart' report can gather a
            # device's own restart and its ports' flags into one row.
            required_columns=("event_uid",
                              "entity_key",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS,
                              "site_id",
                              "device_id",
                              "chain_anchor_source"),
            variant_columns=(
                # A port. R-D-L1-001 reads the serial change, the flap count and the collector's own `oper_status`,
                # carried through rather than derived: a serial that changed on a poll the flap count says the link
                # never moved for. R-P-L1-004 reads the forecast status and the days the fitted trend gives the optic.
                # R-D-L1-002 reads the optical deviations from the port's own median, R-D-L1-003 the hour's flap count
                # and the restart label it excludes, which with the counter reset is what the Device restart report
                # gathers, R-B-L1-005 the error rate against its history, R-D-L1-006 the neighbour change, and
                # R-B-L1-007 the traffic against its peak and its trough. R-C-003 reads the serial change and the
                # flap count as its first step. The deltas and the interval they cover are here because every rate is
                # one divided by the other, and the link key because the adjacency lookup is keyed on it.
                L1_PORT_COLUMNS,
                # A port read against the network inventory (TC0NetworkStage through TC0EnrichStage): R-D-L1-010 reads
                # the level the port was commissioned at, and carries its designation, owner and the context version.
                # A variant rather than required, because a deployment without an inventory still sends port polls.
                (*L1_PORT_COLUMNS, *L1_PORT_CONTEXT_COLUMNS),
                # A device. The Device restart report reads the restart and the uptime it came back with, R-D-L1-008
                # the configuration change and where it fell against the change window, and R-P-L1-009 the restarts
                # per period against the device's own history and how many periods in a row have each held more. The
                # routing churn rides along as context on both.
                ("device_key",
                 "sys_uptime",
                 "device_rebooted",
                 "device_reboots_in_bucket",
                 "device_reboot_baseline",
                 "device_reboot_baseline_mature",
                 "device_reboot_rising_buckets",
                 "running_config_hash",
                 "config_changed",
                 "config_first_seen",
                 "config_change_in_window",
                 "route_count",
                 "route_count_delta",
                 "bgp_peer_count"),
            ),
        ),
    "morpheus:score:l3":
        Sourcetype(
            name="morpheus:score:l3",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-3 stages (cardinality, reach, host baselines, beacon, TTL), with CommunityIdStage, "
            "TC3StitchStage and TC3DirectionStage before them and TC0EnrichStage on the destination after, behind a "
            "WindowSealStage sealing hourly, which R-C-001's `window_id + 1` depends on; the `tc3` class "
            "of `tests/morpheus/determinism/network_pipeline.py`.",
            # The ten layer 3 detections read these off this sourcetype. `flow_pair_key` is here because
            # R-B-L3-002 is about a conversation rather than about a host, and a search grouping by `src_ip`
            # would average a beacon in with everything else that host does. The baseline columns are here with
            # the counts they are baselines of, because R-B-L3-001, R-B-L3-006 and R-B-L3-007 fire on a step above
            # a mature history and nothing else; `dst_ctx_device_role` because R-B-L3-006 asks what was reached;
            # `community_id` because the connection evidence report joins this layer to layers 4 and 6 on it.
            # `host_key` and `mac_address` are the host evidence report's: the machine the source address
            # resolved to through the DHCP leases and the asset inventory, null for a static address neither knows.
            # R-C-003 reads `mac_address` and `dst_is_management` as its last step: the device a new port carried,
            # reaching the estate's management network. The direction, the zones and what they rest on are R-B-L3-010's
            # and R-D-L3-011's, with the port, the service's novelty and what came back, and `dst_reached_ip` and
            # `dst_reached_port` are the machine a forwarded port led to. `flow_duplicate` keeps a repeat out of
            # R-D-L3-003, and `flow_role` keeps the record of a reply from standing for its connection in R-C-002. The
            # connection evidence report carries the direction to the other two layers and names the connection beyond
            # an address translation in `community_id_translated`.
            required_columns=("event_uid",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS,
                              "src_ip",
                              "dst_ip",
                              "flow_pair_key",
                              "community_id",
                              "exporter_id",
                              "host_key",
                              "mac_address",
                              "dsts_per_src",
                              "dsts_per_src_saturated",
                              "dsts_per_src_step",
                              "dsts_per_src_baseline_max",
                              "dsts_per_src_baseline_mature",
                              "internal_dst_ratio",
                              "srcs_per_dst",
                              "srcs_per_dst_saturated",
                              "srcs_per_dst_step",
                              "srcs_per_dst_baseline_max",
                              "srcs_per_dst_baseline_mature",
                              "dst_ctx_device_role",
                              "byte_asymmetry",
                              "byte_asymmetry_step",
                              "byte_asymmetry_baseline_max",
                              "byte_asymmetry_baseline_mature",
                              "dst_asn_first_seen",
                              "dst_ports_per_src",
                              "dst_ports_per_src_saturated",
                              "src_is_estate",
                              "dst_is_estate",
                              "dst_reached_ip",
                              "dst_reached_port",
                              "dst_port",
                              "protocol",
                              "bytes_in",
                              "traffic_direction",
                              "direction_basis",
                              "src_zone",
                              "dst_zone",
                              "crosses_zones",
                              "dst_service_first_seen",
                              "flow_role",
                              "flow_duplicate",
                              "community_id_translated",
                              "flow_intervals",
                              "flow_mean_interval_ns",
                              "flow_interval_cv",
                              "flow_size_cv",
                              "flow_regularity_mature",
                              "dst_is_reserved",
                              "dst_is_multicast",
                              "dst_is_management",
                              "ip_ttl_shift",
                              "ip_ttl_shifted",
                              "ip_ttl_established",
                              "ip_ttl_distinct",
                              "ip_ttl_mature"),
        ),
    "morpheus:score:l4":
        Sourcetype(
            name="morpheus:score:l4",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-4 stages (flow rollup, transfer envelope) behind WindowSealStage; the `tc4` class "
            "of `tests/morpheus/determinism/transport_pipeline.py`.",
            # The three fireable layer 4 detections read these off this sourcetype. The counts are here and the
            # ratio columns are not, because a running ratio is not monotone and a search that summarizes a bin
            # has to divide the counts' maxima rather than aggregate the ratio -- see `tc4_flow_stage`.
            # `community_id` is the connection evidence report's join to layers 3 and 6. `host_key` and
            # `mac_address` are the host evidence report's, as on layer 3. R-B-L4-004 reads the stack a SYN carried,
            # its family and its novelty to the host, and joins them on `host_key` to the user agents layer 7 saw; the
            # application the CMDB maps the destination port to rides on every record.
            required_columns=("event_uid",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS,
                              "src_ip",
                              "dst_ip",
                              "dst_port",
                              "community_id",
                              "flow_id",
                              "host_key",
                              "mac_address",
                              "rollup_time_ns",
                              "flow_syn",
                              "flow_ack",
                              "flow_rst",
                              "flow_all",
                              "transfer_triple",
                              "flow_data_len",
                              "flow_data_len_envelope",
                              "flow_data_len_envelope_ratio",
                              "flow_data_len_envelope_breached",
                              "flow_data_len_envelope_mature",
                              "flow_bpp",
                              "flow_bpp_envelope_ratio",
                              "flow_bpp_envelope_breached",
                              "stack_fingerprint",
                              "stack_os_family",
                              "stack_fingerprint_first_seen",
                              "ctx_application_found",
                              "ctx_application_name"),
            # `session_key` is on the records a deployment resolves to the session holding their source address, and
            # absent where it does not: R-C-004 joins on it where it is present and on the address where it is not,
            # so a producer without sessions still satisfies the contract with the empty variant.
            variant_columns=(("session_key", "session_resolution"), ()),
        ),
    "morpheus:score:l6":
        Sourcetype(
            name="morpheus:score:l6",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-6 stages (fingerprint, certificate, cipher, content), with CommunityIdStage before them "
            "and TC0EnrichStage on the source after, behind WindowSealStage and, over the daily windows a second "
            "WindowSealStage seals, TC5DriftStage; the `tc6` class of "
            "`tests/morpheus/determinism/presentation_pipeline.py`.",
            # The five layer 6 detections read these. `ja4_client_observations` and `cert_issuer_distinct` are
            # here because two of the rules are unusable without them: novelty alone fires on every host the
            # estate has just started seeing, and an issuer difference alone fires on every delivery host behind
            # more than one authority. The context columns are here because R-B-L6-001 fires only on a host the
            # inventory knows, and carries its criticality and owner; `community_id` is the connection evidence
            # report's join to layers 3 and 4, and `host_key` and `mac_address` the host evidence report's. `sni` is
            # what the issuer reference is kept per, with the address, and is null where the inspection point recorded
            # no name; the application behind the destination port rides on every record. R-P-L6-006 reads the daily
            # trajectory TC5DriftStage stamps over each host's count of distinct client stacks.
            required_columns=("event_uid",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS,
                              "src_ip",
                              "dst_ip",
                              "sni",
                              "tls_destination_key",
                              "community_id",
                              "host_key",
                              "mac_address",
                              "ctx_found",
                              "ctx_application_found",
                              "ctx_application_name",
                              "ctx_criticality",
                              "ctx_owner",
                              "ja4_client",
                              "ja4_client_first_seen",
                              "ja4_client_observations",
                              "ja4_client_distinct",
                              "ja4_client_saturated",
                              "certificate_issuer",
                              "cert_issuer_established",
                              "cert_issuer_differs",
                              "cert_issuer_distinct",
                              "cert_issuer_mature",
                              "cert_issuer_new_to_estate",
                              "cert_self_signed",
                              "cert_self_signed_external",
                              "cert_validity_days",
                              "cipher_suite",
                              "cipher_tier",
                              "cipher_floor_tier",
                              "cipher_downgraded",
                              "cipher_mature",
                              "cipher_unrecognized",
                              "content_type_declared",
                              "content_type_detected",
                              "content_category_declared",
                              "content_category_detected",
                              "content_category_crossed",
                              "content_category_unclassified",
                              "day_window_id",
                              "drift_mature",
                              "drift_rising_windows",
                              "drift_total_rise",
                              "drift_rise_sigmas",
                              "drift_baseline_sigma",
                              "drift_velocity",
                              "drift_acceleration"),
            # As on layer 4: R-C-004 joins a handshake to the session holding its address where one was resolved.
            variant_columns=(("session_key", "session_resolution"), ()),
        ),
    "morpheus:score:l7":
        Sourcetype(
            name="morpheus:score:l7",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-7 DNS, HTTP and service stages behind WindowSealStage, the `tc7_dns`, `tc7_http` and "
            "`tc7_service` classes of `tests/morpheus/determinism/application_pipeline.py`, the last two enriched by "
            "TC0EnrichStage with the CMDB's application and the first two followed by a daily TC5DriftStage; and "
            "TC7SaasStage, enriched by TC0EnrichStage and followed by a weekly TC5DriftStage, the `tc7_saas` class of "
            "`tests/morpheus/determinism/saas_pipeline.py`; and TC7EndpointStage, enriched by TC0EnrichStage with the "
            "host's asset record and followed by a daily TC5DriftStage, the `tc7_endpoint` class of "
            "`tests/morpheus/determinism/endpoint_pipeline.py`.",
            # R-B-L7-001 and R-D-L7-005 read the DNS and HTTP columns. The two count columns are here as well as the
            # ratio because the ratio is undefined for a client with no successes, and the search reads the counts
            # for that reason. R-B-L7-002 and R-P-L7-006 read the SaaS columns, the context the enrichment attached,
            # and the weekly trajectory. R-B-L7-004 reads the endpoint columns, and the peer group the enrichment
            # attached is carried as the stage recorded it, with the host's criticality, which weights the risk, and
            # the normalized host name the search keys on rather than the name the collector reported. R-C-001 reads
            # the host's role, because a lateral movement chain ends on a server. The host evidence report reads
            # `host_key` off DNS, HTTP and endpoint records alike: the machine a query's or request's source address
            # resolved to, and the machine a process ran on, under the one name layers 3, 4 and 6 use for it.
            # R-B-L7-001, R-D-L7-005 and R-B-L7-008 read each client's baseline beside its count, and R-B-L4-004 the
            # operating system a request's user agent claims. R-B-L7-007 reads the service sub-class: a service's
            # clients against its busiest day, the client software new to it, and the application that answered.
            # R-P-L7-009 reads the daily trajectory TC5DriftStage stamps over each DNS client's busiest domain,
            # R-P-L7-010 the one over each HTTP client's busiest ten minutes of paths, and R-P-L7-011 the one over the
            # distinct process pairs each host starts in a day, each with the line through its run.
            required_columns=("event_uid",
                              "entity_key",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS),
            variant_columns=(
                ("src_ip",
                 "host_key",
                 "mac_address",
                 "query_name",
                 "dns_registered_domain",
                 "dns_subdomain",
                 "dns_subdomain_entropy",
                 "dns_mean_label_length",
                 "dns_subdomains_per_domain",
                 "dns_subdomains_per_domain_baseline_mature",
                 "dns_subdomains_per_domain_ratio",
                 "dns_client_key",
                 "dns_domains_per_client",
                 "dns_domains_per_client_baseline_mature",
                 "dns_domains_per_client_ratio",
                 "dns_nxdomain_in_window",
                 "dns_nxdomain_ratio",
                 *DAILY_DRIFT_COLUMNS),
                (
                    "src_ip",
                    "host_key",
                    "mac_address",
                    "url_path",
                    "status_code",
                    "http_4xx_in_window",
                    "http_2xx_in_window",
                    "http_4xx_to_2xx_ratio",
                    "http_distinct_paths",
                    "http_distinct_paths_baseline_mature",
                    "http_distinct_paths_ratio",
                    "http_ua_family",
                    "http_ua_os",
                    "http_ua_family_first_seen",
                    # R-B-L7-003: what the SID model found in a request's body, and the model's version.
                    "sid_labels",
                    "sid_model_version",
                    "dst_ip",
                    "dst_port",
                    "ctx_application_found",
                    "ctx_application_name",
                    *DAILY_DRIFT_COLUMNS),
                ("user_principal",
                 "operation",
                 "target_object_type",
                 "record_count",
                 "saas_baseline_mature",
                 "saas_record_baseline",
                 "saas_record_ratio",
                 "saas_object_types_in_week",
                 "ctx_object_data_classification",
                 "ctx_object_found",
                 "ctx_groups",
                 "drift_rising_windows",
                 "week_window_id"),
                ("user_principal",
                 "operation",
                 "target_object_type",
                 "record_count",
                 "saas_baseline_mature",
                 "saas_record_baseline",
                 "saas_record_ratio",
                 "saas_object_types_in_week",
                 "ctx_object_data_classification",
                 "ctx_object_found",
                 "ctx_groups",
                 "drift_rising_windows",
                 "week_window_id",
                 "source_ip",
                 "session_key",
                 "session_resolution"),
                ("hostname",
                 "endpoint_host",
                 "host_key",
                 "ctx_criticality",
                 "ctx_device_role",
                 "ctx_owner",
                 "endpoint_pair",
                 "endpoint_pair_novel",
                 "endpoint_integrity",
                 "endpoint_peer_group",
                 "endpoint_host_only",
                 "signature_status",
                 *DAILY_DRIFT_COLUMNS),
                ("src_ip",
                 "host_key",
                 "dst_ip",
                 "dst_port",
                 "sni",
                 "ja4_client",
                 "service_key",
                 "service_key_source",
                 "service_connections_in_window",
                 "service_bytes_in_window",
                 "service_clients_in_window",
                 "service_clients_baseline",
                 "service_clients_baseline_mature",
                 "service_clients_ratio",
                 "service_client_fingerprint_first_seen",
                 "ctx_application_found",
                 "ctx_application_name",
                 "ctx_application_owning_team"),
            ),
        ),
    "morpheus:score:l2":
        Sourcetype(
            name="morpheus:score:l2",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-2 stages (cardinality, baseline, ARP, auth) behind WindowSealStage; the `tc2_mac`, "
            "`tc2_arp` and `tc2_auth` classes of `tests/morpheus/determinism/telemetry_pipeline.py`, and the "
            "`tc2_mac` class of `tests/morpheus/determinism/campaign_pipeline.py`.",
            # R-D-L2-001, R-D-L2-003 and R-D-L2-005 read these off this sourcetype, and R-B-L2-002 reads the step
            # and the baseline it is a step above. R-B-L2-006 reads the per-VLAN vendor count, keyed per site, and
            # its history; R-B-L2-007 and R-B-L2-008 read each exchange against the port's own distribution. R-C-003
            # reads a vendor the port has never carried, as its second step, with the vendor itself beside it.
            required_columns=("event_uid",
                              "port_key",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS,
                              "mac_address",
                              "macs_per_port",
                              "macs_per_port_saturated",
                              "macs_per_port_first_in_window",
                              "macs_per_port_step",
                              "macs_per_port_baseline_max",
                              "macs_claiming_sender_ip",
                              "arp_sender_mac",
                              "arp_sender_ip_excluded",
                              "auth_unpaired",
                              "auth_port_key",
                              "vlan_key",
                              "ouis_per_vlan",
                              "ouis_per_vlan_first_in_window",
                              "ouis_per_vlan_step",
                              "ouis_per_vlan_baseline_max",
                              "ouis_per_vlan_baseline_mature",
                              "mac_oui",
                              "oui_first_seen_on_port",
                              "auth_attempts",
                              "auth_elapsed_seconds",
                              "auth_elapsed_p99",
                              "auth_elapsed_ratio",
                              "auth_elapsed_samples",
                              "resolution_method"),
        ),
    "morpheus:score:l5":
        Sourcetype(
            name="morpheus:score:l5",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The TC-5 stages (session, novelty, cadence, travel, risk, score and, over daily windows, drift) "
            "behind TC0EnrichStage and WindowSealStage; the "
            "`tc5_auth` and `tc5_session` classes of `tests/morpheus/determinism/session_pipeline.py`; and host "
            "logins through TC5NoveltyStage with a target host, BindingResolverStage and a site-measuring "
            "TC5TravelStage, and sessions through TC5SessionStage, the `tc5_auth` and `tc5_session` classes of "
            "`tests/morpheus/determinism/campaign_pipeline.py`.",
            # Two sources with different shapes share this sourcetype. An identity provider's sign-ins carry
            # locations and factors and are scored: R-D-L5-003 and R-D-L5-004 read the travel and factor columns,
            # R-D-L5-007, R-D-L5-008 and R-D-L5-009 the principal's own cadence, novelty and failure-run columns,
            # R-B-L5-001 and R-B-L5-002 the scores and the model columns that gate them, and R-P-L5-006 the
            # trajectory TC5DriftStage stamps over the daily windows a second WindowSealStage seals behind the
            # hourly one. A host login -- a Windows logon, an SSH session -- has no location or factor but names the
            # host logged into, normalized as the asset inventory keys hosts, which R-C-001 reads, and its source
            # address resolved through the DHCP leases and the layer 2 MAC bindings to a switch port and site, with the
            # journey between the sites of a principal's sign-ins, which R-C-005 reads. A session's start and stop
            # records carry the address it came from, which R-C-004 binds a transfer to, and the lifecycle in two
            # words whatever the collector said. An identity provider's sessions enriched with the principal's
            # identity context carry each session's duration against the principal's own, which R-B-L5-005 reads.
            # A desk sign-in in the estate carries the 802.1X identity the directory names its principal by and the
            # port that identity was authorized on, each with the binding it rests on, which the identity walk reads
            # beside a host login's address and port.
            required_columns=("event_uid",
                              "user_principal",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS),
            variant_columns=(
                ("auth_result",
                 "ctx_groups",
                 "ctx_department",
                 "ctx_employment_status",
                 "ctx_account_type",
                 "travel_status",
                 "travel_kmh",
                 "travel_elapsed_ns",
                 "mfa_denied_then_approved",
                 "mfa_attempts_in_window",
                 "mfa_denials_in_window",
                 "hour_unseen",
                 "hour_surprise_bits",
                 "cadence_mature",
                 "location_first_seen",
                 "device_first_seen",
                 "logcount",
                 "locincrement",
                 "auth_failed_then_succeeded",
                 "consecutive_auth_failures",
                 "mean_abs_z",
                 "max_abs_z",
                 "locincrement_z_loss",
                 *MODEL_COLUMNS,
                 "day_window_id",
                 "drift_mature",
                 "drift_rising_windows",
                 "drift_rise_sigmas",
                 "drift_velocity",
                 "drift_acceleration"),
                ("source_ip",
                 "target_host",
                 "target_host_key",
                 "target_host_first_seen",
                 "auth_result",
                 "login_port_key",
                 "login_site_id",
                 "login_lease_uid",
                 "login_port_uid",
                 "resolution_method",
                 "resolution_methods",
                 "site_travel_status",
                 "site_travel_kmh",
                 "site_travel_elapsed_ns"),
                ("auth_result", "desk_identity", "desk_port_key", "desk_identity_uid", "desk_binding_uid"),
                ("source_ip", "session_key", "session_action", "session_lifecycle"),
                ("session_key",
                 "session_lifecycle",
                 "session_duration_s",
                 "session_duration_baseline",
                 "session_duration_ratio",
                 "session_duration_mature",
                 "ctx_account_type",
                 "ctx_privilege_level",
                 "ctx_department",
                 "ctx_employment_status"),
            ),
        ),
    "morpheus:score:host":
        Sourcetype(
            name="morpheus:score:host",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="The host segment of `tests/morpheus/determinism/host_score_pipeline.py`: EntityFrameStage over "
            "each sealed hour of a host's flows, TLS handshakes and process starts, TC5ScoreStage on `host_key` "
            "against the peer group's committed model, DeterminismStampStage, EnvelopeStampStage and, over the daily "
            "windows a second WindowSealStage seals, TC5DriftStage; the `host_score` class.",
            # One row per host per sealed hour, stamped at layer 3 because the frame is keyed on the address the
            # flows resolve to a host from; the entity is the machine and never a principal. The five features are
            # the frame itself, and a row of the fortnight the models were fitted on carries them and no score.
            # R-P-L3-009 reads the drift_* columns the daily seal stamps onto every hour of the day, Behavior summary
            # reads `max_abs_z` into `peak_z` on these rows as it does on a principal's, and the model columns say
            # which peer group's model scored the row or that the estate's fallback did. Everything a search reads is
            # required rather than a variant, because the segment has one producer and it writes every column.
            required_columns=("event_uid",
                              "host_key",
                              "lineage_id",
                              "osi_layer",
                              "window_id",
                              "ctx_peer_group",
                              "frame_rows",
                              "dsts_per_src_step",
                              "internal_dst_ratio",
                              "byte_asymmetry",
                              "ja4_client_distinct",
                              "endpoint_novel_pairs",
                              "mean_abs_z",
                              "max_abs_z",
                              *MODEL_COLUMNS,
                              "day_window_id",
                              "drift_mature",
                              "drift_rising_windows",
                              "drift_total_rise",
                              "drift_rise_sigmas",
                              "drift_baseline_sigma",
                              "drift_velocity",
                              "drift_acceleration",
                              *PROVENANCE_COLUMNS,
                              *ENVELOPE_COLUMNS),
        ),
    "morpheus:quarantine":
        Sourcetype(
            name="morpheus:quarantine",
            time_column="ingest_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="`morpheus.stages.lineage.envelope_validate_stage.EnvelopeValidateStage` with `on_quarantine`, "
            "one record per record taken out of the stream; the `quarantine` class of "
            "`tests/morpheus/determinism/estate_pipeline.py` and `telemetry_pipeline.py`.",
            # Timed on when Morpheus received it, the one clock in the record nobody doubts: the record is here
            # because its own event time cannot be trusted, and anchoring `_time` on that would file it wherever the
            # broken clock said. The refusal-rate search counts these by collector and tenant beside the rows that
            # were delivered, and the clock fields are what an operator fixing the collector needs.
            required_columns=("event_uid",
                              "collector_id",
                              "tenant_id",
                              "clock_source",
                              "clock_offset_ms",
                              "quarantine_reason",
                              "quarantined_from"),
        ),
    "morpheus:health":
        Sourcetype(
            name="morpheus:health",
            time_column="event_time",
            time_columns=("event_time", ),
            producer="`morpheus.stages.lineage.pipeline_health_stage.PipelineHealthStage` behind WindowSealStage, one "
            "record per window, collector, class and tenant; `envelope.health` over every score corpus in "
            "`tests/morpheus/determinism/`.",
            # `event_time` is the window's end. The four health searches read these: the refusal rate the refusals,
            # Collector health the sequence and the clock, the stage counts what the stages could not do, and the
            # platform step the record count against its own history.
            required_columns=("window_id",
                              "collector_id",
                              "telemetry_class",
                              "tenant_id",
                              "rows",
                              "envelope_invalid",
                              "clock_refused",
                              "late",
                              "seq_gap",
                              "seq_regressed",
                              "max_ingest_lag_seconds",
                              "clock_offset_ms_max",
                              "rows_baseline_max",
                              "rows_baseline_mature",
                              "rows_step"),
        ),
    "morpheus:late":
        Sourcetype(
            name="morpheus:late",
            time_column="event_time",
            time_columns=ENVELOPE_TIME_COLUMNS,
            producer="WindowSealStage, a row it marks `is_late` because its window had sealed before it arrived; the "
            "late flow of `tests/morpheus/determinism/network_pipeline.py`.",
            # Timed on its event, so it lands in the window it belongs to, and kept out of the scored index so no
            # detection reads it as part of a window already reported on. Late arrivals by class counts these, and
            # the backfill procedure in the app's README replays them.
            required_columns=("event_uid",
                              "telemetry_class",
                              "collector_id",
                              "tenant_id",
                              "window_id",
                              "is_late",
                              "window_complete"),
        ),
    "morpheus:edge":
        Sourcetype(
            name="morpheus:edge",
            time_column="event_time",
            time_columns=("event_time", ),
            producer="`morpheus.stages.lineage.edge_emit_stage.EdgeEmitStage` behind the resolvers and "
            "WindowSealStage, one record per resolution hop and per layer a connection was seen at above the first; "
            "`build_edges` in `tests/morpheus/determinism/estate_pipeline.py` and `campaign_pipeline.py`.",
            # Chain assembly reads the chain and how it was joined. The rest is what makes an edge an edge: the
            # two records it joins, what kind of relation it is, and the layer at each end. `community_id` is on
            # the records whose child carried one and is not required, because a resolution hop of a sign-in has
            # none to carry.
            required_columns=("link_uid",
                              "parent_event_uid",
                              "child_event_uid",
                              "relation_type",
                              "join_method",
                              "child_osi_layer",
                              "lineage_id"),
        ),
    "binding:bucketed":
        Sourcetype(
            name="binding:bucketed",
            time_column="bucket_start",
            time_columns=("bucket_start", ),
            producer="`morpheus.utils.binding_table.BindingTable.to_bucketed_records`, which renders `bucket_start` "
            "itself rather than relying on a sink to do it.",
            required_columns=("binding_table", "bucket", "binding_uid"),
            # One variant per table the lookups read: the port inventory the L1 refreshes bucket; the MAC table the
            # L2 refresh selects; the DHCP leases the L2/L3 refresh selects, which `TC2BindingStage` closes from a
            # DHCP server's acknowledgements and releases, each lease held for the term the server granted; and the
            # 802.1X supplicant bindings the L5/L2 refresh selects, which it closes from an authenticator's records.
            variant_columns=(
                ("port_id", "switch_id", "site_id", "transceiver_serial", "lldp_neighbor_chassis_id"),
                ("key", "port_key"),
                ("ip", "mac", "port_id", "switch_id"),
                ("dot1x_identity", "auth_port_key"),
            ),
        ),
    "binding:l1":
        Sourcetype(
            name="binding:l1",
            time_column="bind_start",
            time_columns=("bind_start", "bind_end"),
            producer="`morpheus.stages.telemetry.tc1_binding_stage.TC1BindingStage`, one record per port interval.",
            # The shipped `Binding lookup - L1 refresh` search builds its key from the first two and returns the
            # rest. `switch_id` rather than `device_id` because that is the name the search uses; the stage emits
            # the identifier under both.
            required_columns=("port_id",
                              "switch_id",
                              "site_id",
                              "bind_start",
                              "bind_end",
                              "transceiver_serial",
                              "lldp_neighbor_chassis_id",
                              "binding_uid"),
        ),
    "binding:l2":
        Sourcetype(
            name="binding:l2",
            time_column="bind_end",
            time_columns=("bind_end", "bind_start", "event_time"),
            producer="`morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage`, one record per closed interval.",
            # R-D-L2-004 reads these.
            required_columns=("mac_address", "port_key", "bind_end_reason", "bind_gap_ns", "bind_observations"),
        ),
    "binding:l2:open":
        Sourcetype(
            name="binding:l2:open",
            time_column="bind_start",
            time_columns=("bind_start", "event_time"),
            producer="`morpheus.stages.telemetry.tc2_binding_stage.TC2BindingStage` with `emit_open_bindings`, one "
            "record the moment a binding opens.",
            required_columns=("mac_address", "port_key", "bind_provisional"),
        ),
    "context:identity":
        Sourcetype(
            name="context:identity",
            time_column="valid_from",
            time_columns=("valid_from", "valid_to", "recorded_at"),
            producer="`morpheus.stages.telemetry.tc0_identity_stage.TC0IdentityStage`, one record per version of a "
            "profile or a group membership; the `tc0_identity` class of "
            "`tests/morpheus/determinism/context_pipeline.py`.",
            # What a consumer rebuilds a `BitemporalStore` from. `recorded_at` is the transaction time and `change`
            # distinguishes a retraction from an assertion; without either the store cannot answer as-known-at
            # questions, which is the whole of what it is for.
            required_columns=("context_uid",
                              "context_kind",
                              "context_entity",
                              "context_key",
                              "context_attributes",
                              "change",
                              "user_principal"),
        ),
    "context:asset":
        Sourcetype(
            name="context:asset",
            time_column="valid_from",
            time_columns=("valid_from", "valid_to", "recorded_at"),
            producer="`morpheus.stages.telemetry.tc0_asset_stage.TC0AssetStage`, one record per version of an asset; "
            "the `tc0_asset` class of `tests/morpheus/determinism/context_pipeline.py`.",
            # What kind of host it is is here because two rules now ask: R-B-L3-006 for a
            # workstation, R-C-001 for a server. They read it off the enriched events, and these are its source.
            required_columns=("context_uid",
                              "context_kind",
                              "context_entity",
                              "context_key",
                              "context_attributes",
                              "change",
                              "hostname",
                              "data_classification",
                              "peer_group",
                              "device_role",
                              "os_family",
                              "os_version"),
        ),
    "context:application":
        Sourcetype(
            name="context:application",
            time_column="valid_from",
            time_columns=("valid_from", "valid_to", "recorded_at"),
            producer="`morpheus.stages.telemetry.tc0_application_stage.TC0ApplicationStage`, one record per version of "
            "an application-to-server mapping; the `tc0_application` class of "
            "`tests/morpheus/determinism/context_pipeline.py`.",
            # Keyed on the server's address and port, which is what an event carries. The service account and the
            # owning team are here because the guide's TC-0 contents name both, and an application record is where a
            # CMDB holds them; R-B-L7-007 reads the name and the team off the enriched events, and these are their
            # source.
            required_columns=("context_uid",
                              "context_kind",
                              "context_entity",
                              "context_key",
                              "context_attributes",
                              "change",
                              "server_address",
                              "server_port",
                              "name",
                              "owning_team",
                              "service_account",
                              "criticality"),
        ),
    "context:network":
        Sourcetype(
            name="context:network",
            time_column="valid_from",
            time_columns=("valid_from", "valid_to", "recorded_at"),
            producer="`morpheus.stages.telemetry.tc0_network_stage.TC0NetworkStage`, one record per version of a "
            "port, a device or a VLAN; the `tc0_network` class of `tests/morpheus/determinism/telemetry_pipeline.py`.",
            # Keyed as the telemetry keys each object, so the record behind a port's `ctx_port_version_uids` is found
            # by its key. R-D-L1-010 reads the commissioning level off the enriched polls, and these are its source.
            required_columns=("context_uid",
                              "context_kind",
                              "context_entity",
                              "context_key",
                              "context_attributes",
                              "change",
                              "object_kind",
                              "site_id"),
        ),
}
"""Sourcetypes something in this fork emits, keyed by stanza name."""

UNPRODUCED: dict = {}
"""Sourcetypes the app parses and nothing here emits, with what is missing."""

INDEX_BY_PREFIX = (("morpheus:score:", "behavior_events"), ("morpheus:edge", "behavior_lineage"),
                   ("morpheus:health", "behavior_health"), ("morpheus:quarantine", "behavior_quarantine"),
                   ("morpheus:late", "behavior_late"), ("binding:", "behavior_bindings"), ("context:",
                                                                                           "behavior_context"))
"""Where each sourcetype is indexed, by the longest prefix that names it.

The app's searches read each sourcetype from one index and the transport configuration under
`examples/splunk_lineage_app/transport/` sends it there; `tests/morpheus/utils/test_splunk_transport.py` holds the
searches, the connector and the forwarder inputs to this one table.
"""


def index_for(name: str) -> str:
    """
    The index a sourcetype's records belong in.

    Parameters
    ----------
    name : str
        A stanza name, produced or not.

    Returns
    -------
    str
        The index name from `indexes.conf`.

    Raises
    ------
    KeyError
        If no prefix in `INDEX_BY_PREFIX` names the sourcetype.
    """
    for (prefix, index) in INDEX_BY_PREFIX:
        if (name.startswith(prefix)):
            return index

    raise KeyError(f"No index is configured for sourcetype {name!r}")


def stanza_names() -> tuple:
    """
    Every sourcetype this module accounts for, produced or not, in sorted order.

    Returns
    -------
    tuple
        Stanza names.
    """
    return tuple(sorted(set(PRODUCED) | set(UNPRODUCED)))


def describe(name: str) -> typing.Union[Sourcetype, Unproduced]:
    """
    Look up a sourcetype without caring whether it has a producer.

    Parameters
    ----------
    name : str
        Stanza name, for example `morpheus:score:l2`.

    Returns
    -------
    `Sourcetype` or `Unproduced`
        The entry for `name`.

    Raises
    ------
    KeyError
        If `name` is not a stanza this module knows.
    """
    if (name in PRODUCED):
        return PRODUCED[name]

    if (name in UNPRODUCED):
        return UNPRODUCED[name]

    raise KeyError(f"Unknown sourcetype {name!r}. Known sourcetypes: {', '.join(stanza_names())}")


def sourcetype(name: str) -> Sourcetype:
    """
    Look up a sourcetype that must have a producer.

    Parameters
    ----------
    name : str
        Stanza name, for example `morpheus:score:l2`.

    Returns
    -------
    `Sourcetype`
        The entry for `name`.

    Raises
    ------
    KeyError
        If `name` is not a stanza this module knows.
    ValueError
        If `name` is a stanza nothing in this fork produces. The message names what is missing, because the useful
        answer to "why can I not emit this?" is what would have to be built, not that the lookup failed.
    """
    entry = describe(name)

    if (isinstance(entry, Unproduced)):
        raise ValueError(f"Nothing in this fork produces sourcetype {name!r}. Missing: {entry.missing}")

    return entry
