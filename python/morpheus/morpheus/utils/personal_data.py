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
What each column this fork emits says about a person, and what may usefully be done to it.

The guide defers retention, lawful basis and minimization to the deploying organization and its counsel, and
that deferral is right: which fields are personal data in a given jurisdiction, on what basis they may be held
and for how long, are not questions a pipeline can answer. What was wrong was that the design also made those
questions *unanswerable*. Nobody could say what personal data the pipeline produced without reading every stage,
there was no mechanism to minimize anything, and so "minimize" could only ever be written down as an intention.

This module is the half an engineer owes counsel: an inventory, derived from the code and checked against it.
`tests/morpheus/utils/test_personal_data.py` asserts that every column the reference pipelines emit appears here
exactly once, so a new feature column fails a test until somebody has decided what it says about a person.

**The classification is of columns, not of rows.** A column's category is what that column on its own contributes
to identifying, locating, or describing a person. `event_time` alone says nothing about who, so it is
operational; `source_ip` alone resolves to a device through the rest of this design, so it is not. A row is
personal data if any column in it is, and dropping `user_principal` while keeping `source_ip` and `event_time`
minimizes nothing.

The six categories:

- `IDENTIFIES` -- names the person or the account they logged in with.
- `ADDRESSES` -- a network or hardware address, which this design exists to resolve to a person's device.
- `LOCATES` -- says where the person was, whether by coordinate, by network, or by which desk they sat at.
- `PROFILES` -- the behavioural history accumulated about them: what they use, when they work, how they deviate
  from their own past. This is the category the design manufactures rather than collects, and it is the one an
  estate is least likely to have thought about.
- `PSEUDONYMS` -- stable identifiers derived from the above. They carry no name and re-identify completely
  against the binding tables, which is the whole point of them.
- `OPERATIONAL` -- about a network element, a flow, or the pipeline, and not about a person.

**Some column names mean different things in different telemetry classes, and a minimization policy that missed
that would be wrong in both directions.** `device_id` is a switch at layers 1 and 2 and a person's laptop at
layer 5; `entity_key` is a switch port in one class and the principal themselves in another, and `context_entity`
and `context_key` are a principal on an identity record and a host on an asset record. They are listed in
`AMBIGUOUS` rather than given a category, and `classify` refuses to answer for them without being told the class.
Guessing would either drop the switch identifier and break the identifier ladder, or keep the laptop and call the
result minimized. `chain_anchor` differs from row to row within one class, so it is in `PER_ROW`, and `classify`
refuses to answer for it even when told the class.

**The layer 3 additions follow the same rule and land in two places.** A flow's counts, ratios, rhythms and TTL
reference are `profiles`: they are what this design derives about a host's behaviour, and a host is a person's
device. The raw protocol fields beside them are `operational`, because a port number or a hop count on its own
says nothing about who, and so are the `_saturated` and `_first_in_window` flags, which describe the tracker's
window rather than the person. `dst_asn_first_seen` is the exception that proves the split: it is permanent
rather than window-scoped, so it records that this source has never reached that network before, which is a fact
about a history rather than about a buffer.

**On pseudonymization.** `pseudonymize` is a keyed HMAC, not a bare digest, because an unkeyed hash of a
username is reversed with a dictionary in the time it takes to write one. Even keyed, it is pseudonymization and
never anonymization: the mapping is stable by design, because unstable pseudonyms would destroy the per-entity
state every stateful stage in this design depends on, and a stable mapping is a mapping. It is a control against
casual access to the SIEM, not a reason to treat the output as no longer personal data. The binding tables that
sit beside it exist to re-identify, and they still will.

**Layer 7 carries the most sensitive columns this fork produces.** `query_name` and `url_path` are browsing
history, and both routinely carry an identifier inside them -- a user's name in an internal hostname, an account
number in a REST path. They are classified as `PROFILES`, because one category per column is what this module
can say, but a reader choosing a minimization policy should treat them as the worst of that category. What makes
them tractable is that no shipped layer 7 rule needs them as they were sent to decide. R-D-L7-005 reads counts the stage
computed, never the path itself, so it answers the same with `url_path` dropped. R-B-L7-001 counts *distinct*
subdomains, and a keyed digest preserves distinctness exactly, so `dns_subdomain` and `query_name` can be
pseudonymized and the rule returns the same answer. Both claims are asserted in
`tests/morpheus/determinism/test_application_harness.py` rather than left here. One rule shows the path: R-B-L7-003
tables `url_path` as the place a secret was sent to, so dropping the column costs that rule's row its destination's
path, and keeping it puts the path in `behavior_risk` too.

The SaaS sub-class adds `target_object`, the name of what a principal read -- a file, a site, a record -- which is
the same kind of column as `url_path` and is treated the same way. Neither SaaS rule reads it: R-B-L7-002 reads a
record count against the principal's own baseline, weighted by a classification the enrichment attached upstream,
and R-P-L7-006 reads a count of distinct object *types*. The name can be dropped at the wire and both rules keep
their answers, which `tests/morpheus/determinism/test_saas_harness.py` asserts against the shipped searches.

The endpoint sub-class adds the paths of the software a host ran, which are `PROFILES` of whoever uses the host and
often carry their name outright, in a per-user install folder. R-B-L7-004 reads the pair the stage derived from
them, with those folders collapsed, and never the paths themselves or the command line, whose hash is still a
profile: a dictionary of common command lines reverses it. The process identifiers are `PSEUDONYMS`, stable and
nameless and fully re-identifying against the EDR's own records. The integrity level and signature status describe
the binary, not the person, and are `OPERATIONAL`; each has a handful of values, so both are in `BOUNDED_DOMAIN`.

A host login names the host logged into, `target_host`, which addresses a device the way `hostname` does; whether
the principal had logged into it before is `target_host_first_seen`, a fact about their history and so a profile.
R-C-005 resolves the login's address to the workstation it was leased to, `login_mac`, which addresses a device the
way `mac_address` does, and on to the port and site the switch saw it at, `login_port_key` and `login_site_id`, which
place a person the way `desk_port_key` does. The journey between a principal's sites, `site_travel_*`, is the
geolocated journey's twin and a profile on the same reasoning; how each hop resolved is operational.

A record at layers 3, 4, 6 and 7 has its source address resolved the same way, through the DHCP leases to a network
interface, `mac_address`, and through the EDR inventory to the machine, `host_key`: both address a device, the way
`hostname` does. The lease and the inventory report each hop rested on, `host_lease_uid` and `host_inventory_uid`,
are `PSEUDONYMS` as `binding_uid` is, and how each hop resolved is operational.

What a client's software and stack say about it are `PROFILES`: the user-agent family and the operating system it
claims, the SYN's options, segment size and window, and the fingerprint they make, describe a person's device the
way `ja4_client` does. The operating system a header claims and the family a stack betrays have a handful of
values each, so both are in `BOUNDED_DOMAIN`. Each client's DNS and HTTP baselines are profiles beside the counts
they measure; the days they are taken over, and whether there are enough, are the trackers' bookkeeping. The name a
client asked a server for, `sni`, is browsing history as `dns_registered_domain` is. A service, by contrast, is not
a person: its window counts, its client novelty and its baseline aggregate everyone who reached it, and are
`OPERATIONAL`, while its key addresses it as `tls_destination_key` addresses a destination. The CMDB's application
behind a server's port is about the application, except the account it runs as, which `IDENTIFIES` that account as
`user_principal` identifies a person's.

**The TC-0 context store is personal data of a different kind, and is classified on the same rule.** Department,
employment status and group membership are organisational facts about an identifiable person rather than behaviour
this design derived, but they describe the person, so they are `PROFILES`; a manager and an asset's owner are other
people, named, so they are `IDENTIFIES`; and a hostname addresses a device the way a MAC address does. The
attributes of an asset -- criticality, data classification, owning team, peer group -- are about the asset and are
`OPERATIONAL`. `context_entity` and `context_key` hold a principal on an identity record and a host on an asset
record, so they are in `AMBIGUOUS` for the same reason `entity_key` is. The valid and recorded instants are
operational on the same reasoning as `event_time`, although together with a principal they are a start date and a
leaving date, which is why the row, not the column, is what counts as personal data.

**A keyed hash over a bounded domain is not minimization at all**, which `BOUNDED_DOMAIN` names and
`morpheus.stages.lineage.minimization_stage.MinimizationStage` refuses. There are about two hundred and fifty
country codes and exactly twenty-four hours; whoever holds the output can count how often each digest appears
and read the mapping off the frequencies, and no key prevents that. Those columns have to be dropped or kept,
and the choice is between the feature and the field. Fields bounded by the estate rather than by their own
definition -- `site_id`, `switch_id`, `app` -- are usually just as weak in practice, and the stage cannot know
that from the schema, so it does not refuse them. It is the caller's job to notice that an estate with nine
sites has a nine-value domain.
"""

import hashlib
import hmac
import typing

from morpheus.utils.entity_key import is_missing
from morpheus.utils.entity_key import render_integral

IDENTIFIES = "identifies"
ADDRESSES = "addresses"
LOCATES = "locates"
PROFILES = "profiles"
PSEUDONYMS = "pseudonyms"
OPERATIONAL = "operational"

CATEGORIES = (IDENTIFIES, ADDRESSES, LOCATES, PROFILES, PSEUDONYMS, OPERATIONAL)

PERSONAL_CATEGORIES = (IDENTIFIES, ADDRESSES, LOCATES, PROFILES, PSEUDONYMS)
"""Every category except `OPERATIONAL`. What this fork emits that is about a person at all."""

# yapf: disable -- yapf folds a one-line comment onto the entry above it, which would attach each note below to
# the column before the ones it describes.
_IDENTIFIES = (
    "ctx_manager",
    "ctx_object_owner",
    "ctx_owner",
    "desk_identity",
    "dot1x_identity",
    "manager",
    "owner",
    "saas_baseline_key",
    "session_id",
    "session_key",
    "user_principal",
    # The owner of the host a flow reached, from the inventory.
    "dst_ctx_owner",
    # The account an application runs as, from the CMDB, and as it rides on an event.
    "service_account",
    "ctx_application_service_account",
    # Who answers for a port, a device or a VLAN, from the network inventory, as it rides on an event.
    "ctx_port_owner",
    "ctx_device_owner",
    "ctx_vlan_owner",
)

_ADDRESSES = (
    "arp_sender_ip",
    "arp_sender_mac",
    "arp_target_ip",
    "dest_ip",
    "dst_ip",
    "dst_reached_ip",
    "flow_id",
    "flow_pair_key",
    "nat_dst_ip",
    "nat_src_ip",
    "hostname",
    "http_client_key",
    "login_mac",
    "mac",
    "mac_address",
    "source_ip",
    "src_ip",
    "target_host",
    "tls_client_key",
    "tls_destination_key",
    "tls_pair_key",
    "transfer_triple",
    # A host's name as the inventory keys it, at layers 5 and 7.
    "endpoint_host",
    "target_host_key",
    # The machine a source address resolved to through the leases and the inventory, at layers 3, 4, 6 and 7.
    "host_key",
    # A DNS client, the service a connection reached, and a server the CMDB maps.
    "dns_client_key",
    "service_key",
    "server_address",
)

_LOCATES = (
    "auth_port_key",
    "desk_port_key",
    "login_port_key",
    "login_site_id",
    "port_id",
    "port_key",
    "resolved_port_key",
    "site_id",
    "source_asn",
    "source_city",
    "source_country",
    "source_latitude",
    "source_longitude",
    "source_region",
    "switch_id",
    "user_location",
    # The port and the neighbour port it is cabled to, at layer 1.
    "link_key",
    # The same port by its interface index, and by the names it was reported under before an anchor kept its key.
    "if_index",
    "reported_entity_key",
)

_PROFILES = (
    "app",
    "app_first_seen",
    "appincrement",
    "appincrement_z_loss",
    "asns_in_window",
    "asns_in_window_saturated",
    "asns_in_window_z_loss",
    "auth_attempts",
    "auth_attempts_in_window",
    "auth_attempts_in_window_z_loss",
    "auth_elapsed_seconds",
    "auth_failed_then_succeeded",
    "auth_failures_in_window",
    "auth_failures_in_window_z_loss",
    "auth_result",
    "auth_unpaired",
    "bgp_as_dst",
    "byte_asymmetry",
    "bytes_in",
    "bytes_out",
    "cadence_mature",
    "cadence_samples",
    "cert_issuer_new_to_estate",
    "client_app",
    "command_line_hash",
    "consecutive_auth_failures",
    "consecutive_mfa_denials",
    "ctx_department",
    "ctx_employment_status",
    "ctx_groups",
    "department",
    "device_first_seen",
    "deviceincrement",
    "deviceincrement_z_loss",
    "dns_mean_label_length",
    "dns_registered_domain",
    "dns_subdomain",
    "dns_subdomain_entropy",
    "dns_subdomains_per_domain",
    "dns_subdomains_per_domain_baseline",
    "dns_subdomains_per_domain_ratio",
    "dns_domains_per_client",
    "dns_domains_per_client_baseline",
    "dns_domains_per_client_ratio",
    "dns_nxdomain_in_window",
    "dns_answered_in_window",
    "dns_nxdomain_ratio",
    "http_distinct_paths_baseline",
    "http_distinct_paths_ratio",
    "http_ua_family",
    "http_ua_os",
    "http_ua_family_first_seen",
    "sni",
    "bytes_total",
    "tcp_options_order",
    "tcp_mss",
    "tcp_window_initial",
    "stack_fingerprint",
    "stack_os_family",
    "stack_fingerprint_first_seen",
    # Who made the network card in the device behind a port, as the user agent says what software a client ran:
    # a person's laptop, phone or the computer they plugged in under the desk.
    "mac_oui",
    "oui",
    "dot1x_result",
    "drift_acceleration",
    "drift_baseline_sigma",
    "drift_forecast_next",
    "drift_mature",
    "drift_rise_sigmas",
    "drift_rising_windows",
    "drift_run_restarted",
    "drift_total_rise",
    "drift_trend_per_window",
    "drift_velocity",
    "drift_windows_to_ceiling",
    "cert_destination_is_global",
    "cert_issuer_differs",
    "cert_issuer_distinct",
    "cert_issuer_established",
    "cert_self_signed",
    "cert_self_signed_external",
    "cert_validity_days",
    "certificate_fingerprint_sha256",
    "certificate_issuer",
    "certificate_not_after",
    "certificate_not_before",
    "cipher_downgraded",
    "cipher_floor",
    "cipher_floor_tier",
    "cipher_rank",
    "cipher_suite",
    "cipher_tier",
    "content_category_crossed",
    "content_category_declared",
    "content_category_detected",
    "content_type_declared",
    "content_type_detected",
    "data_len",
    "dst_asn_first_seen",
    "dst_is_multicast",
    "dst_is_estate",
    "dst_is_private",
    "dst_is_management",
    "dst_is_reserved",
    "dst_port",
    "dst_reached_port",
    "dst_ports_per_src",
    "crosses_zones",
    "direction_basis",
    "dst_service_first_seen",
    "dst_zone",
    "flow_counted",
    "flow_duplicate",
    "flow_role",
    "nat_dst_port",
    "nat_src_port",
    "src_is_estate",
    "src_zone",
    "traffic_direction",
    "dsts_per_src",
    "employment_status",
    "endpoint_host_seen",
    "endpoint_mature",
    "endpoint_pair",
    "endpoint_pair_novel",
    "endpoint_peer_seen",
    "flow_ack",
    "flow_ackpush_ratio",
    "flow_all",
    "flow_bpp",
    # R-B-L4-001's model over a host's flows, and R-B-L7-003's over the bodies it sent: what a model concluded about
    # one client's traffic, and the body itself, which is content a person wrote and the most sensitive column here.
    "abp_anomalous",
    "abp_score",
    "request_body",
    "sid_address_score",
    "sid_bank_acct_score",
    "sid_credit_card_score",
    "sid_email_score",
    "sid_govt_id_score",
    "sid_name_score",
    "sid_password_score",
    "sid_phone_num_score",
    "sid_secret_keys_score",
    "sid_user_score",
    "sid_labels",
    "flow_bpp_envelope",
    "flow_bpp_envelope_breached",
    "flow_bpp_envelope_ratio",
    "flow_data_len",
    "flow_data_len_envelope",
    "flow_data_len_envelope_breached",
    "flow_data_len_envelope_ratio",
    "flow_fin",
    "flow_fin_ratio",
    "flow_interval_cv",
    "flow_intervals",
    "flow_mean_interval_ns",
    "flow_ppm",
    "flow_psh",
    "flow_rst",
    "flow_rst_ratio",
    "flow_size_cv",
    "flow_syn",
    "flow_syn_ratio",
    "group_name",
    "hour_share",
    "hour_surprise_bits",
    "hour_surprise_bits_z_loss",
    "hour_unseen",
    "http_2xx_in_window",
    "http_4xx_in_window",
    "http_4xx_to_2xx_ratio",
    "http_distinct_paths",
    "image_path",
    "internal_dst_ratio",
    "internal_dsts_in_window",
    "ip_ttl_distinct",
    "ip_ttl_established",
    "ip_ttl_shift",
    "ip_ttl_shifted",
    "ja4_client",
    "ja4_client_changed",
    "ja4_client_distinct",
    "ja4_client_first_seen",
    "ja4_client_observations",
    "local_hour",
    "local_weekday",
    "location_first_seen",
    "locincrement",
    "locincrement_z_loss",
    "logcount",
    "logcount_saturated",
    "logcount_z_loss",
    "max_abs_z",
    "mean_abs_z",
    "mfa_attempts_in_window",
    "operation",
    "parent_image_path",
    "query_name",
    "record_count",
    "saas_baseline_mature",
    "saas_baseline_samples",
    "saas_object_types_in_week",
    "saas_record_baseline",
    "saas_record_ratio",
    "site_travel_distance_km",
    "site_travel_elapsed_floored",
    "site_travel_elapsed_ns",
    "site_travel_kmh",
    "site_travel_status",
    "target_host_first_seen",
    "target_object",
    "target_object_type",
    "tls_version",
    "url_path",
    "user_agent",
    "validation_result",
    "mfa_challenge",
    "mfa_denials_in_window",
    "mfa_denied_then_approved",
    "mfa_ratio",
    "mfa_ratio_z_loss",
    "mfa_result",
    "mfa_used",
    "risk_counts_saturated",
    "session_action",
    "session_duration_ns",
    "session_duration_s",
    "session_out_of_order",
    "session_starts",
    "session_unpaired",
    "srcs_per_dst",
    "token_type",
    "travel_distance_km",
    "travel_elapsed_floored",
    "travel_elapsed_ns",
    "travel_kmh",
    "travel_status",
    "weekday_share",
    "weekday_surprise_bits",
    "weekday_surprise_bits_z_loss",
    "weekday_unseen",
    # Identity context at layer 5, and each session measured against the principal's own.
    "account_type",
    "privilege_level",
    "ctx_account_type",
    "ctx_privilege_level",
    "session_lifecycle",
    "session_duration_baseline",
    "session_duration_ratio",
    "session_duration_mature",
    # Each host's own history at layer 3, and how far this hour stands above it.
    "dsts_per_src_step",
    "dsts_per_src_baseline_max",
    "srcs_per_dst_step",
    "srcs_per_dst_baseline_max",
    "byte_asymmetry_step",
    "byte_asymmetry_baseline_max",
    # How much a port carries, which on an access port is how much whoever sits at it sends and receives, and an
    # 802.1X exchange against its port's.
    "if_hc_in_octets",
    "if_hc_out_octets",
    "if_hc_in_octets_delta",
    "if_hc_out_octets_delta",
    "bits_in_per_second",
    "bits_out_per_second",
    "bits_per_second",
    "bits_per_second_baseline_max",
    "bits_per_second_baseline_min",
    "bits_per_second_step",
    "utilization",
    "auth_elapsed_ratio",
    # A workstation's hour as one row: how much happened in it, and how far each part of it
    # sits from what its peer group's model expected.
    "frame_rows",
    "endpoint_novel_pairs",
    "dsts_per_src_step_z_loss",
    "internal_dst_ratio_z_loss",
    "byte_asymmetry_z_loss",
    "ja4_client_distinct_z_loss",
    "endpoint_novel_pairs_z_loss",
)

ORGANISATIONAL_PROFILE_COLUMNS = ("account_type",
                                  "privilege_level",
                                  "ctx_account_type",
                                  "ctx_privilege_level",
                                  "ctx_department",
                                  "ctx_employment_status",
                                  "ctx_groups")
"""The profile columns that describe a person's place in the organisation rather than their behaviour: what the
TC-0 identity store and its join carry onto a row. Every other profile column is a behavioural measurement, and the
documents quote the two counts; this tuple is what makes the split a number a test can recompute."""

_PSEUDONYMS = (
    "binding_uid",
    "community_id",
    "community_id_translated",
    "context_uid",
    "ctx_object_version_uids",
    "ctx_version_uids",
    "event_uid",
    "lineage_id",
    "origin_hash",
    "parent_process_guid",
    "process_guid",
    "row_key",
    # The inventory versions a flow's destination context rests on.
    "dst_ctx_version_uids",
    # The lease and the inventory report a record's machine was resolved through.
    "host_inventory_uid",
    "host_lease_uid",
    # The bindings a sign-in was resolved to a port through: the directory entry and supplicant binding at the
    # estate's desks, the lease and MAC binding behind R-C-005's logins.
    "desk_binding_uid",
    "desk_identity_uid",
    "login_lease_uid",
    "login_port_uid",
    # The session interval a packet, handshake or export was placed in by its source address.
    "session_binding_uid",
    # The CMDB versions an event's application rests on.
    "ctx_application_version_uids",
    "ctx_port_version_uids",
    "ctx_device_version_uids",
    "ctx_vlan_version_uids",
)

_OPERATIONAL = (
    # What the network inventory says a port, a device or a VLAN is, and the join's bookkeeping: the hardware's
    # commissioning level, what the object is for and how much it matters, which describe the estate, not a person.
    "commissioning_rx_dbm",
    "designation",
    "object_kind",
    "ctx_port_commissioning_rx_dbm",
    "ctx_port_criticality",
    "ctx_port_designation",
    "ctx_port_found",
    "ctx_port_knowledge",
    "ctx_port_recorded_at",
    "ctx_device_criticality",
    "ctx_device_device_role",
    "ctx_device_found",
    "ctx_device_knowledge",
    "ctx_device_owning_team",
    "ctx_device_recorded_at",
    "ctx_vlan_criticality",
    "ctx_vlan_designation",
    "ctx_vlan_found",
    "ctx_vlan_knowledge",
    "ctx_vlan_recorded_at",
    # A service's own window, novelty and baseline, which aggregate its clients rather than describing any one; how
    # its key was chosen; and the application the CMDB maps a server's port to, which is about the application.
    "service_bytes_in_window",
    "service_client_fingerprint_first_seen",
    "service_client_fingerprints",
    "service_clients_baseline",
    "service_clients_baseline_days",
    "service_clients_baseline_mature",
    "service_clients_in_window",
    "service_clients_ratio",
    "service_clients_saturated",
    "service_connections_in_window",
    "service_key_source",
    "ctx_application_criticality",
    "ctx_application_data_classification",
    "ctx_application_found",
    "ctx_application_knowledge",
    "ctx_application_name",
    "ctx_application_owning_team",
    "ctx_application_recorded_at",
    "name",
    "server_port",
    # A resolver's answer, as a proxy's status code is; and the trackers' bookkeeping, as for every other baseline.
    "response_code",
    "dns_domains_saturated",
    "dns_subdomains_per_domain_baseline_days",
    "dns_subdomains_per_domain_baseline_mature",
    "dns_domains_per_client_baseline_days",
    "dns_domains_per_client_baseline_mature",
    "http_distinct_paths_baseline_days",
    "http_distinct_paths_baseline_mature",
    "arp_count_in_window",
    "arp_is_gratuitous",
    "arp_operation",
    "arp_sender_ip_excluded",
    "bind_end",
    "bind_end_observed",
    "bind_end_reason",
    "bind_gap_ns",
    "bind_observations",
    "bind_provisional",
    "bind_start",
    "chain_anchor_source",
    "change",
    "collector_id",
    "collector_seq",
    "context_attributes",
    "context_kind",
    "context_refused",
    "counter_reset",
    "counter_wrapped",
    "crc_errors",
    "crc_errors_delta",
    "criticality",
    "ctx_criticality",
    "ctx_data_classification",
    "ctx_found",
    # A port reported under a name other than the one its anchor keeps, as its other change flags are.
    "identity_renamed",
    "ctx_knowledge",
    "ctx_object_criticality",
    "ctx_object_data_classification",
    "ctx_object_found",
    "ctx_object_knowledge",
    "ctx_object_owning_team",
    "ctx_object_peer_group",
    "ctx_object_recorded_at",
    "ctx_owning_team",
    "ctx_peer_group",
    "ctx_recorded_at",
    "data_classification",
    "day_is_late",
    "day_revision",
    "day_sealed_by",
    "day_window_complete",
    "day_window_end_ns",
    "cert_issuer_mature",
    "cert_issuer_saturated",
    "cipher_mature",
    "cipher_saturated",
    "cipher_unrecognized",
    "content_category_unclassified",
    "day_window_id",
    "day_window_start_ns",
    "dest_port",
    "directory_resolution",
    "dns_subdomains_saturated",
    "dst_ports_per_src_first_in_window",
    "dst_ports_per_src_saturated",
    "dsts_per_src_first_in_window",
    "dsts_per_src_saturated",
    "endpoint_host_only",
    "endpoint_integrity",
    "endpoint_peer_group",
    "event_time",
    "flow_bpp_envelope_mature",
    "flow_data_len_envelope_mature",
    "flow_regularity_mature",
    "flow_regularity_saturated",
    "gratuitous_arp_count",
    "gratuitous_arp_ratio",
    "gratuitous_arp_ratio_saturated",
    "http_method",
    "http_status_class",
    "http_window_saturated",
    "if_last_change",
    "input_discards",
    "input_discards_delta",
    "integrity_level",
    "internal_dst_ratio_saturated",
    "interval_seconds",
    "ip_ttl",
    "ip_ttl_mature",
    "ip_ttl_saturated",
    "is_late",
    "ja4_client_saturated",
    "link_flap_device_reset",
    "link_flap_last_change_inconsistent",
    "link_flap_unpolled",
    "link_flaps",
    "link_flaps_in_window",
    "lldp_neighbor_chassis_id",
    "lldp_neighbor_chassis_id_changed",
    "lldp_neighbor_chassis_id_distinct_count",
    "lldp_neighbor_chassis_id_first_seen",
    "login_lease_resolution",
    "login_port_resolution",
    "host_inventory_resolution",
    "host_lease_resolution",
    "session_resolution",
    "macs_claiming_sender_ip",
    "macs_claiming_sender_ip_saturated",
    "macs_per_port",
    "macs_per_port_baseline_buckets",
    "macs_per_port_baseline_mature",
    "macs_per_port_baseline_max",
    "macs_per_port_first_in_window",
    "macs_per_port_saturated",
    "macs_per_port_step",
    "oper_status",
    "optical_rx_dbm",
    "optical_rx_dbm_baseline",
    "optical_rx_dbm_baseline_samples",
    "optical_rx_dbm_deviation",
    "optical_rx_dbm_days_to_floor",
    "optical_rx_dbm_floor_dbm",
    "optical_rx_dbm_forecast_status",
    "optical_rx_dbm_trend_db_per_day",
    "optical_rx_dbm_trend_residual_db",
    "optical_rx_dbm_trend_samples",
    "optical_rx_dbm_trend_significance",
    "optical_tx_dbm",
    "optical_tx_dbm_baseline",
    "optical_tx_dbm_baseline_samples",
    "optical_tx_dbm_deviation",
    "osi_layer",
    "ouis_per_vlan",
    "ouis_per_vlan_first_in_window",
    "ouis_per_vlan_saturated",
    "output_discards",
    "output_discards_delta",
    "owning_team",
    "peer_group",
    "ports_per_mac",
    "ports_per_mac_first_in_window",
    "ports_per_mac_saturated",
    "probe_id",
    "protocol",
    "query_type",
    "recorded_at",
    "resolution_method",
    "resolution_methods",
    "result",
    "rollup_time_ns",
    "resolved_vlan_id",
    "revision",
    "saas_baseline_saturated",
    "saas_operation_failed",
    "saas_week_id",
    "sample_out_of_order",
    "schema_version",
    "sealed_by",
    "signature_status",
    "source_seq",
    "src_port",
    "srcs_per_dst_first_in_window",
    "srcs_per_dst_saturated",
    "status_code",
    "supplicant_resolution",
    "symbol_errors",
    "symbol_errors_delta",
    "tcp_flags",
    "telemetry_class",
    "transceiver_serial",
    "transceiver_serial_changed",
    "transceiver_serial_distinct_count",
    "transceiver_serial_first_seen",
    "transceiver_type",
    "uptime",
    "valid_from",
    "valid_to",
    "vlan_id",
    "week_is_late",
    "week_revision",
    "week_sealed_by",
    "week_window_complete",
    "week_window_end_ns",
    "week_window_id",
    "week_window_start_ns",
    "window_complete",
    "window_end_ns",
    "window_id",
    "window_seq",
    "window_start_ns",
    # The determinism envelope and the model stamp: what produced the row, and nothing about whom it concerns.
    "code_commit",
    "config_hash",
    "determinism_tier",
    "feature_schema_version",
    "image_digest",
    "abp_model_version",
    "model_fallback_used",
    "model_version",
    "sid_model_version",
    "pipeline_fingerprint",
    "reference_data",
    "resumed_from_state",
    "rng_seed",
    # A single-record session's bounds: timestamps, like event_time.
    "session_start",
    "session_end",
    # What kind of host an asset is, and the layer 3 destination's context and baseline maturity.
    "device_role",
    "os_family",
    "os_version",
    "ctx_device_role",
    "ctx_os_family",
    "ctx_os_version",
    "dst_ctx_criticality",
    "dst_ctx_device_role",
    "dst_ctx_found",
    "dst_ctx_knowledge",
    "dst_ctx_recorded_at",
    "dsts_per_src_baseline_buckets",
    "dsts_per_src_baseline_mature",
    "srcs_per_dst_baseline_buckets",
    "srcs_per_dst_baseline_mature",
    "byte_asymmetry_baseline_buckets",
    "byte_asymmetry_baseline_mature",
    # A port's error rates, speed, neighbour port and history depth, a VLAN's vendor history, an 802.1X port's own
    # distribution, and what a MAC table row says happened.
    "error_rate",
    "error_rate_baseline_max",
    "error_rate_baseline_buckets",
    "error_rate_baseline_mature",
    "error_rate_step",
    "discard_rate",
    "link_speed_bps",
    "lldp_neighbor_port_id",
    "bits_per_second_baseline_buckets",
    "bits_per_second_baseline_mature",
    "vlan_key",
    "ouis_per_vlan_baseline_max",
    "ouis_per_vlan_baseline_buckets",
    "ouis_per_vlan_baseline_mature",
    "ouis_per_vlan_step",
    "auth_elapsed_p99",
    "auth_elapsed_samples",
    "mac_action",
    # Whether a port has carried a vendor before, which is the port's history rather than any device's; and a switch
    # or router's own poll and what it derives: its restarts, configuration and routing table, about the device.
    "oui_first_seen_on_port",
    "device_key",
    "sys_uptime",
    "running_config_hash",
    "cpu_util",
    "mem_util",
    "route_count",
    "bgp_peer_count",
    "syslog_rate",
    "device_rebooted",
    "device_reboots_in_bucket",
    "device_reboot_baseline",
    "device_reboot_baseline_mature",
    "device_reboot_rising_buckets",
    "config_changed",
    "config_first_seen",
    "config_change_in_window",
    "route_count_delta",
    # The envelope's account of the collector and its clock, the tenant the record belongs to, and the pipeline's
    # own refusals and counts: what a health search groups by, and nothing about whom a record concerns. The tenant
    # is an organization, and the exporter a router.
    "observed_time",
    "ingest_time",
    "clock_source",
    "clock_offset_ms",
    "sampling_policy",
    "tenant_id",
    "exporter_id",
    "envelope_valid",
    "envelope_defects",
    "clock_quarantined",
    "quarantine_reason",
    "quarantined_from",
    "clock_refused",
    "collector_seq_gap",
    "collector_seq_regressed",
    "auth_abandoned",
    "session_abandoned",
    "session_unclassified",
)
# yapf: enable

COLUMNS: dict[str, str] = {}

for (_category, _names) in ((IDENTIFIES, _IDENTIFIES), (ADDRESSES, _ADDRESSES), (LOCATES, _LOCATES),
                            (PROFILES, _PROFILES), (PSEUDONYMS, _PSEUDONYMS), (OPERATIONAL, _OPERATIONAL)):
    for _name in _names:
        COLUMNS[_name] = _category

AMBIGUOUS: dict[str, dict[str, str]] = {
    "device_id": {
        "tc1": OPERATIONAL, "tc1_binding": OPERATIONAL, "tc5_auth": ADDRESSES, "tc5_session": ADDRESSES
    },
    "entity_key": {
        "tc1": LOCATES,
        "tc1_binding": LOCATES,
        "tc2_arp": ADDRESSES,
        "tc2_auth": LOCATES,
        "tc2_binding": ADDRESSES,
        "tc2_mac": LOCATES,
        "tc5_auth": IDENTIFIES,
        "tc5_session": IDENTIFIES,
    },
    "context_entity": {
        "tc0_identity": IDENTIFIES, "tc0_asset": ADDRESSES, "tc0_application": ADDRESSES, "tc0_network": LOCATES
    },
    "context_key": {
        "tc0_identity": IDENTIFIES, "tc0_asset": ADDRESSES, "tc0_application": ADDRESSES, "tc0_network": LOCATES
    },
}
"""Column names whose meaning depends on which telemetry class the row belongs to.

`device_id` is the switch that reported a port at layers 1 and 2 and the laptop a person authenticated from at
layer 5. `entity_key` holds whatever that class's subject is, which Part 2 defines separately per layer: a port,
a MAC, or the principal. A policy applied by column name alone would either strip the switch identifier and
break the identifier ladder, or leave a person's laptop in the output and call it minimized.
"""

PER_ROW: dict[str, str] = {
    "chain_anchor": "chain_anchor_source",
}
"""Columns whose category is decided per row rather than per class, and the column that records the decision.

`ChainAnchorStage` copies the first candidate that matched, so one frame's `chain_anchor` holds a port on the
rows the ladder resolved and the principal on the rows it did not, and `chain_anchor_source` says which for each.
There is no per-class answer to give, so `classify` refuses rather than picking the one that is right more often,
and a policy has to name the column explicitly alongside the candidates it was copied from. Pseudonymizing an
anchor and leaving the column it was copied from is the same mistake as pseudonymizing one name for a person, and
it is caught the same way.
"""

# yapf: disable -- yapf folds a one-line comment onto the entry above it, which would attach each note below to
# the column before the ones it describes.
BOUNDED_DOMAIN = frozenset({
    "http_ua_os",
    "stack_os_family",
    "arp_operation",
    "auth_result",
    "cipher_floor",
    "cipher_floor_tier",
    "cipher_rank",
    "cipher_suite",
    "cipher_tier",
    "content_category_declared",
    "content_category_detected",
    "ctx_employment_status",
    "dot1x_result",
    "employment_status",
    "endpoint_integrity",
    "http_method",
    "http_status_class",
    "integrity_level",
    "local_hour",
    "local_weekday",
    "mfa_result",
    "oper_status",
    "optical_rx_dbm_forecast_status",
    "osi_layer",
    "protocol",
    "query_type",
    "resolved_vlan_id",
    "result",
    "session_action",
    "signature_status",
    "site_travel_status",
    "source_country",
    "source_region",
    "status_code",
    "tcp_flags",
    "telemetry_class",
    "tls_version",
    "token_type",
    "travel_status",
    "validation_result",
    "vlan_id",
    # A handful of values each, so a digest of one is a lookup, not a pseudonym.
    "account_type",
    "privilege_level",
    "ctx_account_type",
    "ctx_privilege_level",
    "session_lifecycle",
    "session_duration_mature",
})
"""Columns whose set of possible values is fixed by the field's own definition rather than by the estate's size.

Hashing one of these is not minimization however good the key is. Count how often each digest appears and the
mapping falls out of the frequencies: one value in four for a weekday, one in twenty-four for an hour, and a
country distribution that in most estates is a single value with a long tail. The choice for these columns is to
keep them or to drop them.

Not a complete list of the weak ones, and cannot be. `site_id`, `switch_id` and `app` are bounded by the estate
instead, which is usually small too, and no schema can say how small.
"""
# yapf: enable

DEFAULT_DIGEST_LENGTH = 32
"""Hex characters kept from each pseudonym, matching `morpheus.utils.lineage`'s own identifiers."""

MINIMUM_KEY_BYTES = 16
"""Shortest key accepted. Below this the HMAC's own strength stops being the thing that protects the mapping."""


def classify(column: str, telemetry_class: typing.Optional[str] = None) -> str:
    """
    What a column says about a person.

    Parameters
    ----------
    column : str
        The column name.
    telemetry_class : str, optional
        Which class the row belongs to. Required for the names in `AMBIGUOUS` and ignored for the rest.

    Returns
    -------
    str
        One of `CATEGORIES`.

    Raises
    ------
    KeyError
        If the column is not classified, which for a column this fork emits means nobody has decided yet.
    ValueError
        If the column is ambiguous and no class was given, the class is one this column has no entry for, or
        the column is one of `PER_ROW` and has no single category to give.
    """
    if (column in PER_ROW):
        raise ValueError(f"{column!r} holds whichever candidate matched, so its category is a property of the "
                         f"row rather than of the class; {PER_ROW[column]!r} records which. Name it explicitly "
                         f"in a policy, together with the columns it is copied from.")

    if (column in AMBIGUOUS):
        meanings = AMBIGUOUS[column]

        if (telemetry_class is None):
            raise ValueError(f"{column!r} means different things in different telemetry classes "
                             f"({sorted(set(meanings.values()))}); name the class rather than guessing")

        if (telemetry_class not in meanings):
            raise ValueError(f"{column!r} is ambiguous and has no recorded meaning for telemetry class "
                             f"{telemetry_class!r}. Add one rather than letting it fall through to a default.")

        return meanings[telemetry_class]

    if (column not in COLUMNS):
        raise KeyError(f"{column!r} is not classified. A column this fork emits has to say what it tells "
                       f"somebody about a person before it can be minimized or deliberately kept.")

    return COLUMNS[column]


def columns_in(category: str, telemetry_class: typing.Optional[str] = None) -> list[str]:
    """
    Every classified column in one category, sorted.

    Parameters
    ----------
    category : str
        One of `CATEGORIES`.
    telemetry_class : str, optional
        When given, the ambiguous columns are resolved for that class and included where they match.

    Returns
    -------
    list of str
    """
    if (category not in CATEGORIES):
        raise ValueError(f"{category!r} is not one of {list(CATEGORIES)}")

    found = [column for (column, assigned) in COLUMNS.items() if assigned == category]

    if (telemetry_class is not None):
        found.extend(column for (column, meanings) in AMBIGUOUS.items() if meanings.get(telemetry_class) == category)

    return sorted(found)


def personal_columns(present: typing.Iterable[str], telemetry_class: typing.Optional[str] = None) -> list[str]:
    """
    Which of the columns actually present say something about a person.

    Parameters
    ----------
    present : iterable of str
        The frame's columns. Unclassified names raise, because silently treating an unknown column as
        operational is how a new feature reaches a SIEM unconsidered. The `PER_ROW` columns count as personal
        without a category, since every candidate they can hold is one.
    telemetry_class : str, optional
        Passed to `classify` for the ambiguous names.

    Returns
    -------
    list of str
        Sorted, and holding only columns in `PERSONAL_CATEGORIES`.
    """
    found = []

    for column in present:
        # A per-row column holds a personal value whichever candidate won -- a port or a principal, never
        # something operational -- so it counts without having to say which.
        if (column in PER_ROW or classify(column, telemetry_class) in PERSONAL_CATEGORIES):
            found.append(column)

    return sorted(found)


def _key_bytes(key: typing.Union[str, bytes]) -> bytes:
    if (isinstance(key, str)):
        key = key.encode("utf-8")

    if (not isinstance(key, bytes)):
        raise TypeError(f"key must be str or bytes, received {type(key).__name__}")

    if (len(key) < MINIMUM_KEY_BYTES):
        raise ValueError(f"key must be at least {MINIMUM_KEY_BYTES} bytes; a short key is the weakest part of "
                         f"a construction whose whole job is to be hard to invert")

    return key


def pseudonymize(values: typing.Sequence,
                 key: typing.Union[str, bytes],
                 digest_length: int = DEFAULT_DIGEST_LENGTH) -> list:
    """
    Replace a column's values with keyed digests, stably.

    A keyed HMAC rather than a bare hash: `sha256("alice@example.com")` is recovered from a wordlist, and an
    estate's directory is a wordlist. The key is required and has no default for the same reason.

    Stable by construction, because the alternative does not work here. Every stateful stage in this design keys
    per-entity history on the entity's identifier, and a pseudonym that changed between runs would split one
    person's history into as many people as there were runs. Stability is also exactly what keeps this
    pseudonymization rather than anonymization, and nothing downstream should be described as anonymous.

    Nulls (`None`, NaN, `pandas.NA`) are preserved as nulls. Hashing the absence of a value would manufacture a
    value, and an entity whose identifier is missing would acquire a stable identity it never had.

    Parameters
    ----------
    values : sequence
        The column's values.
    key : str or bytes
        The HMAC key, at least `MINIMUM_KEY_BYTES` long. Hold it outside the pipeline's output and rotate it
        knowing that rotation breaks every join against digests produced under the old one.
    digest_length : int, default = 32
        Hex characters kept.

    Returns
    -------
    list
        One digest per input value, `None` where the input was null.
    """
    if (digest_length <= 0):
        raise ValueError(f"digest_length must be positive, received {digest_length}")

    secret = _key_bytes(key)
    digests = []

    for value in values:
        if (is_missing(value)):
            digests.append(None)
            continue

        # A whole number renders as an integer whatever type carries it, so an identifier column widened to float
        # by a missing sibling row keeps the pseudonyms it had before the widening.
        text = render_integral(value)
        rendered = (str(value) if text is None else text).encode("utf-8")
        digests.append(hmac.new(secret, rendered, hashlib.sha256).hexdigest()[:digest_length])

    return digests
