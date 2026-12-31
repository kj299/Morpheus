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
What kind of places a layer 3 source reaches, and how lopsided the traffic to them is.

The counts in {py:class}`~morpheus.stages.telemetry.tc3_cardinality_stage.TC3CardinalityStage` say how many. This
says what kind, which is what turns a number into a rule. Four hundred destinations is a scan when they are
inside the estate and a busy web browser when they are not, and R-B-L3-001 requires both conditions for exactly
that reason.

**Inside the estate is the estate's to say.** Given `internal_column`, which `TC3DirectionStage` writes from the
estate's own list of networks, the internal proportion is taken over that. Without one it falls back to the classifier
below, with the limits it describes.

**The classification comes from {py:mod}`~morpheus.parsers.ip`, not from a private copy.** It is already in
Morpheus, it is vectorized over both frame libraries, and it follows Python's `ipaddress` semantics rather than
an intuition about what looks internal. Those semantics are worth knowing before thresholding on them: loopback
and the reserved ranges are `is_private`, so "internal" here means "not routable on the public internet" rather
than "belongs to this estate". An estate whose internal space is a routable allocation it owns will find this
feature says the opposite of what it means, and so will one whose hosts talk over IPv6, which the classifier does not
read at all. Both should classify against their own network list instead.

`dst_is_reserved` and `dst_is_multicast` are kept as their own columns rather than folded into the ratio because
R-D-L3-003 is a different kind of rule: low volume, high signal, and about a single flow rather than about a
proportion. Traffic to a reserved range leaving an egress point is not a matter of degree.

**The ratio survives sampling and the counts do not.** A 1:1000 feed destroys a distinct-destination count at
the low true counts that matter and leaves a proportion roughly intact, so an estate that cannot collect
unsampled has this feature and not the other one. That is the whole of the guide's advice on the subject made
into two stages, so the choice is visible in a pipeline definition rather than buried in a rule comment.

**Byte asymmetry is `bytes_out / (bytes_in + 1)`**, the guide's own formula, and the plus one is load-bearing
rather than cosmetic: an exfiltration flow's defining shape is that nothing came back, so the denominator is
zero exactly when the feature matters most.

The destination ASN's novelty is per source and permanent, not windowed --
{py:mod}`~morpheus.utils.value_novelty` answers "has this source ever reached this network", which is the
question worth asking about a first contact. A source opens many flows in one timestamp, so flows at one instant
are measured against the networks it reached before that instant, never against each other, and a burst to a new
network reads as novel in every flow of it whatever order the collector listed them in. A flow that stayed inside
says something about both histories below: a source that has only ever talked inside has been seen reaching no outside
network, so its first one is new to it and not the start of its history.

**A service is new to a source once.** `dst_service_first_seen` is the same question asked of what `service_columns`
name: whether this source has ever used this port, by this protocol, in this part of the estate. A workstation's first
remote desktop session into the server zone is one row in a year of flows, and no count would show it. A flow whose
service has no name, to the outside or to a network the estate's list gives no zone, is likewise part of the history
without being a service.

**A repeat can still say something new.** With `role_column`, the network's novelty is read from every record the
source itself opened, a repeat included. Exporters differ in what they know: an access router that carries no routes
to the internet reports a flow with no autonomous system, the border router reports it again with one, and which of
the two is the repeat is a matter of milliseconds. The proportion and the services are still taken once per flow. A
record of the other end's reply carries no asymmetry, because what a server sent in answer is not what it uploaded.

**A management destination is the estate's to name.** `dst_is_management` is true for a flow to an address inside
one of `management_prefixes` -- the switches', routers' and controllers' own interfaces, which the estate's
`vlan_designations` lookup records against their VLAN -- and false outside them. No classifier can know which of an
estate's private ranges carry its management plane, so without a list the column is null, meaning unclassified,
rather than false, which would mean classified and not management. It is the last step of R-C-003: a device that
appeared on a port and then reached for the network's own control plane.
"""

import ipaddress
import logging
import math
import typing

from morpheus.cli.register_stage import register_stage
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.parsers import ip
from morpheus.pipeline.checkpoint_mixin import CheckpointMixin
from morpheus.stages.telemetry.telemetry_base import TelemetryStage
from morpheus.utils.column_assign import assign_nullable_bool_column
from morpheus.utils.column_assign import assign_nullable_float_column
from morpheus.utils.column_assign import assign_nullable_int_column
from morpheus.utils.column_assign import to_host_list
from morpheus.utils.entity_key import compose_key
from morpheus.utils.entity_key import normalize_text
from morpheus.utils.event_clock import DEFAULT_MAX_SKEW_SECONDS
from morpheus.utils.flow_stitch import RESPONDER
from morpheus.utils.ratio_window import DEFAULT_MIN_DENOMINATOR
from morpheus.utils.ratio_window import NS_PER_SECOND
from morpheus.utils.ratio_window import RatioWindowTracker
from morpheus.utils.value_novelty import ValueNoveltyTracker

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SECONDS = 3600
"""Trailing window the internal-destination proportion is taken over."""

INTERNAL_RATIO = "internal_dst_ratio"
INTERNAL_COUNT = "internal_dsts_in_window"
RATIO_SATURATED = "internal_dst_ratio_saturated"
DST_PRIVATE = "dst_is_private"
DST_RESERVED = "dst_is_reserved"
DST_MULTICAST = "dst_is_multicast"
BYTE_ASYMMETRY = "byte_asymmetry"
ASN_FIRST_SEEN = "dst_asn_first_seen"
DST_MANAGEMENT = "dst_is_management"
SERVICE_FIRST_SEEN = "dst_service_first_seen"

DEFAULT_ASN_COLUMN = "bgp_as_dst"
"""Where the destination's autonomous system number is expected, as the TC-3 required field list names it."""

_NOWHERE = ""
"""What a flow that names no network, or no service, leaves in a source's history. No real value is empty."""


@register_stage("tc3-reach", ignore_args=["management_prefixes", "service_columns"])
class TC3ReachStage(CheckpointMixin, TelemetryStage):
    """
    Classify each flow's destination and describe the mix of destinations a source has been reaching.

    Parameters
    ----------
    c : `morpheus.config.Config`
        Pipeline configuration instance.
    src_column : str, default = "src_ip"
        Column holding the source address.
    dst_column : str, default = "dst_ip"
        Column holding the destination address.
    asn_column : str, default = "bgp_as_dst"
        Column holding the destination's autonomous system number. Absent, the novelty flag is left null rather
        than reported as novel, because a missing network is not a new one. It is also null on a source's first
        flow, where the question has no answer yet.
    bytes_out_column : str, default = "bytes_out"
        Column holding bytes sent by the source.
    bytes_in_column : str, default = "bytes_in"
        Column holding bytes returned to it.
    time_column : str, default = "event_time"
        Column holding the flow's event time. Event time, never ingest time.
    time_unit : str, default = "ns"
        Unit for numeric timestamps in `time_column`. Ignored for datetime columns.
    window_seconds : int, default = 3600
        Trailing window the internal-destination proportion covers.
    min_denominator : int, default = 10
        Flows required in the window before a proportion is published. Below it a ratio is one flow's opinion:
        a source's first destination makes it either wholly internal or wholly external, and a rule reading that
        fires on every host's first minute.
    max_samples : int, default = 4096
        Flows retained per source for the proportion.
    management_prefixes : list of str, optional
        The estate's management networks, in CIDR notation: where its network devices' own interfaces live. Given,
        `dst_is_management` says whether each flow's destination is inside one; absent, the column is null.
    internal_column : str, optional
        Boolean column saying whether each destination is the estate's, `dst_is_estate` as `TC3DirectionStage` writes
        it. Given, the internal proportion is taken over it; omitted, over `dst_is_private`, which reads an estate's
        public ranges and its IPv6 addresses as outside it.
    service_columns : list of str, optional
        Columns that together name the service a flow used and where, such as `dst_zone`, `protocol` and `dst_port`.
        Given, `dst_service_first_seen` says whether the source has never used that service there before.
    counted_column : str, optional
        Column saying whether each record is to be counted, `flow_counted` as `TC3StitchStage` writes it. A record it
        marks false, which repeats another exporter's or is the other end's reply, carries no proportion or novelty,
        and its destination is still classified. Omitted, every record is counted.
    role_column : str, optional
        Column saying which end of its connection each record's source is, `flow_role` as `TC3StitchStage` writes it.
        Given, a repeat of a flow the source opened still answers whether the network is new to it, and a reply
        carries no asymmetry. Omitted, `counted_column` alone decides.
    max_clock_skew_seconds : int, default = 604800
        How far ahead of the stream's own progress a row's event time may be before it is refused. The proportion's
        window expires flows on event time, so one flow from an exporter whose clock is wrong by years would empty
        every source's window at once and make its next destination the whole of its mix. A refused row carries no
        proportion or novelty from this stage, sets `clock_refused`, and moves no horizon; its destination is still
        classified, since that reads the address alone. See `morpheus.utils.event_clock`.
    """

    _checkpoint_attributes = ("_ratios", "_novelty", "_services", "_clock")

    def __init__(self,
                 c: Config,
                 src_column: str = "src_ip",
                 dst_column: str = "dst_ip",
                 asn_column: str = DEFAULT_ASN_COLUMN,
                 bytes_out_column: str = "bytes_out",
                 bytes_in_column: str = "bytes_in",
                 time_column: str = "event_time",
                 time_unit: str = "ns",
                 window_seconds: int = DEFAULT_WINDOW_SECONDS,
                 min_denominator: int = DEFAULT_MIN_DENOMINATOR,
                 max_samples: int = 4096,
                 management_prefixes: list[str] = None,
                 internal_column: str = None,
                 service_columns: list[str] = None,
                 counted_column: str = None,
                 role_column: str = None,
                 max_clock_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS):
        super().__init__(c, max_clock_skew_seconds=max_clock_skew_seconds)

        if (window_seconds <= 0):
            raise ValueError(f"window_seconds must be positive, received {window_seconds}")

        # Parsed once, strictly: a prefix with host bits set is a typing error in the estate's list, and accepting it
        # would quietly classify a different network than the one the operator meant.
        try:
            self._management = (None if management_prefixes is None else
                                [ipaddress.ip_network(str(prefix).strip()) for prefix in management_prefixes])
        except ValueError as error:
            raise ValueError(f"management_prefixes must be CIDR networks: {error}") from error

        self._src_column = src_column
        self._dst_column = dst_column
        self._asn_column = asn_column
        self._bytes_out_column = bytes_out_column
        self._bytes_in_column = bytes_in_column
        self._time_column = time_column
        self._time_unit = time_unit
        self._internal_column = internal_column
        self._service_columns = list(service_columns or [])
        self._counted_column = counted_column
        self._role_column = role_column

        self._ratios = RatioWindowTracker(window_ns=window_seconds * NS_PER_SECOND,
                                          min_denominator=min_denominator,
                                          max_samples=max_samples)
        self._novelty = ValueNoveltyTracker(field_names=[asn_column], simultaneous=True)
        self._services = ValueNoveltyTracker(field_names=[SERVICE_FIRST_SEEN], simultaneous=True, max_values=256)

        self._needed_columns[INTERNAL_RATIO] = TypeId.FLOAT64
        self._needed_columns[INTERNAL_COUNT] = TypeId.INT64
        self._needed_columns[RATIO_SATURATED] = TypeId.BOOL8
        self._needed_columns[DST_PRIVATE] = TypeId.BOOL8
        self._needed_columns[DST_RESERVED] = TypeId.BOOL8
        self._needed_columns[DST_MULTICAST] = TypeId.BOOL8
        self._needed_columns[BYTE_ASYMMETRY] = TypeId.FLOAT64
        self._needed_columns[ASN_FIRST_SEEN] = TypeId.BOOL8
        self._needed_columns[DST_MANAGEMENT] = TypeId.BOOL8
        self._needed_columns[SERVICE_FIRST_SEEN] = TypeId.BOOL8

    @property
    def name(self) -> str:
        """Stage name."""
        return "tc3-reach"

    @staticmethod
    def _classify(df, column: str) -> dict[str, list]:
        """Run the shared IP classifiers over the destination column, as series rather than row by row."""
        series = df[column]

        def host(values) -> list:
            # On a GPU the classifiers return a cuDF series, which refuses to be iterated; read it on the host.
            return values.to_pandas().tolist() if hasattr(values, "to_pandas") else list(values)

        return {
            DST_PRIVATE: host(ip.is_private(series)),
            DST_RESERVED: host(ip.is_reserved(series)),
            DST_MULTICAST: host(ip.is_multicast(series)),
        }

    def _required_columns(self, df) -> list:
        """The columns this stage reads and cannot run without."""
        del df

        required = [self._src_column, self._dst_column, self._time_column, *self._service_columns]

        if (self._internal_column is not None):
            required.append(self._internal_column)

        if (self._role_column is not None):
            required.append(self._role_column)

        return required

    def _process(self, df):
        """
        Classify destinations, track the internal proportion, and write the asymmetry and novelty columns.

        Parameters
        ----------
        df : `pandas.DataFrame` or `cudf.DataFrame`
            The incoming frame, written in place.
        """
        classified = self._classify(df, self._dst_column)
        sources = to_host_list(df, self._src_column)

        rows = len(sources)
        asns = to_host_list(df, self._asn_column) if self._asn_column in df.columns else [None] * rows
        out_bytes = (to_host_list(df, self._bytes_out_column) if self._bytes_out_column in df.columns else [None] *
                     rows)
        in_bytes = (to_host_list(df, self._bytes_in_column) if self._bytes_in_column in df.columns else [None] * rows)
        # Guarded once, before either tracker is shown a time: a refused time becomes `None`, which the rows
        # below already treat as a flow with nothing to measure.
        (all_times, refused) = self._guarded_times(df, self._time_column, self._time_unit)
        skipped = self._not_counted(df, self._counted_column)
        times = [None if skip else time for (time, skip) in zip(all_times, skipped)]
        roles = [None] * rows if self._role_column is None else to_host_list(df, self._role_column)
        replies = [normalize_text(role) == RESPONDER for role in roles]

        # The estate's own answer where there is one, otherwise what looks private.
        internal = (classified[DST_PRIVATE] if self._internal_column is None else self._booleans(
            to_host_list(df, self._internal_column)))
        services = [to_host_list(df, name) for name in self._service_columns]

        ratios: list = []
        internal_counts: list = []
        ratio_saturated: list = []
        asymmetry: list = []
        asn_novel: list = []
        service_novel: list = []

        for position in range(rows):
            source = normalize_text(sources[position])
            event_time_ns = times[position]
            inside = internal[position]

            if (source is None or event_time_ns is None or inside is None):
                ratios.append(None)
                internal_counts.append(None)
                ratio_saturated.append(False)
            else:
                result = self._ratios.observe(source, event_time_ns, bool(inside))
                ratios.append(result.ratio)
                internal_counts.append(result.numerator)
                ratio_saturated.append(result.saturated)

            asn = normalize_text(asns[position])
            # A repeat of a flow the source opened may be the one that names the network.
            contact_ns = (all_times[position]
                          if self._role_column is not None and not replies[position] else event_time_ns)

            if (asn is None and inside and source is not None and event_time_ns is not None):
                # It reached no outside network this time, which is what makes the first one it reaches a new one.
                self._novelty.observe(source, event_time_ns, {self._asn_column: _NOWHERE})

            if (source is None or contact_ns is None or asn is None):
                # A flow with no ASN is not a flow to a new network. Reporting novelty here would make a
                # collector that stopped populating the field look like a host that started roaming.
                asn_novel.append(None)
            else:
                seen = self._novelty.observe(source, contact_ns, {self._asn_column: asn})
                # Left as the tracker reports it, nulls and all. A source's very first flow has no answer to
                # "has it reached this network before", and coercing that to False would say it had.
                asn_novel.append(seen.first_seen.get(self._asn_column))

            service = compose_key([values[position] for values in services]) if len(services) > 0 else None

            if (source is None or event_time_ns is None or service is None):
                service_novel.append(None)

                if (len(services) > 0 and source is not None and event_time_ns is not None):
                    # It used no service that can be named, which is what makes the first one it does use a new one.
                    self._services.observe(source, event_time_ns, {SERVICE_FIRST_SEEN: _NOWHERE})
            else:
                seen = self._services.observe(source, event_time_ns, {SERVICE_FIRST_SEEN: service})
                service_novel.append(seen.first_seen.get(SERVICE_FIRST_SEEN))

            asymmetry.append(None if replies[position] else self._asymmetry(out_bytes[position], in_bytes[position]))

        assign_nullable_float_column(df, INTERNAL_RATIO, ratios)
        assign_nullable_int_column(df, INTERNAL_COUNT, internal_counts)
        df[RATIO_SATURATED] = ratio_saturated
        assign_nullable_float_column(df, BYTE_ASYMMETRY, asymmetry)
        assign_nullable_bool_column(df, ASN_FIRST_SEEN, asn_novel)
        assign_nullable_bool_column(df, SERVICE_FIRST_SEEN, service_novel)

        for (column, values) in classified.items():
            assign_nullable_bool_column(df, column, values)

        assign_nullable_bool_column(df,
                                    DST_MANAGEMENT,
                                    [self._is_management(value) for value in to_host_list(df, self._dst_column)])

        self._refuse(df,
                     refused,
                     logger=logger,
                     what="flows",
                     outcome="they entered no window, set clock_refused and expired nothing.")

    def _is_management(self, value: typing.Any) -> typing.Optional[bool]:
        """Whether a destination is inside one of the estate's management networks, or `None` where unanswerable:
        no list was given, or the destination is not an address."""
        if (self._management is None):
            return None

        text = normalize_text(value)

        try:
            address = ipaddress.ip_address(text) if text is not None else None
        except ValueError:
            return None

        if (address is None):
            return None

        return any(address in network for network in self._management)

    @staticmethod
    def _booleans(values: list) -> list:
        """A nullable boolean column's values as `True`, `False` or `None`, whatever type holds them."""
        answers = {"true": True, "1": True, "false": False, "0": False}

        return [answers.get((normalize_text(value) or "").lower()) for value in values]

    @staticmethod
    def _asymmetry(out_value: typing.Any, in_value: typing.Any) -> typing.Optional[float]:
        """`bytes_out / (bytes_in + 1)`, or `None` where either side is missing.

        Null rather than zero for a missing byte count, because zero is the value for a flow that sent nothing,
        and a feature that reported the same figure for "sent nothing" and "the collector omitted the field"
        would make an incomplete record look like a quiet one.
        """
        if (out_value is None or in_value is None):
            return None

        try:
            (sent, received) = (float(out_value), float(in_value))
        except (TypeError, ValueError):
            return None

        # `math.isnan` rather than a self-comparison: a widened column's missing value arrives as a float NaN,
        # which `is None` does not catch and which would otherwise propagate into the ratio.
        if (math.isnan(sent) or math.isnan(received)):
            return None

        return sent / (received + 1.0)
