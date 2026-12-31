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
Which flow records are the same flow told twice, and which end of each connection opened it.

{py:mod}`~morpheus.utils.flow_stitch` holds the reasoning and the cases it exists for: a flow several exporters on its
path each report, inside an address translation and beyond it, and an exporter that writes the reply as a flow of its
own. This stage puts the answer on the
record, and three things belong at the pipeline level.

**No record is dropped.** A repeat is evidence -- it says which routers the flow crossed -- and every record keeps its
place in the chain and its Community ID. `flow_counted` says whether a count of what a source did should include it, and
the stages that count take the name of that column.

**It reads the Community ID, so it follows `CommunityIdStage`.** Both directions of a connection share it, and for ICMP
a request and its reply do too, which the addresses and ports alone would not give. A record without one is counted
and has no role, because nothing can be matched to it.

**The scope is the caller's.** `scope_columns` keep two tenants' identical private addresses from being taken for one
connection. A row with a null in one is treated as one without a Community ID.

The stage is stateful and must run single-engine, or sharded by the Community ID, which keeps a connection whole.
Sharded that way a source's presumed replies are counted per shard, so a source scanning from a service port keeps the
presumption longer.
"""

import logging
import typing

from morpheus.cli.register_stage import register_stage
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.pipeline.checkpoint_mixin import CheckpointMixin
from morpheus.stages.telemetry.telemetry_base import TelemetryStage
from morpheus.utils.column_assign import assign_str_column
from morpheus.utils.column_assign import to_host_list
from morpheus.utils.entity_key import compose_key
from morpheus.utils.entity_key import normalize_text
from morpheus.utils.entity_key import render_integral
from morpheus.utils.estate_networks import parse_address
from morpheus.utils.event_clock import DEFAULT_MAX_SKEW_SECONDS
from morpheus.utils.flow_stitch import DEFAULT_MAX_CONNECTIONS
from morpheus.utils.flow_stitch import DEFAULT_MAX_UNANSWERED
from morpheus.utils.flow_stitch import DEFAULT_SERVICE_PORTS
from morpheus.utils.flow_stitch import NS_PER_SECOND
from morpheus.utils.flow_stitch import FlowStitchTracker

logger = logging.getLogger(__name__)

FLOW_ROLE = "flow_role"
FLOW_DUPLICATE = "flow_duplicate"
FLOW_COUNTED = "flow_counted"


def _port(value: typing.Any) -> typing.Optional[int]:
    """A transport port as a number, however the column carries it, or `None`."""
    text = render_integral(value) or normalize_text(value)

    return int(text) if text is not None and text.isdigit() else None


def _address(value: typing.Any) -> typing.Optional[str]:
    """An address in one spelling, since two exporters may write one IPv6 address two ways."""
    address = parse_address(value)

    return normalize_text(value) if address is None else str(address)


@register_stage("tc3-stitch", ignore_args=["service_ports", "scope_columns"])
class TC3StitchStage(CheckpointMixin, TelemetryStage):
    """
    Mark each flow record that repeats another exporter's, and say which end of its connection opened it.

    Parameters
    ----------
    c : `morpheus.config.Config`
        Pipeline configuration instance.
    connection_column : str, default = "community_id"
        Column holding the connection's Community ID.
    scope_columns : list of str, optional
        Columns that must agree before two records can be one connection, such as `tenant_id`.
    src_column : str, default = "src_ip"
        Column holding the source address.
    dst_column : str, default = "dst_ip"
        Column holding the destination address.
    src_port_column : str, default = "src_port"
        Column holding the source port.
    dst_port_column : str, default = "dst_port"
        Column holding the destination port.
    exporter_column : str, default = "exporter_id"
        Column naming who reported the flow. Absent, no record is a repeat.
    reply_column : str, default = "bytes_in"
        Column holding what came back. A record with a value in it describes both directions, so its reply is not a
        record of its own; one without describes one direction. Absent, every record is taken to describe one.
    time_column : str, default = "event_time"
        Column holding when the flow started. Event time, never ingest time.
    time_unit : str, default = "ns"
        Unit for numeric timestamps in `time_column`. Ignored for datetime columns.
    idle_seconds : int, default = 3600
        Silence after which a tuple names a new connection.
    tolerance_seconds : int, default = 2
        How far apart two exporters may put the start of one flow.
    grace_seconds : int, default = 60
        How long a presumed reply may go without its request before it counts as unanswered.
    max_unanswered : int, default = 5
        Unanswered presumed replies after which a source is no longer presumed to be a server.
    service_ports : list of int, optional
        The ports that servers listen on, in place of the list this one defaults to. Defaults to
        `morpheus.utils.flow_stitch.DEFAULT_SERVICE_PORTS`.
    translated_column : str, default = "community_id_translated"
        Column holding the connection's Community ID as it left the device that translated it. A record of that
        connection from beyond the device repeats the one from inside, or the other way round, whichever is read second.
        Absent, no record is one.
    max_connections : int, default = 1000000
        Connections remembered, least recently seen dropped first.
    max_clock_skew_seconds : int, default = 604800
        How far ahead of the stream's own progress a row's event time may be before it is refused. A refused row has
        no role, is counted by no stage that reads its time, sets `clock_refused`, and moves no horizon. See
        `morpheus.utils.event_clock`.
    """

    _checkpoint_attributes = ("_tracker", "_clock")

    def __init__(self,
                 c: Config,
                 connection_column: str = "community_id",
                 scope_columns: list[str] = None,
                 src_column: str = "src_ip",
                 dst_column: str = "dst_ip",
                 src_port_column: str = "src_port",
                 dst_port_column: str = "dst_port",
                 exporter_column: str = "exporter_id",
                 reply_column: str = "bytes_in",
                 time_column: str = "event_time",
                 time_unit: str = "ns",
                 idle_seconds: int = 3600,
                 tolerance_seconds: int = 2,
                 grace_seconds: int = 60,
                 max_unanswered: int = DEFAULT_MAX_UNANSWERED,
                 service_ports: list[int] = None,
                 translated_column: str = "community_id_translated",
                 max_connections: int = DEFAULT_MAX_CONNECTIONS,
                 max_clock_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS):
        super().__init__(c, max_clock_skew_seconds=max_clock_skew_seconds)

        self._connection_column = connection_column
        self._scope_columns = list(scope_columns or [])
        self._src_column = src_column
        self._dst_column = dst_column
        self._src_port_column = src_port_column
        self._dst_port_column = dst_port_column
        self._exporter_column = exporter_column
        self._reply_column = reply_column
        self._translated_column = translated_column
        self._time_column = time_column
        self._time_unit = time_unit

        self._tracker = FlowStitchTracker(
            idle_ns=idle_seconds * NS_PER_SECOND,
            tolerance_ns=tolerance_seconds * NS_PER_SECOND,
            grace_ns=grace_seconds * NS_PER_SECOND,
            max_unanswered=max_unanswered,
            service_ports=DEFAULT_SERVICE_PORTS if service_ports is None else service_ports,
            max_connections=max_connections)

        self._needed_columns[FLOW_ROLE] = TypeId.STRING
        self._needed_columns[FLOW_DUPLICATE] = TypeId.BOOL8
        self._needed_columns[FLOW_COUNTED] = TypeId.BOOL8

    @property
    def name(self) -> str:
        """Stage name."""
        return "tc3-stitch"

    def _required_columns(self, df) -> list:
        """The columns this stage reads and cannot run without."""
        del df

        return [
            self._connection_column,
            self._src_column,
            self._dst_column,
            self._src_port_column,
            self._dst_port_column,
            self._time_column,
            *self._scope_columns
        ]

    def _process(self, df):
        """
        Write each record's role, whether it is a repeat, and whether a count should include it.

        Parameters
        ----------
        df : `pandas.DataFrame` or `cudf.DataFrame`
            The incoming frame, written in place.
        """
        rows = len(df)

        def column(name: str) -> list:
            return to_host_list(df, name) if name in df.columns else [None] * rows

        connections = column(self._connection_column)
        scopes = [column(name) for name in self._scope_columns]
        translated = column(self._translated_column)
        sources = [_address(value) for value in column(self._src_column)]
        destinations = [_address(value) for value in column(self._dst_column)]
        (src_ports, dst_ports) = (column(self._src_port_column), column(self._dst_port_column))
        exporters = [normalize_text(value) for value in column(self._exporter_column)]
        replies = [normalize_text(value) for value in column(self._reply_column)]
        (times, refused) = self._guarded_times(df, self._time_column, self._time_unit)

        roles: list = []
        duplicates: list = []
        counted: list = []

        for position in range(rows):
            scope = [values[position] for values in scopes]
            key = compose_key([*scope, connections[position]])
            (source, destination) = (sources[position], destinations[position])

            if (key is None or source is None or destination is None or times[position] is None):
                # Nothing can be matched to it, which is no reason to leave it out of a count.
                roles.append(None)
                duplicates.append(False)
                counted.append(True)
                continue

            result = self._tracker.observe(key,
                                           source,
                                           destination,
                                           times[position],
                                           exporter=exporters[position],
                                           src_port=_port(src_ports[position]),
                                           dst_port=_port(dst_ports[position]),
                                           one_way=replies[position] is None,
                                           alias=compose_key([*scope, translated[position]]))

            roles.append(result.role)
            duplicates.append(result.duplicate)
            counted.append(result.counted)

        assign_str_column(df, FLOW_ROLE, roles)
        df[FLOW_DUPLICATE] = duplicates
        df[FLOW_COUNTED] = counted

        self._refuse(df,
                     refused,
                     logger=logger,
                     what="flows",
                     outcome="they were matched to no connection, set clock_refused and ended none.")
