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
Which way each flow runs -- inside the estate, out of it or into it -- and which parts of the estate it runs between.

{py:mod}`~morpheus.utils.estate_networks` holds the classification and why the private ranges cannot stand in for the
estate's own list of its networks. This stage puts the answer on the record:

- **`traffic_direction`** is `east_west`, `north_south_out`, `north_south_in`, `external` or `local`, and null where an
  end is not an address.
- **`src_zone`** and **`dst_zone`** name the part of the estate each end is in, and **`crosses_zones`** says whether an
  east/west flow leaves its zone, which is the traffic a segmentation policy is about.
- **`src_is_estate`** and **`dst_is_estate`** say whether each end is the estate's. `TC3ReachStage` takes the second as
  its `internal_column`, so that the proportion of internal destinations is measured against the estate and not against
  what looks private.
- **`dst_reached_ip`** and **`dst_reached_port`** are the address and port the flow reached: those behind the
  translation where the device that translated it says so, and `dst_ip` and `dst_port` everywhere else.
- **`direction_basis`** is `estate_networks` or `private_ranges`: whether the answer rests on the estate's list or on
  the guess made without one. A rule that reads the direction can refuse the guess.

**The direction is the connection's, not the record's.** A reply from a web server runs out of the estate, and the
connection it belongs to ran in. With `role_column`, a record whose source answered the connection is read from the
other end, so a request and its reply have one direction. Zones stay on the ends they belong to.

**The destination is the one the flow reached.** A connection to a published address that a firewall forwards to a
workstation ends at the workstation, and the firewall's record is often the only one that knows. Everything here about
the destination is about that address, `dst_reached_ip`, so a port forward reads as inbound whether or not the public
address is on the estate's list. `TC0EnrichStage` is given the same column, so the role is the workstation's too.
"""

import logging

from morpheus.cli.register_stage import register_stage
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.stages.telemetry.telemetry_base import TelemetryStage
from morpheus.utils.column_assign import assign_nullable_bool_column
from morpheus.utils.column_assign import assign_nullable_int_column
from morpheus.utils.column_assign import assign_str_column
from morpheus.utils.column_assign import to_host_list
from morpheus.utils.entity_key import normalize_text
from morpheus.utils.estate_networks import EstateNetworks
from morpheus.utils.flow_stitch import RESPONDER

logger = logging.getLogger(__name__)

TRAFFIC_DIRECTION = "traffic_direction"
SRC_ZONE = "src_zone"
DST_ZONE = "dst_zone"
CROSSES_ZONES = "crosses_zones"
SRC_IS_ESTATE = "src_is_estate"
DST_IS_ESTATE = "dst_is_estate"
DST_REACHED = "dst_reached_ip"
DST_REACHED_PORT = "dst_reached_port"
DIRECTION_BASIS = "direction_basis"


@register_stage("tc3-direction", ignore_args=["estate_networks"])
class TC3DirectionStage(TelemetryStage):
    """
    Say which way each flow runs and which parts of the estate it runs between.

    The stage keeps no state, so it can be replicated.

    Parameters
    ----------
    c : `morpheus.config.Config`
        Pipeline configuration instance.
    estate_networks : list of dict, optional
        The estate's networks, each a `cidr` and the `zone` it is, as `morpheus.utils.estate_networks.EstateNetworks`
        takes them. Omitted, the private ranges are used and `direction_basis` says so.
    src_column : str, default = "src_ip"
        Column holding the source address.
    dst_column : str, default = "dst_ip"
        Column holding the destination address.
    role_column : str, default = "flow_role"
        Column saying which end of the connection the source is, as `TC3StitchStage` writes it. Read if present; a
        record without a role is read as opened by its source.
    dst_port_column : str, default = "dst_port"
        Column holding the destination port. Read if present.
    translated_dst_column : str, default = "nat_dst_ip"
        Column holding the destination as it left the device that translated the flow. Read if present; where it is
        null the destination is `dst_column`'s.
    translated_dst_port_column : str, default = "nat_dst_port"
        Column holding the destination port as it left that device. Read as `translated_dst_column` is.
    """

    def __init__(self,
                 c: Config,
                 estate_networks: list[dict] = None,
                 src_column: str = "src_ip",
                 dst_column: str = "dst_ip",
                 role_column: str = "flow_role",
                 dst_port_column: str = "dst_port",
                 translated_dst_column: str = "nat_dst_ip",
                 translated_dst_port_column: str = "nat_dst_port"):
        super().__init__(c)

        self._networks = EstateNetworks(estate_networks)
        self._src_column = src_column
        self._dst_column = dst_column
        self._role_column = role_column
        self._dst_port_column = dst_port_column
        self._translated_dst_column = translated_dst_column
        self._translated_dst_port_column = translated_dst_port_column

        self._needed_columns[TRAFFIC_DIRECTION] = TypeId.STRING
        self._needed_columns[SRC_ZONE] = TypeId.STRING
        self._needed_columns[DST_ZONE] = TypeId.STRING
        self._needed_columns[CROSSES_ZONES] = TypeId.BOOL8
        self._needed_columns[SRC_IS_ESTATE] = TypeId.BOOL8
        self._needed_columns[DST_IS_ESTATE] = TypeId.BOOL8
        self._needed_columns[DST_REACHED] = TypeId.STRING
        self._needed_columns[DST_REACHED_PORT] = TypeId.INT64
        self._needed_columns[DIRECTION_BASIS] = TypeId.STRING

    @property
    def name(self) -> str:
        """Stage name."""
        return "tc3-direction"

    def _required_columns(self, df) -> list:
        """The columns this stage reads and cannot run without."""
        del df

        return [self._src_column, self._dst_column]

    @staticmethod
    def _values(df, column: str) -> list:
        """The column's values as text, or a null for every row if the frame does not carry it."""
        if (column not in df.columns):
            return [None] * len(df)

        return [normalize_text(value) for value in to_host_list(df, column)]

    def _reached(self, df, given: str, translated: str) -> list:
        """Each row's destination, or its port, as it was after any translation."""
        return [
            before if beyond is None else beyond
            for (before, beyond) in zip(self._values(df, given), self._values(df, translated))
        ]

    def _process(self, df):
        """
        Write the direction, the zones and what they rest on.

        Parameters
        ----------
        df : `pandas.DataFrame` or `cudf.DataFrame`
            The incoming frame, written in place.
        """
        sources = [normalize_text(value) for value in to_host_list(df, self._src_column)]
        destinations = self._reached(df, self._dst_column, self._translated_dst_column)
        ports = self._reached(df, self._dst_port_column, self._translated_dst_port_column)
        roles = self._values(df, self._role_column)

        directions = []
        crosses = []

        for (source, destination, role) in zip(sources, destinations, roles):
            (opener, other) = (destination, source) if normalize_text(role) == RESPONDER else (source, destination)
            directions.append(self._networks.direction(opener, other))
            crosses.append(self._networks.crosses_zones(opener, other))

        src_places = [self._networks.locate(value) for value in sources]
        dst_places = [self._networks.locate(value) for value in destinations]

        assign_str_column(df, TRAFFIC_DIRECTION, directions)
        assign_str_column(df, SRC_ZONE, [zone for (_, _, zone) in src_places])
        assign_str_column(df, DST_ZONE, [zone for (_, _, zone) in dst_places])
        assign_nullable_bool_column(df, CROSSES_ZONES, crosses)
        assign_nullable_bool_column(df, SRC_IS_ESTATE, [inside for (inside, _, _) in src_places])
        assign_nullable_bool_column(df, DST_IS_ESTATE, [inside for (inside, _, _) in dst_places])
        assign_str_column(df, DST_REACHED, destinations)
        assign_nullable_int_column(df,
                                   DST_REACHED_PORT, [int(port) if port and port.isdigit() else None for port in ports])
        assign_str_column(df, DIRECTION_BASIS, [self._networks.basis] * len(sources))
