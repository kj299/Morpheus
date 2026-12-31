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
What every composition does to a flow record before it counts one.

Three compositions read TC-3 flow records -- the network segment, the host score and the campaign -- and each counted
them as they came. A flow several routers reported was several flows, a reply was something the server did, and which
destinations were inside the estate was a guess from the private ranges. The three stages that settle those questions go
in one order and are given one scope and one list of networks, so they are composed here, once:

1. `CommunityIdStage` names the connection, and names it a second time as it left a translating device.
2. `TC3StitchStage` finds the records that repeat another exporter's and the end that opened each connection.
3. `TC3DirectionStage` reads the estate's networks and says which way the connection ran and between which zones.

The estate's networks come from the context's `estate_networks` extra: a list of networks and the zone each is, or null
for an estate that has none to give and accepts the private ranges in their place.
"""

import typing

from morpheus.compositions.estate_context import EstateContext
from morpheus.config import Config
from morpheus.stages.lineage.community_id_stage import CommunityIdStage
from morpheus.stages.telemetry.tc3_direction_stage import DST_IS_ESTATE
from morpheus.stages.telemetry.tc3_direction_stage import DST_REACHED
from morpheus.stages.telemetry.tc3_direction_stage import DST_ZONE
from morpheus.stages.telemetry.tc3_direction_stage import TC3DirectionStage
from morpheus.stages.telemetry.tc3_stitch_stage import FLOW_COUNTED
from morpheus.stages.telemetry.tc3_stitch_stage import FLOW_ROLE
from morpheus.stages.telemetry.tc3_stitch_stage import TC3StitchStage

ESTATE_NETWORKS = "estate_networks"
"""The context extra holding the estate's networks."""

TRANSLATED_PREFIX = "nat_"
"""Prefix of the columns holding each end of a flow as it left the device that translated it."""

SCOPE_COLUMNS = ["tenant_id"]
"""What two records must share before they can be one connection. The envelope requires it of every record."""

COUNTED = {"counted_column": FLOW_COUNTED}
"""Given to every stage that counts flow records, so that each connection is counted once."""

REACH = {
    **COUNTED,
    "role_column": FLOW_ROLE,
    "internal_column": DST_IS_ESTATE,
    "service_columns": [DST_ZONE, "protocol", "dst_port"],
}
"""Given to `TC3ReachStage`: the estate's own word on what is inside it, what a service is, and which end opened the
connection."""

DESTINATION = DST_REACHED
"""The column a destination's context is looked up on: the machine a flow reached, and not the address published for
it."""

TTL_KEY = ["src_ip", "exporter_id"]
"""A time-to-live is counted down at every router, so a source has one reference per exporter that sees it."""


def stages(config: Config, composition: str, *, context: typing.Optional[EstateContext] = None) -> list:
    """
    The stages a flow record goes through before any stage counts it.

    Parameters
    ----------
    config : `morpheus.config.Config`
        Pipeline configuration.
    composition : str
        The composition's name, for the error a missing context raises.
    context : `morpheus.compositions.estate_context.EstateContext`
        The estate's context; the `estate_networks` extra is required, and may be null.

    Raises
    ------
    MissingContext
        If the context says nothing about the estate's networks.
    """
    (networks, ) = (context or EstateContext()).require_extra(composition, ESTATE_NETWORKS)

    return [
        CommunityIdStage(config,
                         dst_ip_column="dst_ip",
                         dst_port_column="dst_port",
                         translated_prefix=TRANSLATED_PREFIX),
        TC3StitchStage(config, scope_columns=SCOPE_COLUMNS),
        TC3DirectionStage(config, estate_networks=networks),
    ]
