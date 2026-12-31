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
How many distinct places a layer 3 source reached, how many reached it, and across how many ports.

Three counts, the same question with the entity and the value swapped, exactly as the TC-2 cardinality features
are. Each is diagnostic in a different direction:

- **`dsts_per_src`** is fan-out, and it is the scan signal R-B-L3-001 and R-P-L3-005 both read. A workstation
  talks to a handful of servers; one talking to four hundred addresses in an hour is enumerating them.
- **`srcs_per_dst`** is fan-in, and it is the same arithmetic pointed the other way. A rise on a server is
  ordinary and a rise on a workstation is not, which is why the count is published rather than thresholded here.
- **`dst_ports_per_src`** separates the two shapes a scan comes in. Many addresses on one port is a hunt for a
  service; many ports on one address is a hunt for a way in, and an operator answers them differently.

**Sampling is the trap, and this stage cannot detect it.** A 1:1000 sampled flow feed turns every count here into
a sample statistic with enormous variance at exactly the low true counts that matter, and nothing in the record
says whether sampling happened. The guide is explicit that fan-out counting needs an unsampled feed at the
aggregation layer; a deployment that cannot supply one should read the ratios from
{py:class}`~morpheus.stages.telemetry.tc3_reach_stage.TC3ReachStage` instead, which survive sampling, and should
not run R-B-L3-001 at all.

**One connection is one observation.** A flow that several exporters report, or whose reply arrives as a flow of its
own, would be counted more than once, and the reply as something the server did. `counted_column` names the column in
which {py:class}`~morpheus.stages.telemetry.tc3_stitch_stage.TC3StitchStage` says which records to count.

Each count carries `<name>_first_in_window`, saying this value was absent from the window before this flow, and
`<name>_saturated`, saying the per-entity sample cap is binding so the count is a floor. Saturation is not a
footnote at this layer: a scan is both the thing the feature exists to see and the thing that would exhaust the
window, so a count that stopped rising has to say whether the source stopped or the tracker did.
"""

import logging

from morpheus.cli.register_stage import register_stage
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.pipeline.checkpoint_mixin import CheckpointMixin
from morpheus.stages.telemetry.telemetry_base import TelemetryStage
from morpheus.utils.column_assign import assign_nullable_bool_column
from morpheus.utils.column_assign import assign_nullable_int_column
from morpheus.utils.column_assign import to_host_list
from morpheus.utils.distinct_window import NS_PER_SECOND
from morpheus.utils.distinct_window import DistinctWindowTracker
from morpheus.utils.entity_key import normalize_text
from morpheus.utils.event_clock import DEFAULT_MAX_SKEW_SECONDS

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SECONDS = 3600
"""Trailing window the counts cover. An hour, which is the unit R-B-L3-001 compares against its own history."""

DSTS_PER_SRC = "dsts_per_src"
SRCS_PER_DST = "srcs_per_dst"
DST_PORTS_PER_SRC = "dst_ports_per_src"

COUNTS = (DSTS_PER_SRC, SRCS_PER_DST, DST_PORTS_PER_SRC)
"""The three cardinality questions the TC-3 telemetry class asks."""


@register_stage("tc3-cardinality")
class TC3CardinalityStage(CheckpointMixin, TelemetryStage):
    """
    Count distinct layer 3 counterparties and ports per entity over a trailing window.

    The current flow is counted inside its own window, so a threshold trips on the flow that crosses it rather
    than on the one after.

    The stage is stateful across messages and must run single-engine. Sharding splits cleanly for the two counts
    keyed on the source and breaks for the one keyed on the destination: every flow reaching an address has to
    arrive at one instance for `srcs_per_dst` to mean anything, and sharding by source scatters exactly those.
    Run fan-in unsharded, or shard it by destination, which is determinism control 4 applied to the other key.

    Parameters
    ----------
    c : `morpheus.config.Config`
        Pipeline configuration instance.
    src_column : str, default = "src_ip"
        Column holding the source address.
    dst_column : str, default = "dst_ip"
        Column holding the destination address.
    dst_port_column : str, default = "dst_port"
        Column holding the destination port.
    time_column : str, default = "event_time"
        Column holding the flow's event time. Event time, never ingest time.
    time_unit : str, default = "ns"
        Unit for numeric timestamps in `time_column`. Ignored for datetime columns.
    window_seconds : int, default = 3600
        Trailing window the counts cover.
    max_samples : int, default = 4096
        Observations retained per entity regardless of the window. When this binds the count is a lower bound and
        the row is marked saturated.
    counted_column : str, optional
        Column saying whether each record is to be counted, `flow_counted` as `TC3StitchStage` writes it. A record it
        marks false, which repeats another exporter's or is the other end's reply, carries no count and enters no
        window. Omitted, every record is counted.
    max_clock_skew_seconds : int, default = 604800
        How far ahead of the stream's own progress a row's event time may be before it is refused. The windows expire
        sightings on event time, so one flow from an exporter whose clock is wrong by years would empty every
        source's window at once and let a scan begin from zero. A refused row carries no count from this stage, sets
        `clock_refused`, and moves no horizon. See `morpheus.utils.event_clock`.
    """

    _checkpoint_attributes = ("_trackers", "_clock")

    def __init__(self,
                 c: Config,
                 src_column: str = "src_ip",
                 dst_column: str = "dst_ip",
                 dst_port_column: str = "dst_port",
                 time_column: str = "event_time",
                 time_unit: str = "ns",
                 window_seconds: int = DEFAULT_WINDOW_SECONDS,
                 max_samples: int = 4096,
                 counted_column: str = None,
                 max_clock_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS):
        super().__init__(c, max_clock_skew_seconds=max_clock_skew_seconds)

        if (window_seconds <= 0):
            raise ValueError(f"window_seconds must be positive, received {window_seconds}")

        self._src_column = src_column
        self._dst_column = dst_column
        self._dst_port_column = dst_port_column
        self._time_column = time_column
        self._time_unit = time_unit
        self._counted_column = counted_column

        self._trackers = {
            name: DistinctWindowTracker(window_ns=window_seconds * NS_PER_SECOND, max_samples=max_samples)
            for name in COUNTS
        }

        for name in COUNTS:
            self._needed_columns[name] = TypeId.INT64
            self._needed_columns[f"{name}_first_in_window"] = TypeId.BOOL8
            self._needed_columns[f"{name}_saturated"] = TypeId.BOOL8

    @property
    def name(self) -> str:
        """Stage name."""
        return "tc3-cardinality"

    def _required_columns(self, df) -> list:
        """The columns this stage reads and cannot run without."""
        del df

        required = [self._src_column, self._dst_column, self._dst_port_column, self._time_column]

        return required

    def _process(self, df):
        """
        Write the three distinct counts and their flags.

        Parameters
        ----------
        df : `pandas.DataFrame` or `cudf.DataFrame`
            The incoming frame, written in place.
        """
        sources = to_host_list(df, self._src_column)
        destinations = to_host_list(df, self._dst_column)
        dst_ports = to_host_list(df, self._dst_port_column)
        # Guarded once, before any window is shown a time: a refused time becomes `None`, which the rows below
        # already treat as a flow with nothing to count.
        (times, refused, skipped) = self._counted_times(df, self._time_column, self._time_unit, self._counted_column)

        counts: dict[str, list] = {name: [] for name in COUNTS}
        first: dict[str, list] = {name: [] for name in COUNTS}
        saturated: dict[str, list] = {name: [] for name in COUNTS}
        unordered = 0
        keyless = 0

        for (position, raw_source) in enumerate(sources):
            source = normalize_text(raw_source)
            destination = normalize_text(destinations[position])
            # The port is normalized through the shared rule rather than through `str`, so a column widened to
            # float by one null row does not fork port 443 into `443` and `443.0` and restart its count.
            dst_port = normalize_text(dst_ports[position])
            event_time_ns = times[position]

            # Each count needs its own entity and its own value, and a flow missing either contributes to
            # neither rather than to a fabricated key.
            pairs = {
                DSTS_PER_SRC: (source, destination),
                SRCS_PER_DST: (destination, source),
                DST_PORTS_PER_SRC: (source, dst_port),
            }

            missing_here = event_time_ns is None or any(part is None for pair in pairs.values() for part in pair)

            if (missing_here):
                keyless += int(not refused[position] and not skipped[position])

            out_of_order = False

            for (name, (entity, value)) in pairs.items():
                if (event_time_ns is None or entity is None or value is None):
                    counts[name].append(None)
                    first[name].append(False)
                    saturated[name].append(False)
                    continue

                result = self._trackers[name].observe(entity, event_time_ns, value)
                counts[name].append(result.distinct)
                first[name].append(result.first_in_window)
                saturated[name].append(result.saturated)
                out_of_order = out_of_order or result.out_of_order

            unordered += int(out_of_order)

        for name in COUNTS:
            assign_nullable_int_column(df, name, counts[name])
            assign_nullable_bool_column(df, f"{name}_first_in_window", first[name])
            df[f"{name}_saturated"] = saturated[name]

        self._refuse(df,
                     refused,
                     logger=logger,
                     what="flows",
                     outcome="they entered no window, set clock_refused and expired nothing.")

        if (keyless > 0):
            logger.warning(
                "TC3CardinalityStage left %d of %d flows uncounted for want of an address, a port or a "
                "usable event time. A flow with no destination is not a flow to nowhere; it is a record the "
                "collector did not finish.",
                keyless,
                len(sources))

        if (unordered > 0):
            logger.warning(
                "TC3CardinalityStage saw %d of %d flows out of order; they did not advance any window. "
                "Shard by the counted entity and preserve per-entity ordering upstream.",
                unordered,
                len(sources))
