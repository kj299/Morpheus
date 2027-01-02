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

from _utils.frames import column_values
from _utils.frames import drive_batches
from _utils.frames import every_cut
from morpheus.common import TypeId
from morpheus.config import Config
from morpheus.config import ExecutionMode
from morpheus.messages import ControlMessage
from morpheus.messages import MessageMeta
from morpheus.pipeline import LinearPipeline
from morpheus.pipeline.execution_mode_mixins import GpuAndCpuMixin
from morpheus.stages.input.in_memory_source_stage import InMemorySourceStage
from morpheus.stages.output.in_memory_sink_stage import InMemorySinkStage
from morpheus.stages.telemetry.tc1_change_stage import TC1ChangeStage
from morpheus.utils.link_flap import NS_PER_SECOND
from morpheus.utils.type_utils import get_df_class

DAY_NS = 24 * 3600 * 10**9

YEARS_AHEAD_NS = 10 * 365 * 86400 * 10**9
"""A device clock wrong by a decade: the failure an unset RTC produces, far beyond any gap a real feed has."""


def frame(serials: list, neighbors: list = None, times: list = None, entity: str = "hq:sw1:Gi1/0/1") -> dict:
    count = len(serials)

    return {
        "entity_key": [entity] * count,
        "event_time": [index * DAY_NS for index in range(count)] if times is None else times,
        "transceiver_serial": serials,
        "lldp_neighbor_chassis_id": ["chassis-a"] * count if neighbors is None else neighbors,
    }


LONE_PORT_SKEW_SECONDS = 500 * 86400
"""A clock bound wide enough for a corpus of one port.

Here the port is the whole stream, so the port's gap between polls is the stream's gap, and the stream's own clock
refuses a time more than a week ahead of it by default. In an estate the other ports keep the stream moving and a
port may go a year between polls under the default bound; these tests are about the port, so they widen the bound
to say so rather than hide it."""


def run(config: Config, payload: dict, **kwargs) -> MessageMeta:
    meta = MessageMeta(get_df_class(config.execution_mode)(payload))
    TC1ChangeStage(config, **kwargs).on_data(meta)

    return meta


def test_execution_modes(config: Config):
    assert issubclass(TC1ChangeStage, GpuAndCpuMixin)

    assert set(TC1ChangeStage(config).supported_execution_modes()) == {ExecutionMode.GPU, ExecutionMode.CPU}


def test_needed_columns(config: Config):
    needed = TC1ChangeStage(config).get_needed_columns()

    assert needed["transceiver_serial_changed"] == TypeId.BOOL8
    assert needed["transceiver_serial_first_seen"] == TypeId.BOOL8
    assert needed["transceiver_serial_distinct_count"] == TypeId.INT64


def test_cli_command_builds():
    from click.testing import CliRunner

    registration = getattr(TC1ChangeStage, "_morpheus_registered_stage", None)

    assert registration is not None
    assert CliRunner().invoke(registration.build_command(), ["--help"]).exit_code == 0


@pytest.mark.gpu_and_cpu_mode
def test_a_substitution_is_detected(config: Config):
    meta = run(config, frame(["SN-AAA", "SN-AAA", "SN-BBB"]))

    assert column_values(meta, "transceiver_serial_changed") == [None, False, True]
    assert column_values(meta, "transceiver_serial_first_seen") == [None, False, True]


@pytest.mark.gpu_and_cpu_mode
def test_a_change_across_a_month_boundary_is_detected(config: Config):
    # The case the period-bucketed feature cannot see. Two samples forty days apart fall in different monthly
    # buckets, each holding one distinct value, so a distinct count reads them as no change at all.
    meta = run(config,
               frame(["SN-AAA", "SN-BBB"], times=[0, 40 * DAY_NS]),
               max_clock_skew_seconds=LONE_PORT_SKEW_SECONDS)

    assert column_values(meta, "transceiver_serial_changed") == [None, True]


@pytest.mark.gpu_and_cpu_mode
def test_a_change_across_any_gap_is_detected(config: Config):
    # No calendar is consulted, so more than a year between polls behaves exactly like a minute.
    meta = run(config,
               frame(["SN-AAA", "SN-BBB"], times=[0, 400 * DAY_NS]),
               max_clock_skew_seconds=LONE_PORT_SKEW_SECONDS)

    assert column_values(meta, "transceiver_serial_changed") == [None, True]


@pytest.mark.gpu_and_cpu_mode
def test_the_first_sample_answers_neither_question(config: Config):
    meta = run(config, frame(["SN-AAA"]))

    # A null, not False. A rule reading "did not change" must not count a port's first appearance as evidence of
    # stability that was never established.
    assert column_values(meta, "transceiver_serial_changed") == [None]
    assert column_values(meta, "transceiver_serial_first_seen") == [None]
    assert column_values(meta, "transceiver_serial_distinct_count") == [1]


@pytest.mark.gpu_and_cpu_mode
def test_nulls_survive_as_nulls_not_false(config: Config):
    meta = run(config, frame(["SN-AAA", "SN-BBB"]))
    changed = meta.get_data("transceiver_serial_changed")

    assert int(changed.isna().sum()) == 1

    if (config.execution_mode == ExecutionMode.CPU):
        # Under pandas that takes the nullable boolean type; a plain object column would let a consumer coerce the
        # unanswerable first row into False.
        assert pd.api.types.is_extension_array_dtype(changed.dtype)


@pytest.mark.gpu_and_cpu_mode
def test_returning_to_a_previous_optic_is_a_change_but_not_new(config: Config):
    meta = run(config, frame(["SN-AAA", "SN-BBB", "SN-AAA"]))

    # Swapped out and swapped back is two substitutions, and the second is explained by the estate's own history.
    assert column_values(meta, "transceiver_serial_changed") == [None, True, True]
    assert column_values(meta, "transceiver_serial_first_seen") == [None, True, False]
    assert column_values(meta, "transceiver_serial_distinct_count") == [1, 2, 2]


@pytest.mark.gpu_and_cpu_mode
def test_an_empty_cage_is_a_value(config: Config):
    meta = run(config, frame([None, None, "SN-AAA", None]))

    # Installing an optic and pulling it are both changes; a null is a physical state, not missing data.
    assert column_values(meta, "transceiver_serial_changed") == [None, False, True, True]


@pytest.mark.gpu_and_cpu_mode
def test_identifiers_are_tracked_independently(config: Config):
    meta = run(config, frame(["SN-AAA", "SN-AAA"], neighbors=["chassis-a", "chassis-b"]))

    # Swapping the optic and re-cabling to a different neighbor are different events.
    assert column_values(meta, "transceiver_serial_changed") == [None, False]
    assert column_values(meta, "lldp_neighbor_chassis_id_changed") == [None, True]


@pytest.mark.gpu_and_cpu_mode
def test_ports_do_not_contaminate_each_other(config: Config):
    payload = {
        "entity_key": ["hq:sw1:Gi1/0/1", "hq:sw1:Gi1/0/2"] * 2,
        "event_time": [0, 0, DAY_NS, DAY_NS],
        "transceiver_serial": ["SN-AAA", "SN-BBB", "SN-AAA", "SN-BBB"],
        "lldp_neighbor_chassis_id": ["chassis-a"] * 4,
    }

    meta = run(config, payload)

    # Two ports legitimately hold different optics; only a change within one port is a substitution.
    assert column_values(meta, "transceiver_serial_changed") == [None, None, False, False]


@pytest.mark.gpu_and_cpu_mode
def test_state_persists_across_messages(config: Config):
    df_class = get_df_class(config.execution_mode)
    stage = TC1ChangeStage(config)

    def message(index: int, serial: str):
        return MessageMeta(df_class(frame([serial], times=[index * DAY_NS])))

    stage.on_data(message(0, "SN-AAA"))
    second = message(1, "SN-BBB")
    stage.on_data(second)

    # The comparison spans the message boundary, which is the whole reason this stage is stateful.
    assert column_values(second, "transceiver_serial_changed") == [True]


@pytest.mark.gpu_and_cpu_mode
def test_out_of_order_sample_is_flagged_not_scored(config: Config):
    payload = frame(["SN-AAA", "SN-AAA", "SN-ZZZ", "SN-AAA"], times=[0, DAY_NS, 0, 2 * DAY_NS])

    meta = run(config, payload)

    # The late sample carries no verdict, and must not have become the state the next one is compared against.
    assert column_values(meta, "transceiver_serial_changed") == [None, False, None, False]


@pytest.mark.gpu_and_cpu_mode
def test_control_message_accepted(config: Config):
    message = ControlMessage()
    message.payload(MessageMeta(get_df_class(config.execution_mode)(frame(["SN-AAA", "SN-BBB"]))))

    TC1ChangeStage(config).on_data(message)

    assert column_values(message.payload(), "transceiver_serial_changed") == [None, True]


@pytest.mark.gpu_and_cpu_mode
def test_tc1_change_stage_pipe(config: Config):
    source_df = get_df_class(config.execution_mode)(frame(["SN-AAA", "SN-AAA", "SN-BBB"]))

    pipe = LinearPipeline(config)
    pipe.set_source(InMemorySourceStage(config, dataframes=[source_df]))
    pipe.add_stage(TC1ChangeStage(config))
    sink = pipe.add_stage(InMemorySinkStage(config))

    pipe.run()

    messages = sink.get_messages()
    assert len(messages) == 1
    assert column_values(messages[0], "transceiver_serial_changed") == [None, False, True]


@pytest.mark.gpu_and_cpu_mode
def test_missing_column_raises(config: Config):
    payload = frame(["SN-AAA"])
    del payload["transceiver_serial"]

    with pytest.raises(KeyError, match="transceiver_serial"):
        run(config, payload)


def test_constructor_validation(config: Config):
    with pytest.raises(ValueError):
        TC1ChangeStage(config, novelty_columns=[])

    with pytest.raises(ValueError):
        TC1ChangeStage(config, max_values=0)


@pytest.mark.cpu_mode
def test_null_entity_keys_are_not_pooled_into_one_port(config: Config):
    # Two rows whose key is null because a site, device, or port was missing upstream. Held against `str(None)` they
    # would share one tracker entity, and the second row's transceiver would read as a substitution on the first
    # row's port. A null key means no identity, so it gets no per-entity features.
    payload = {
        "entity_key": [None, None],
        "event_time": [0, 300 * NS_PER_SECOND],
        "transceiver_serial": ["SN-AAA", "SN-BBB"],
    }
    meta = run(config, payload, novelty_columns=["transceiver_serial"])

    assert column_values(meta, "transceiver_serial_changed") == [None, None]
    assert column_values(meta, "transceiver_serial_first_seen") == [None, None]


@pytest.mark.cpu_mode
def test_a_null_key_does_not_disturb_a_real_ones_state(config: Config):
    # The keyless rows must not leak into a real port's history either.
    payload = {
        "entity_key": ["hq:sw1:Gi1/0/1", None, "hq:sw1:Gi1/0/1"],
        "event_time": [0, 150 * NS_PER_SECOND, 300 * NS_PER_SECOND],
        "transceiver_serial": ["SN-AAA", "SN-ZZZ", "SN-AAA"],
    }
    meta = run(config, payload, novelty_columns=["transceiver_serial"])

    # The real port saw one serial twice. Its first sighting has nothing to compare against, so `changed` is null
    # there; the second is a comparison against the same value, so it is False. Had the keyless row leaked into this
    # port's history, the third row would have compared SN-AAA against SN-ZZZ and reported a substitution.
    assert column_values(meta, "transceiver_serial_changed") == [None, None, False]
    assert column_values(meta, "transceiver_serial_first_seen") == [None, None, False]


@pytest.mark.gpu_and_cpu_mode
def test_a_time_years_ahead_of_the_stream_is_refused_and_moves_nothing(config: Config):
    meta = run(config, frame(["SN-AAA", "SN-AAA", "SN-ZZZ", "SN-AAA"], times=[0, DAY_NS, YEARS_AHEAD_NS, 2 * DAY_NS]))

    assert column_values(meta, "clock_refused") == [False, False, True, False]
    assert column_values(meta, "transceiver_serial_changed")[2] is None
    # Believed, the decade-ahead poll would have been the port's previous one and the next honest poll would have
    # been out of order with no verdict; refused, the optic simply never changed.
    assert column_values(meta, "transceiver_serial_changed")[3] is False


def test_a_clock_bound_that_admits_nothing_is_refused(config: Config):
    with pytest.raises(ValueError, match="max_clock_skew_seconds"):
        TC1ChangeStage(config, max_clock_skew_seconds=0)


# A composed pipeline polls a port hundreds of times for each change, so a stage that lost a poll there almost always
# lost one that said what the next one says. Here each poll that is kept differs from the port's next in something a
# later row reports, and the rows that must leave no state behind are named.
PORT_A = "hq:sw1:Gi1/0/1"
PORT_B = "hq:sw1:Gi1/0/2"
POLLS = [
    # (port, hour, serial, neighbor, whether the stage keeps anything of it)
    (PORT_A, 0, "SN-A", "chassis-a", True),
    (PORT_B, 0, "SN-P", "chassis-p", True),
    (PORT_A, 1, "SN-B", "chassis-a", True),
    (PORT_B, 1, None, "chassis-p", True),
    (None, 2, "SN-Z", "chassis-z", False),
    (PORT_A, 2, "SN-A", "chassis-a", True),
    (PORT_B, 2, "SN-Q", None, True),
    (PORT_A, 1.5, "SN-C", "chassis-c", False),
    (PORT_A, 3, "SN-C", "chassis-a", True),
    (PORT_B, 3, "SN-P", "chassis-q", True),
    (PORT_A, 24 * 3650, "SN-Y", "chassis-y", False),
    (PORT_A, 4, None, "chassis-b", True),
    (PORT_B, 4, None, "chassis-p", True),
    (PORT_A, 5, "SN-C", "chassis-a", True),
    (PORT_B, 5, None, "chassis-r", True),
    (PORT_A, 6, "SN-C", "chassis-c", True),
    (PORT_B, 6, "SN-Q", None, True),
]
POLL_FRAME = {
    "entity_key": [poll[0] for poll in POLLS],
    # Not hours from zero: the clock takes a time before 2001 for an unset one, and would move to the far row.
    "event_time": [(1_700_000_000 + int(poll[1] * 3600)) * NS_PER_SECOND for poll in POLLS],
    "transceiver_serial": [poll[2] for poll in POLLS],
    "lldp_neighbor_chassis_id": [poll[3] for poll in POLLS],
}


@pytest.mark.gpu_and_cpu_mode
def test_a_poll_reports_the_same_however_the_stream_is_batched(config: Config):
    whole = drive_batches(config, TC1ChangeStage(config), POLL_FRAME, [len(POLLS)])

    assert [row["transceiver_serial_changed"] for row in whole[:4]] == [None, None, True, True]
    assert [row["clock_refused"] for row in whole].index(True) == 10

    for sizes in every_cut(len(POLLS)):
        assert drive_batches(config, TC1ChangeStage(config), POLL_FRAME, sizes) == whole, sizes


@pytest.mark.gpu_and_cpu_mode
def test_a_forgotten_poll_would_be_seen(config: Config):
    alone = [1] * len(POLLS)
    whole = drive_batches(config, TC1ChangeStage(config), POLL_FRAME, alone)
    seen = [
        drive_batches(config, TC1ChangeStage(config), POLL_FRAME, alone, forget=position) != whole
        for position in range(len(POLLS))
    ]

    # Nothing follows a port's last poll to miss it: the last two rows.
    assert seen == [poll[4] for poll in POLLS[:-2]] + [False, False]
