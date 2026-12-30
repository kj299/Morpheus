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

import pytest

from morpheus.utils.estate_networks import EAST_WEST
from morpheus.utils.estate_networks import ESTATE_LIST
from morpheus.utils.estate_networks import EXTERNAL
from morpheus.utils.estate_networks import LOCAL
from morpheus.utils.estate_networks import NORTH_SOUTH_IN
from morpheus.utils.estate_networks import NORTH_SOUTH_OUT
from morpheus.utils.estate_networks import PRIVATE_RANGES
from morpheus.utils.estate_networks import EstateNetworks

NETWORKS = [
    {
        "cidr": "10.0.0.0/16", "zone": "workstations"
    },
    {
        "cidr": "10.0.1.0/24", "zone": "servers"
    },
    {
        "cidr": "198.18.40.0/24", "zone": "dmz"
    },
    {
        "cidr": "2001:db8:40::/48", "zone": "servers"
    },
    {
        "cidr": "10.9.0.0/16"
    },
]
"""A private range with a subnet carved out of it, a public range the estate owns, an IPv6 one, and one unnamed."""


@pytest.mark.parametrize(
    "source, destination, direction",
    [
        ("10.0.0.5", "10.0.1.9", EAST_WEST),
        ("10.0.0.5", "8.8.8.8", NORTH_SOUTH_OUT),
        ("8.8.8.8", "10.0.1.9", NORTH_SOUTH_IN),
        ("8.8.8.8", "1.1.1.1", EXTERNAL),
        # REGRESSION: the estate's own public range and its IPv6 were read as the outside.
        ("10.0.0.5", "198.18.40.7", EAST_WEST),
        ("2001:db8:40::5", "2001:db8:40::9", EAST_WEST),
        ("10.0.0.5", "2001:db8:41::9", NORTH_SOUTH_OUT),
        # Private, and not on the list: a home network behind a VPN is not the estate.
        ("192.168.1.20", "10.0.1.9", NORTH_SOUTH_IN),
        # An IPv4 address carried in IPv6 is that IPv4 address.
        ("::ffff:10.0.0.5", "10.0.1.9", EAST_WEST),
        ("10.0.0.5", "224.0.0.251", LOCAL),
        ("10.0.0.5", "255.255.255.255", LOCAL),
        ("169.254.1.1", "10.0.0.5", LOCAL),
        ("fe80::1", "ff02::1", LOCAL),
        ("0.0.0.0", "10.0.0.5", LOCAL),
        ("not-an-address", "10.0.0.5", None),
        (None, "10.0.0.5", None),
    ])
def test_a_flow_runs_the_way_the_estates_own_list_says(source, destination, direction):
    assert EstateNetworks(NETWORKS).direction(source, destination) == direction


def test_the_longest_prefix_names_the_zone():
    networks = EstateNetworks(NETWORKS)

    assert networks.locate("10.0.0.5") == (True, False, "workstations")
    assert networks.locate("10.0.1.9") == (True, False, "servers")
    assert networks.locate("10.9.0.1") == (True, False, None)
    assert networks.locate("8.8.8.8") == (False, False, None)


def test_crossing_is_a_question_about_two_named_zones():
    networks = EstateNetworks(NETWORKS)

    assert networks.crosses_zones("10.0.0.5", "10.0.1.9") is True
    assert networks.crosses_zones("10.0.0.5", "10.0.2.9") is False
    # One zone can be several networks, of either version.
    assert networks.crosses_zones("10.0.1.9", "2001:db8:40::9") is False
    # Leaving the estate is not crossing a zone, and a network with no name cannot be compared.
    assert networks.crosses_zones("10.0.0.5", "8.8.8.8") is None
    assert networks.crosses_zones("10.0.0.5", "10.9.0.1") is None


def test_without_a_list_the_private_ranges_stand_in_and_say_so():
    guess = EstateNetworks()

    assert guess.basis == PRIVATE_RANGES and EstateNetworks(NETWORKS).basis == ESTATE_LIST
    assert guess.direction("10.0.0.5", "192.168.1.1") == EAST_WEST
    assert guess.direction("fd12::5", "fd12::9") == EAST_WEST
    # What the guess cannot know, and a carrier's shared range is not the estate's.
    assert guess.direction("10.0.0.5", "198.18.40.7") == NORTH_SOUTH_OUT
    assert guess.direction("10.0.0.5", "100.64.0.1") == NORTH_SOUTH_OUT


@pytest.mark.parametrize("networks, message",
                         [
                             ([], "no inside"),
                             ([{
                                 "zone": "servers"
                             }], "needs a cidr"),
                             ([{
                                 "cidr": "10.0.0.5/24"
                             }], "not a network"),
                             ([{
                                 "cidr": "10.0.0.0/24", "zone": "a"
                             }, {
                                 "cidr": "10.0.0.0/24", "zone": "b"
                             }], "listed as"),
                         ])
def test_a_list_that_cannot_be_read_as_meant_is_refused(networks: list, message: str):
    with pytest.raises(ValueError, match=message):
        EstateNetworks(networks)
