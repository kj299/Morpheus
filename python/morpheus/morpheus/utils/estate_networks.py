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
Which addresses are the estate's, which part of it each is in, and which way a flow between two of them runs.

An intruder's traffic runs in two planes. **North/south** crosses the estate's edge: the way in, the command channel
and the way out. **East/west** stays inside it: discovery, and movement from one host to the next. The same feature
means different things in each -- four hundred destinations is a browser going north and a scan going east -- so a
record has to say which it is.

Whether an address is private does not say that. An estate can own public ranges, and its IPv6 addresses are nearly
always globally routable, so to `is_private` most of a dual-stack estate's internal traffic leaves it. Nor is every
private address the estate's: a home network behind a VPN and a cloud provider's metadata service are private too. Only the
estate's own list of its networks answers the question, and this module reads one:

    [{"cidr": "10.0.0.0/22", "zone": "workstations"},
     {"cidr": "10.0.1.0/24", "zone": "servers"},
     {"cidr": "2001:db8:40::/48", "zone": "servers"}]

The longest matching prefix names an address's zone, so a subnet can be carved out of the range around it. Traffic
between two zones is the east/west traffic a segmentation policy is about.

**Without a list** the private ranges stand in for it: RFC 1918 and the IPv6 unique local addresses. That is a guess, and
`basis` says so on every answer, because an estate that runs on the guess is one whose public and IPv6 ranges are read as
the outside.
"""

import ipaddress
import typing

EAST_WEST = "east_west"
"""Both ends are the estate's."""

NORTH_SOUTH_OUT = "north_south_out"
"""From the estate to outside it."""

NORTH_SOUTH_IN = "north_south_in"
"""From outside to the estate."""

EXTERNAL = "external"
"""Neither end is the estate's: transit, a spoofed source, or a network missing from the list."""

LOCAL = "local"
"""Traffic no router forwards between networks: multicast, broadcast, link-local, loopback or an unspecified address."""

DIRECTIONS = (EAST_WEST, NORTH_SOUTH_OUT, NORTH_SOUTH_IN, EXTERNAL, LOCAL)

ESTATE_LIST = "estate_networks"
PRIVATE_RANGES = "private_ranges"
"""The two bases an answer can rest on: the estate's own list, or the private ranges in its absence."""

DEFAULT_RANGES = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
"""RFC 1918 and RFC 4193. Not `100.64.0.0/10`, which RFC 6598 gives to carriers and not to the networks behind them."""

_BROADCAST = ipaddress.ip_address("255.255.255.255")

_MAX_CACHED = 1_000_000

AddressType = typing.Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def parse_address(value: typing.Any) -> typing.Optional[AddressType]:
    """An address, with an IPv4 address carried in IPv6 (`::ffff:10.0.0.5`) unwrapped, or `None` if it is not one."""
    if (value is None):
        return None

    try:
        address = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return None

    mapped = getattr(address, "ipv4_mapped", None)

    return address if mapped is None else mapped


def _is_local(address: AddressType) -> bool:
    return (address.is_multicast or address.is_link_local or address.is_loopback or address.is_unspecified
            or address == _BROADCAST)


class EstateNetworks:
    """
    The estate's networks, by longest prefix.

    Parameters
    ----------
    networks : list of dict, optional
        One entry per network: `cidr`, and `zone`, the name of the part of the estate it is. A network with no zone
        is the estate's, in no named part. Omitted, the private ranges are used, with no zones.

    Raises
    ------
    ValueError
        If the list is empty, an entry has no `cidr`, a `cidr` is not a network or has host bits set, or one network
        is given two zones.
    """

    def __init__(self, networks: typing.Optional[typing.Sequence[dict]] = None):
        if (networks is not None and len(networks) == 0):
            raise ValueError("an estate with no networks has no inside; omit the list to use the private ranges")

        self.basis = PRIVATE_RANGES if networks is None else ESTATE_LIST
        """What an answer rests on: `ESTATE_LIST` or `PRIVATE_RANGES`."""

        # Per IP version and prefix length, the networks of that length, longest first: one dictionary lookup a length.
        self._tables: dict[int, dict[int, dict[int, typing.Optional[str]]]] = {4: {}, 6: {}}
        self._cache: dict[str, tuple] = {}

        for entry in ([{"cidr": cidr} for cidr in DEFAULT_RANGES] if networks is None else networks):
            if (not entry.get("cidr")):
                raise ValueError(f"an estate network needs a cidr, received {entry!r}")

            # Strict: a prefix with host bits set is a typing error, and accepting it would classify a different
            # network from the one that was meant.
            try:
                network = ipaddress.ip_network(str(entry["cidr"]).strip())
            except ValueError as error:
                raise ValueError(f"{entry['cidr']!r} is not a network: {error}") from error

            zone = str(entry["zone"]).strip() if entry.get("zone") else None
            table = self._tables[network.version].setdefault(network.prefixlen, {})
            prefix = int(network.network_address)

            if (table.setdefault(prefix, zone) != zone):
                raise ValueError(f"{network} is listed as {table[prefix]!r} and as {zone!r}")

        self._tables = {
            version: dict(sorted(lengths.items(), reverse=True))
            for (version, lengths) in self._tables.items()
        }

    def locate(self, value: typing.Any) -> tuple[typing.Optional[bool], bool, typing.Optional[str]]:
        """
        Where one address is.

        Returns
        -------
        tuple of (inside, local, zone)
            `inside` is whether it is the estate's, `None` if it is not an address; `local` whether it is one no
            router forwards to; `zone` the part of the estate it is in, where that is named.
        """
        if (value is None):
            return (None, False, None)

        text = str(value)
        found = self._cache.get(text)

        if (found is None):
            found = self._locate(parse_address(text))

            if (len(self._cache) >= _MAX_CACHED):
                self._cache.clear()

            self._cache[text] = found

        return found

    def _locate(self, address: typing.Optional[AddressType]) -> tuple:
        if (address is None):
            return (None, False, None)

        if (_is_local(address)):
            return (False, True, None)

        (number, width) = (int(address), address.max_prefixlen)

        for (length, table) in self._tables[address.version].items():
            prefix = (number >> (width - length)) << (width - length)

            if (prefix in table):
                return (True, False, table[prefix])

        return (False, False, None)

    def direction(self, source: typing.Any, destination: typing.Any) -> typing.Optional[str]:
        """
        Which way a flow runs: one of `DIRECTIONS`, or `None` where an end is not an address.

        Parameters
        ----------
        source, destination : str
            The end that opened the connection and the end it was opened to.
        """
        (src_inside, src_local, _) = self.locate(source)
        (dst_inside, dst_local, _) = self.locate(destination)

        if (src_inside is None or dst_inside is None):
            return None

        if (src_local or dst_local):
            return LOCAL

        if (src_inside):
            return EAST_WEST if dst_inside else NORTH_SOUTH_OUT

        return NORTH_SOUTH_IN if dst_inside else EXTERNAL

    def crosses_zones(self, source: typing.Any, destination: typing.Any) -> typing.Optional[bool]:
        """Whether an east/west flow leaves its zone, or `None` where it is not one or either end's zone is unnamed."""
        if (self.direction(source, destination) != EAST_WEST):
            return None

        (_, _, src_zone) = self.locate(source)
        (_, _, dst_zone) = self.locate(destination)

        return None if src_zone is None or dst_zone is None else src_zone != dst_zone
