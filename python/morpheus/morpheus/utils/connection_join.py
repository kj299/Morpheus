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
Which records of different layers are sightings of one network connection.

A Community ID names a five-tuple, and a five-tuple is not a connection. Four things separate the two, and a join on
the hash alone gets each of them wrong:

- **A tuple is used again.** A client's ephemeral ports wrap, and next week's connection to the same server can carry
  this week's identifier. A sighting is therefore joined only within `idle_ns` of the ones before it; a longer
  silence ends the connection, and the next sighting begins another.
- **Records do not arrive in layer order.** A flow exporter reports a flow when it ends or when its timer runs out,
  which is after the packet sensor and the inspection point have reported the same connection. A record that finds
  no lower layer waits, and is joined when one arrives. So a record is joined whatever order the layers came in, up to
  the number kept waiting. *Which* lower record is its parent is the nearest layer that had been seen by then, and the
  earliest record of it: a handshake that arrives after both the flow and the TLS record leaves the TLS record joined
  to the flow. The connection is the same one either way.
- **Private addresses repeat.** Two tenants can both have a `10.0.0.5` talking to a `10.0.0.9`. The caller puts the
  scope in the key; a connection is never shared between two scopes.
- **Address translation gives one connection two tuples.** The device that translated it is the only witness to both,
  so its record carries both keys. A gateway gives an outside port to another client within minutes, and the other
  client's packets can be reported before the record that says whose they are. So a key that is known only as what a
  tuple was translated to stands for that connection for `translation_ns` and no longer, and a record that maps a key
  differently from the one before it moves that key to a new connection rather than merging two clients into one.
  What this cannot tell apart is a port given to a second client within `translation_ns` of the first.

The tracker holds what a connection's earliest sighting at each layer was and which sightings still wait for a parent.
Connections are bounded by `max_connections`, least recently seen first. One dropped and seen again starts over,
which is a missed join and never a wrong one.
"""

import collections
import dataclasses
import typing

from morpheus.utils.tracker_state import StateMixin

NS_PER_SECOND = 10**9

DEFAULT_IDLE_NS = 3600 * NS_PER_SECOND
"""How long a connection may go unseen before its tuple is taken to be a new one. An hour, which is longer than the
timers exporters report a long-lived flow on, commonly one to thirty minutes, and far shorter than a tuple's reuse in
an ordinary estate. Measured in event time, so an exporter that stamps every report of a long flow with the flow's own
start does not extend it."""

DEFAULT_TRANSLATION_NS = 30 * NS_PER_SECOND
"""How far apart in event time the record that translated a tuple and a record seen beyond the translation may be. The
flow, its handshake and its TLS hello all begin together, so half a minute is room for clocks that disagree; gateways
commonly hold a closed connection's port for longer than that before giving it to another client."""

DEFAULT_MAX_CONNECTIONS = 1_000_000

DEFAULT_MAX_WAITING = 16
"""Records of one connection kept waiting for a lower layer. The oldest is dropped first, which is a missed join."""


@dataclasses.dataclass(frozen=True)
class Sighting:
    """
    One record of a connection.

    Attributes
    ----------
    uid : str
        The record's own identifier.
    layer : int
        The OSI layer it was seen at.
    key : str
        The key it was seen under, which for a record from beyond an address translation is the other tuple's.
    detail : tuple
        Whatever the caller needs back when the record is joined later than it arrived.
    """

    uid: str
    layer: int
    key: str
    detail: tuple = ()


@dataclasses.dataclass(frozen=True)
class Join:
    """A sighting and the lower layer's earliest sighting of the same connection."""

    parent: Sighting
    child: Sighting

    @property
    def translated(self) -> bool:
        """Whether the two carried different tuples, so that only a translation record connects them."""
        return self.parent.key != self.child.key


@dataclasses.dataclass
class _Connection:
    first_ns: int
    last_ns: int
    keys: dict = dataclasses.field(default_factory=dict)
    """Each key it is known by, and the first and last time a record named that key."""
    first: dict = dataclasses.field(default_factory=dict)
    """Per layer, the earliest record of it and when that was."""
    onward: dict = dataclasses.field(default_factory=dict)
    """What each key was translated to, and `origin` the reverse. Two maps, because a second gateway translates
    again."""
    origin: dict = dataclasses.field(default_factory=dict)
    waiting: list = dataclasses.field(default_factory=list)


class ConnectionJoinTracker(StateMixin):
    """
    Join each connection's sightings to the nearest layer below them that saw it.

    Parameters
    ----------
    idle_ns : int, default = 1 hour
        Silence that ends a connection, in nanoseconds of event time.
    max_connections : int, default = 1000000
        Connections remembered, least recently seen dropped first.
    max_waiting : int, default = 16
        Sightings of one connection kept waiting for a lower layer.
    translation_ns : int, default = 30 seconds
        How far from the record that translated a tuple a record seen beyond the translation may be, in nanoseconds of
        event time.

    Raises
    ------
    ValueError
        If any bound is not positive.
    """

    def __init__(self,
                 idle_ns: int = DEFAULT_IDLE_NS,
                 max_connections: int = DEFAULT_MAX_CONNECTIONS,
                 max_waiting: int = DEFAULT_MAX_WAITING,
                 translation_ns: int = DEFAULT_TRANSLATION_NS):
        for (name, value) in (("idle_ns", idle_ns), ("max_connections", max_connections), ("max_waiting", max_waiting),
                              ("translation_ns", translation_ns)):
            if (value <= 0):
                raise ValueError(f"{name} must be positive, received {value}")

        self._idle_ns = idle_ns
        self._max_connections = max_connections
        self._max_waiting = max_waiting
        self._translation_ns = translation_ns

        # Connections by a number of their own, because one can be known by two keys, and the keys that lead to them.
        self._next = 0
        self._connections: collections.OrderedDict[int, _Connection] = collections.OrderedDict()
        self._by_key: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._connections)

    def observe(self, sighting: Sighting, time_ns: int, alias: typing.Optional[str] = None) -> list[Join]:
        """
        Record one sighting and return every join it completes, its own and those of records that waited for it.

        Parameters
        ----------
        sighting : `Sighting`
            The record.
        time_ns : int
            When it happened, in event time.
        alias : str, optional
            The same connection's other key, from a record that saw an address translation.

        Returns
        -------
        list of `Join`
            In the order the joined records arrived. Empty for a record from before the connection its key now names.
        """
        # A translation reported late, about a port that has since been given to another connection, says nothing about
        # the one that holds it now.
        if (alias is None or alias == sighting.key or self._superseded(sighting.key, alias, time_ns)):
            alias = None

        found = []

        for key in [sighting.key] if alias is None else [sighting.key, alias]:
            number = self._by_key.get(key)

            if (number is None or number in found):
                continue

            connection = self._connections[number]
            translated = key == alias or key in connection.origin
            standing = self._standing(connection, key, time_ns, translated)

            if (standing < 0 and key == alias):
                # The key names a later connection by now, so this record is not evidence about it.
                alias = None
            elif (standing < 0):
                # From an earlier use of the tuple than the one being tracked. It joins nothing, and it must not end
                # the connection that came after it.
                return []
            elif (standing > 0 and not translated):
                self._forget(number)
            elif (standing > 0 or self._remapped(connection, sighting.key, alias)):
                self._detach(number, key)
            else:
                found.append(number)

        if (len(found) == 0):
            number = self._next
            self._next += 1
            self._connections[number] = _Connection(first_ns=time_ns, last_ns=time_ns)
        else:
            number = found[0]

            for other in found[1:]:
                self._merge(number, other)

        connection = self._connections[number]
        connection.first_ns = min(connection.first_ns, time_ns)
        connection.last_ns = max(connection.last_ns, time_ns)

        for key in [sighting.key] if alias is None else [sighting.key, alias]:
            self._by_key[key] = number
            (first, last) = connection.keys.get(key, (time_ns, time_ns))
            connection.keys[key] = (min(first, time_ns), max(last, time_ns))

        if (alias is not None):
            connection.onward[sighting.key] = alias
            connection.origin[alias] = sighting.key

        self._connections.move_to_end(number)
        self._note(connection, time_ns, sighting)
        connection.waiting.append(sighting)
        joins = self._settle(connection)

        while (len(self._connections) > self._max_connections):
            self._forget(next(iter(self._connections)))

        return joins

    def _standing(self, connection: _Connection, key: str, time_ns: int, translated: bool) -> int:
        """Whether a time is before what `key` says of this connection (-1), within it (0) or after it (1)."""
        (first, last) = connection.keys[key] if translated else (connection.first_ns, connection.last_ns)
        reach = self._translation_ns if translated else self._idle_ns

        return (time_ns > last + reach) - (time_ns < first - reach)

    @staticmethod
    def _note(connection: _Connection, time_ns: int, sighting: Sighting) -> None:
        """Keep the earliest sighting of its layer, with the identifier deciding between two at one instant."""
        held = connection.first.get(sighting.layer)

        if (held is None or (time_ns, sighting.uid) < (held[0], held[1].uid)):
            connection.first[sighting.layer] = (time_ns, sighting)

    @staticmethod
    def _remapped(connection: _Connection, key: str, alias: typing.Optional[str]) -> bool:
        """Whether a translation of `key` to `alias` contradicts one this connection already carries."""
        return alias is not None and (connection.onward.get(key, alias) != alias
                                      or connection.origin.get(alias, key) != key)

    def _superseded(self, key: str, alias: str, time_ns: int) -> bool:
        """Whether a contradicting translation comes from before the connection it contradicts began."""
        held = [self._connections[self._by_key[name]] for name in (key, alias) if name in self._by_key]

        return any(self._remapped(connection, key, alias) and time_ns < connection.first_ns for connection in held)

    def _settle(self, connection: _Connection) -> list[Join]:
        """Join every waiting sighting that has a layer below it now."""
        joins = []
        waiting = []

        for child in connection.waiting:
            below = [layer for layer in connection.first if layer < child.layer]

            if (len(below) == 0):
                waiting.append(child)
            else:
                joins.append(Join(parent=connection.first[max(below)][1], child=child))

        connection.waiting = waiting[-self._max_waiting:]

        return joins

    def _merge(self, number: int, other: int) -> None:
        """Fold one connection into another, once a translation record has shown they are the same."""
        (kept, folded) = (self._connections[number], self._connections[other])

        for (key, seen) in folded.keys.items():
            self._by_key[key] = number
            kept.keys[key] = seen

        for (time_ns, sighting) in folded.first.values():
            self._note(kept, time_ns, sighting)

        kept.onward.update(folded.onward)
        kept.origin.update(folded.origin)
        kept.waiting.extend(folded.waiting)
        kept.first_ns = min(kept.first_ns, folded.first_ns)
        kept.last_ns = max(kept.last_ns, folded.last_ns)
        del self._connections[other]

    def _detach(self, number: int, key: str) -> None:
        """Take one key from a connection that keeps its others, because the key names a different connection now."""
        connection = self._connections[number]
        del connection.keys[key]
        del self._by_key[key]

        if (len(connection.keys) == 0):
            del self._connections[number]

    def _forget(self, number: int) -> None:
        for key in self._connections.pop(number).keys:
            if (self._by_key.get(key) == number):
                del self._by_key[key]
