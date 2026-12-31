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
Which flow records are the same flow told twice, and which end of a connection opened it.

Every count a layer 3 stage takes -- how many places a source reached, how regularly a pair talks -- assumes one
record per flow with the end that opened it as the source. An exporter that writes biflows (RFC 5103) at one point in
the estate gives exactly that. Two ordinary deployments do not:

- **Several exporters on one path.** Traffic between two parts of the estate crosses an access router, a core and
  another access router, and each exports it. The same flow arrives two or three times, milliseconds apart by clocks
  that do not quite agree. A beacon's regular interval becomes a regular interval and a near-zero one, and its
  coefficient of variation goes from nothing to above one.
- **One record per direction.** An exporter that does not write biflows reports the reply as a flow of its own, with
  the server as its source. A DNS server answering three hundred clients is then a source that reached three hundred
  places on three hundred ports, which is a scan by every measure this layer has.

This module says, for each record, whether it repeats one already seen and which end is its source.

**A repeat** is a record of the same connection in the same direction, from *another* exporter, starting within
`tolerance_ns` of one already seen. A second record from the same exporter is never a repeat: it is the next report
of a long flow, or a new one.

A record of the connection as it left an address translation is a repeat too, however few exporters there are. The
device that translated it says so, and a router beyond that device reports the same flow from an address the client
never had. Whichever of the two is read first is the one counted: where the outside router's clock put its record
first, it is the translating device's that repeats it.

**The opener** is the source of the first record seen of the connection. That first record can be the reply, because
both directions of a short exchange fall in one millisecond and an exporter's clock counts no finer. So a record that
carries one direction only, from a service port to one that is not, is *presumed* to be a reply even with no request
seen. A service port is one that servers are known to listen on, and not any port below 1024: an NFS client binds one
of those to show the server it is privileged. Where both ports are the same number, as in NetBIOS, IKE and NTP between
peers, either end can open, so a record that describes both directions is taken at its word about which one did.

**The presumption is not free.** A scanner that sends from port 53 or 443 would be presumed a server and never
counted. A real server's replies are matched by requests; a scanner's are not. A source with more than
`max_unanswered` presumed replies that no request has matched within `grace_ns` loses the presumption, and what it
sends after that counts as opened by it. Each request that does arrive settles its own reply and one older one, so a
server whose exporter missed some of the requests gets the presumption back once they arrive, and a source most of
whose targets stay silent does not.
"""

import collections
import dataclasses
import typing

from morpheus.utils.tracker_state import StateMixin

NS_PER_SECOND = 10**9

INITIATOR = "initiator"
"""The record's source opened the connection."""

RESPONDER = "responder"
"""The record's source answered it."""

DEFAULT_IDLE_NS = 3600 * NS_PER_SECOND
DEFAULT_TOLERANCE_NS = 2 * NS_PER_SECOND
"""How far two exporters' start times for one flow may differ. NTP-disciplined routers agree far more closely; two
seconds leaves room for one that is not, and is below any interval a beacon rule reads."""

DEFAULT_GRACE_NS = 60 * NS_PER_SECOND
DEFAULT_MAX_UNANSWERED = 5
DEFAULT_MAX_CONNECTIONS = 1_000_000
DEFAULT_MAX_SOURCES = 100_000

DEFAULT_SERVICE_PORTS = (
    *(21,
      22,
      23,
      25,
      53,
      67,
      69,
      80,
      88,
      110,
      111,
      119,
      123,
      135,
      137,
      138,
      139,
      143,
      161,
      162,
      179,
      389,
      427,
      443,
      445),
    *(464, 465, 500, 512, 513, 514, 515, 543, 544, 547, 548, 554, 587, 593, 623, 631, 636, 853, 860, 873, 902, 989),
    *(990, 992, 993, 994, 995, 1080, 1194, 1433, 1434, 1521, 1723, 1812, 1813, 1883, 2049, 2375, 2376, 2379, 2380,
      3128),
    *(3260, 3268, 3269, 3306, 3389, 4500, 5060, 5061, 5353, 5432, 5671, 5672, 5900, 5901, 5985, 5986, 6379, 6443, 8000),
    *(8080, 8443, 8883, 9042, 9092, 9100, 9200, 9300, 10250, 11211, 27017))
"""Registered ports that servers commonly listen on. A port below 1024 that is not here says nothing about which end is
the server, because a privileged client may bind it. Port 20 is left out for the other reason: an FTP server opens its
data connection from it."""

_MAX_STARTS = 8
"""Recent starts kept per direction, to match another exporter's record against."""

_MAX_UNMATCHED = 1024
"""Unmatched replies kept per source. The oldest are the ones kept, since only a reply past its grace says anything."""


def _is_service(port: typing.Optional[int], service_ports: typing.Container[int]) -> bool:
    return port is not None and port in service_ports


def answers_from(src_port: typing.Optional[int],
                 dst_port: typing.Optional[int],
                 service_ports: typing.Container[int] = DEFAULT_SERVICE_PORTS) -> bool:
    """Whether the ports alone say a record runs from a server to its client: a service port, to one that is not."""
    return dst_port is not None and _is_service(src_port, service_ports) and not _is_service(dst_port, service_ports)


@dataclasses.dataclass(frozen=True)
class StitchResult:
    """
    What one flow record is.

    Attributes
    ----------
    role : str
        `INITIATOR` or `RESPONDER`: which end of the connection the record's source is.
    duplicate : bool
        This flow has already been reported in this direction, by another exporter or as it was before a translation.
    presumed : bool
        The role is `RESPONDER` by the ports alone; no request has been seen.
    """

    role: str
    duplicate: bool
    presumed: bool

    @property
    def counted(self) -> bool:
        """Whether a count of what a source did should include the record."""
        return self.role == INITIATOR and not self.duplicate


@dataclasses.dataclass
class _Conversation:
    opener: str
    first_ns: int
    last_ns: int
    server: typing.Optional[str] = None
    """The source of the reply it was first seen by, until a request is seen."""
    starts: dict = dataclasses.field(default_factory=dict)


class FlowStitchTracker(StateMixin):
    """
    Match each flow record with the others of its connection.

    Parameters
    ----------
    idle_ns : int, default = 1 hour
        Silence after which a tuple names a new connection.
    tolerance_ns : int, default = 2 seconds
        How far apart two exporters may put the start of one flow.
    grace_ns : int, default = 1 minute
        How long a presumed reply may go without its request before it counts as unanswered.
    max_unanswered : int, default = 5
        Unanswered presumed replies, within `idle_ns`, after which a source is no longer presumed to be a server.
    service_ports : iterable of int
        The ports that servers listen on.
    max_connections : int, default = 1000000
        Connections remembered, least recently seen dropped first.
    max_sources : int, default = 100000
        Sources whose presumed replies are remembered, least recently seen dropped first.

    Raises
    ------
    ValueError
        If a bound is not positive, or `tolerance_ns`, `grace_ns` or `max_unanswered` is negative.
    """

    def __init__(self,
                 idle_ns: int = DEFAULT_IDLE_NS,
                 tolerance_ns: int = DEFAULT_TOLERANCE_NS,
                 grace_ns: int = DEFAULT_GRACE_NS,
                 max_unanswered: int = DEFAULT_MAX_UNANSWERED,
                 service_ports: typing.Iterable[int] = DEFAULT_SERVICE_PORTS,
                 max_connections: int = DEFAULT_MAX_CONNECTIONS,
                 max_sources: int = DEFAULT_MAX_SOURCES):
        for (name, value) in (("idle_ns", idle_ns), ("max_connections", max_connections), ("max_sources", max_sources)):
            if (value <= 0):
                raise ValueError(f"{name} must be positive, received {value}")

        for (name, value) in (("tolerance_ns", tolerance_ns), ("grace_ns", grace_ns), ("max_unanswered",
                                                                                       max_unanswered)):
            if (value < 0):
                raise ValueError(f"{name} must not be negative, received {value}")

        self._idle_ns = idle_ns
        self._tolerance_ns = tolerance_ns
        self._grace_ns = grace_ns
        self._max_unanswered = max_unanswered
        self._service_ports = frozenset(int(port) for port in service_ports)
        self._max_connections = max_connections
        self._max_sources = max_sources

        self._conversations: collections.OrderedDict[str, _Conversation] = collections.OrderedDict()
        # Per source, the presumed replies no request has matched yet: connection to when it was seen.
        self._unmatched: collections.OrderedDict[str, dict[str, int]] = collections.OrderedDict()
        # What a connection's key became beyond a translation, and when the flows so translated started.
        self._translated: collections.OrderedDict[str, list[int]] = collections.OrderedDict()

    def observe(self,
                key: str,
                source: str,
                destination: str,
                time_ns: int,
                exporter: typing.Optional[str] = None,
                src_port: typing.Optional[int] = None,
                dst_port: typing.Optional[int] = None,
                one_way: bool = False,
                alias: typing.Optional[str] = None) -> StitchResult:
        """
        Say what one record is, given the records of its connection seen before it.

        Parameters
        ----------
        key : str
            The connection: its Community ID, which both directions share, with the scope it belongs to.
        source, destination : str
            The record's two addresses.
        time_ns : int
            When the flow started, in event time.
        exporter : str, optional
            Who reported it. Without one a record is never a repeat, since there is nothing to say it is another's.
        src_port, dst_port : int, optional
            The transport ports.
        one_way : bool, default = False
            The record describes one direction only, so the reply is a record of its own.
        alias : str, optional
            The connection's key as it left the device that translated it, from that device's record.
        """
        conversation = self._conversations.get(key)
        # A record from before the connection being tracked is about an earlier one. It is answered on its own and
        # remembered nowhere, because the connection that came after it is the one still being reported.
        belated = conversation is not None and time_ns < conversation.first_ns - self._idle_ns

        if (conversation is not None and (belated or time_ns > conversation.last_ns + self._idle_ns)):
            conversation = None

        if (conversation is None):
            replying = one_way and answers_from(src_port, dst_port, self._service_ports)
            presumed = replying and self._is_presumed_server(source, time_ns)
            conversation = _Conversation(opener=destination if presumed else source,
                                         first_ns=time_ns,
                                         last_ns=time_ns,
                                         server=source if replying else None)

            if (not belated):
                self._conversations[key] = conversation

                if (replying):
                    self._note_unmatched(source, key, time_ns)
        elif (conversation.server is not None and source != conversation.server):
            # The request. The other end was a server after all, whether or not it was still presumed to be one.
            self._match(conversation.server, key)
            conversation.opener = source
            conversation.server = None

        if (not belated):
            conversation.first_ns = min(conversation.first_ns, time_ns)
            conversation.last_ns = max(conversation.last_ns, time_ns)
            self._conversations.move_to_end(key)

            while (len(self._conversations) > self._max_connections):
                self._conversations.popitem(last=False)

        either_end = not one_way and src_port is not None and src_port == dst_port
        opened = source == conversation.opener or (either_end
                                                   and not self._started(conversation, conversation.opener, time_ns))
        role = INITIATOR if opened else RESPONDER
        repeated = self._repeats(conversation, source, time_ns, exporter) or self._is_translation(key, time_ns)

        if (alias is not None and alias != key and opened):
            if (self._was_counted_beyond(alias, time_ns)):
                repeated = True
            else:
                self._note_translation(alias, time_ns)

        return StitchResult(role=role,
                            duplicate=repeated,
                            presumed=role == RESPONDER and conversation.server is not None)

    def _note_unmatched(self, source: str, key: str, time_ns: int) -> None:
        """Remember a reply until its request is seen."""
        unmatched = self._unmatched.setdefault(source, {})
        self._unmatched.move_to_end(source)

        if (len(unmatched) < max(_MAX_UNMATCHED, self._max_unanswered + 1)):
            unmatched[key] = time_ns

        while (len(self._unmatched) > self._max_sources):
            self._unmatched.popitem(last=False)

    def _match(self, server: str, key: str) -> None:
        """Settle the reply this request belongs to, and the oldest one still without a request."""
        unmatched = self._unmatched.get(server)

        if (unmatched is None):
            return

        unmatched.pop(key, None)

        if (len(unmatched) > 0):
            del unmatched[next(iter(unmatched))]

        if (len(unmatched) == 0):
            del self._unmatched[server]

    def _note_translation(self, alias: str, time_ns: int) -> None:
        starts = self._translated.setdefault(alias, [])
        starts.append(time_ns)
        del starts[:-_MAX_STARTS]
        self._translated.move_to_end(alias)

        while (len(self._translated) > self._max_connections):
            self._translated.popitem(last=False)

    def _is_translation(self, key: str, time_ns: int) -> bool:
        """Whether this is a flow already reported from inside the device that translated it."""
        return any(abs(time_ns - start_ns) <= self._tolerance_ns for start_ns in self._translated.get(key, ()))

    def _was_counted_beyond(self, alias: str, time_ns: int) -> bool:
        """Whether a router beyond the translation reported this flow before anything inside it did."""
        beyond = self._conversations.get(alias)

        if (beyond is None):
            return False

        # A start that repeats a flow already reported from inside was not the one counted.
        return any(
            abs(time_ns - start_ns) <= self._tolerance_ns and not self._is_translation(alias, start_ns)
            for (start_ns, _) in beyond.starts.get(beyond.opener, ()))

    def _started(self, conversation: _Conversation, source: str, time_ns: int) -> bool:
        """Whether a flow from `source` started when this one did."""
        return any(
            abs(time_ns - start_ns) <= self._tolerance_ns for (start_ns, _) in conversation.starts.get(source, ()))

    def _is_presumed_server(self, source: str, time_ns: int) -> bool:
        """Whether this source still has the benefit of the doubt."""
        unmatched = self._unmatched.get(source)

        if (unmatched is None):
            return True

        unanswered = 0
        expired = []

        # In the order they were seen, so the first one still within its grace ends the walk.
        for (key, seen_ns) in unmatched.items():
            if (time_ns - seen_ns <= self._grace_ns):
                break

            if (time_ns - seen_ns > self._idle_ns):
                expired.append(key)
                continue

            unanswered += 1

            if (unanswered > self._max_unanswered):
                break

        for key in expired:
            del unmatched[key]

        return unanswered <= self._max_unanswered

    def _repeats(self, conversation: _Conversation, source: str, time_ns: int, exporter: typing.Optional[str]) -> bool:
        """Whether another exporter already reported a flow of this direction starting when this one did."""
        starts = conversation.starts.setdefault(source, [])

        for (start_ns, first_exporter) in starts:
            if (abs(time_ns - start_ns) <= self._tolerance_ns and None not in (exporter, first_exporter)
                    and first_exporter != exporter):
                return True

        starts.append((time_ns, exporter))
        del starts[:-_MAX_STARTS]

        return False
