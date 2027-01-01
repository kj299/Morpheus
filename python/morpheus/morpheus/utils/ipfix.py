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
IPFIX messages, read from a packet capture of what exporters sent, as one record per data record.

A flow exporter speaks IPFIX (RFC 7011) over UDP, and the first thing a deployment can show it receives is a
capture of that traffic. This module reads one: a classic libpcap file of Ethernet frames, of which the UDP
datagrams to the collector's port are IPFIX messages. Templates are kept per exporter address, observation
domain and template, as the RFC requires, so a data set is decoded only with the template its own exporter
announced for that domain; a data set whose template has not been seen is counted and skipped rather than guessed
at, because an exporter re-announces its templates and a collector that guesses decodes garbage.

Every data record becomes a dict keyed by the information element's name from the IANA registry, with the
reverse direction of a biflow (RFC 5103, enterprise 29305) as `reverse` plus the capitalized name, and four
fields about where it came from: `exporter_address`, `observation_domain_id`, `export_time` (the message
header's, in seconds) and `received_ns`, the capture timestamp, which is when the collector received it.

Only the elements the TC-3 normalization reads are named; any other element is skipped by its length, including
variable-length ones, so a template carrying more than these decodes and loses nothing anyone reads.

`write_pcap` and `encode_message` are the other direction, so a fixture can be produced from records and read
back by the same rules a real capture is.
"""

import dataclasses
import ipaddress
import struct
import typing

IPFIX_VERSION = 10
IPFIX_PORT = 4739
"""The IANA port for IPFIX over UDP."""

TEMPLATE_SET_ID = 2
OPTIONS_TEMPLATE_SET_ID = 3
VARIABLE_LENGTH = 65535
REVERSE_PEN = 29305
"""The private enterprise number RFC 5103 assigns to reverse information elements."""

PCAP_MAGIC = 0xA1B2C3D4
PCAP_MAGIC_NANOSECOND = 0xA1B23C4D
LINKTYPE_ETHERNET = 1
ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_VLAN = 0x8100
IPPROTO_UDP = 17


@dataclasses.dataclass(frozen=True)
class Element:
    """An information element this module decodes: its registry name and how its bytes read."""

    name: str
    kind: str
    """`unsigned`, `ipv4`, `ipv6` or `milliseconds` (dateTimeMilliseconds, read as an unsigned count)."""


ELEMENTS: dict[int, Element] = {
    1: Element("octetDeltaCount", "unsigned"),
    2: Element("packetDeltaCount", "unsigned"),
    4: Element("protocolIdentifier", "unsigned"),
    7: Element("sourceTransportPort", "unsigned"),
    8: Element("sourceIPv4Address", "ipv4"),
    11: Element("destinationTransportPort", "unsigned"),
    12: Element("destinationIPv4Address", "ipv4"),
    16: Element("bgpSourceAsNumber", "unsigned"),
    17: Element("bgpDestinationAsNumber", "unsigned"),
    27: Element("sourceIPv6Address", "ipv6"),
    28: Element("destinationIPv6Address", "ipv6"),
    52: Element("minimumTTL", "unsigned"),
    53: Element("maximumTTL", "unsigned"),
    150: Element("flowStartSeconds", "unsigned"),
    152: Element("flowStartMilliseconds", "milliseconds"),
    225: Element("postNATSourceIPv4Address", "ipv4"),
    226: Element("postNATDestinationIPv4Address", "ipv4"),
    227: Element("postNAPTSourceTransportPort", "unsigned"),
    228: Element("postNAPTDestinationTransportPort", "unsigned"),
    239: Element("biflowDirection", "unsigned"),
    281: Element("postNATSourceIPv6Address", "ipv6"),
    282: Element("postNATDestinationIPv6Address", "ipv6"),
}
"""The IANA IPFIX information elements the TC-3 normalization reads, by element id."""

REVERSIBLE = frozenset({1, 2})
"""Elements whose RFC 5103 reverse is decoded too: the counters, which are what a biflow's other direction is."""

_IDS_BY_NAME = {element.name: element_id for (element_id, element) in ELEMENTS.items()}


def reverse_name(name: str) -> str:
    """The RFC 5103 name of an element's reverse: `reverseOctetDeltaCount` for `octetDeltaCount`."""
    return "reverse" + name[0].upper() + name[1:]


@dataclasses.dataclass(frozen=True)
class Field:
    """One field specifier of a template: element, length, and enterprise number where there is one."""

    element_id: int
    length: int
    enterprise: typing.Optional[int] = None


@dataclasses.dataclass
class Capture:
    """What a capture held: the decoded records, and what could not be decoded and why."""

    records: list
    messages: int = 0
    skipped_sets: int = 0
    """Data sets whose template had not been announced by that exporter for that domain, or was withdrawn or
    refused."""

    ignored_packets: int = 0
    """Frames that were not IPv4 UDP to the collector's port."""

    malformed: int = 0
    """Datagrams to the collector's port that were not an IPFIX message, whose sets ran past their own bytes, or
    that announced a template of more than `MAX_TEMPLATE_FIELDS` fields. Each costs itself: anyone who can reach
    the port can send one, and the capture's other records are still read."""

    notes: list = dataclasses.field(default_factory=list)
    """Why datagrams were counted as `malformed`, in words: the first `MAX_NOTES` different reasons."""


def _value(element: Element, data: bytes) -> typing.Any:
    if (element.kind == "ipv4"):
        return str(ipaddress.IPv4Address(data))

    if (element.kind == "ipv6"):
        return str(ipaddress.IPv6Address(data))

    # Reduced-size encoding (RFC 7011 section 6.2) shortens an unsigned field; big-endian reads it either way.
    return int.from_bytes(data, "big")


MAX_TEMPLATE_FIELDS = 1000
"""
The most fields a template may have. One datagram can announce a template of sixteen thousand fields, and a record
was read field by field, so every record cost sixteen thousand steps: a capture of 68 KB took 12.7 seconds to read,
and with a full data set it would have taken minutes. The templates exporters send have tens of fields. One with more
than this is refused: its datagram is counted as malformed, no data set is read with it, and the rest of the capture
is read.

The limit alone does not bound the time: a thousand fields of no length are inside it, and read field by field they
made one octet of data cost a thousand steps. What bounds it is `_Layout`, by which a record costs the octets it
takes.
"""

MAX_NOTES = 10
"""The most reasons `Capture.notes` holds: each is written from a datagram anyone could have sent."""


class _TemplateRefused(ValueError):
    """A template that is not read with. `template_id` is the id its exporter announced it under."""

    def __init__(self, template_id: int, reason: str):
        super().__init__(reason)
        self.template_id = template_id


def _parse_template_set(body: bytes) -> list[tuple[int, list[Field]]]:
    """
    The templates of one template set. A template with no fields is a withdrawal (RFC 7011 section 8.1).

    Raises
    ------
    ValueError
        If a template claims more field specifiers than the set has bytes for, or more than `MAX_TEMPLATE_FIELDS`.
    """
    templates = []
    offset = 0

    while (offset + 4 <= len(body)):
        (template_id, count) = struct.unpack_from("!HH", body, offset)
        offset += 4

        if (template_id < 256):
            # The rest of the set is padding.
            break

        if (count > MAX_TEMPLATE_FIELDS):
            raise _TemplateRefused(
                template_id,
                f"IPFIX template {template_id} has {count} fields; at most {MAX_TEMPLATE_FIELDS} are read, so the "
                "template is refused")

        fields = []

        for _ in range(count):
            # The count is the exporter's word, and the set's length is what was received.
            if (offset + 4 > len(body)):
                raise ValueError(
                    f"IPFIX template {template_id} claims {count} fields and the set ends at {len(fields)}")

            (raw_id, length) = struct.unpack_from("!HH", body, offset)
            offset += 4
            enterprise = None

            if (raw_id & 0x8000):
                if (offset + 4 > len(body)):
                    raise ValueError(f"IPFIX template {template_id} ends inside an enterprise number")

                (enterprise, ) = struct.unpack_from("!I", body, offset)
                offset += 4

            fields.append(Field(raw_id & 0x7FFF, length, enterprise))

        templates.append((template_id, fields))

    return templates


def _decoded(field: Field) -> typing.Optional[tuple[str, Element]]:
    """The name a field's value is recorded under and how its octets read, or `None` for one that is not decoded."""
    if (field.enterprise is None and field.element_id in ELEMENTS):
        return (ELEMENTS[field.element_id].name, ELEMENTS[field.element_id])

    if (field.enterprise == REVERSE_PEN and field.element_id in REVERSIBLE):
        return (reverse_name(ELEMENTS[field.element_id].name), ELEMENTS[field.element_id])

    return None


@dataclasses.dataclass(frozen=True)
class _Layout:
    """
    How a record of one template is read, worked out once from its fields.

    A field of no length takes no octets, so it reads the same in every record, and only the fields that take
    octets are read with each one. A record then costs the octets it takes and not the fields its template has,
    and a capture costs its bytes: read field by field, a template of a thousand fields of which one took an octet
    made a 64 KB data set cost sixty-five million steps, inside `MAX_TEMPLATE_FIELDS`.
    """

    shortest: int
    """The fewest octets a record can take: a variable-length field takes one, for its length."""

    taking: tuple
    """`(length, name, element)` of each field that takes octets, in order; no name for one that is not decoded."""

    blank: dict
    """A record before its octets are read: every name it will have, in the order the template first gives them.
    A name whose last field has no length holds what that reads to; the others hold `None` until they are read."""

    settled: dict
    """The names of `blank` with a value that a field with octets gives too, earlier in the template: the last
    field of a name is the one a record keeps, so these are written again when the record has been read."""

    unreadable: typing.Optional[str] = None
    """Why no record of the template can be read: an address field of no length."""


def _layout(fields: typing.Sequence[Field]) -> _Layout:
    """
    How a record of these fields is read. What it gives is what reading every field in turn gives, each value
    written over an earlier one of its name; it only does not do so again for every record.
    """
    decoded = [_decoded(field) for field in fields]
    last = {named[0]: index for (index, named) in enumerate(decoded) if named is not None}
    shortest = 0
    taking = []
    blank = {}
    settled = {}
    unreadable = None

    for (index, field) in enumerate(fields):
        named = decoded[index]
        (name, element) = named if named is not None else (None, None)

        if (name is not None):
            blank.setdefault(name, None)

        if (field.length != 0):
            shortest += 1 if field.length == VARIABLE_LENGTH else field.length
            taking.append((field.length, name, element))
        elif (name is not None):
            try:
                value = _value(element, b"")
            except ValueError:
                unreadable = unreadable or f"IPFIX field {name} has no length in its template, and an address has one"
                continue

            if (last[name] == index):
                blank[name] = value

    for (_, name, _) in taking:
        if (blank.get(name) is not None):
            settled[name] = blank[name]

    return _Layout(shortest, tuple(taking), blank, settled, unreadable)


class _Template(list):
    """
    A template as it is kept between messages: its fields, which is all that is stored for a caller to see, and how
    a record of them is read. That is worked out here, when the template is announced, and not with every data set
    read with it: a set can be one octet long, and a message of thirteen thousand of them under a template of a
    thousand fields cost thirteen million steps.
    """

    def __init__(self, fields: typing.Iterable[Field]):
        super().__init__(fields)
        self.layout = _layout(self)


def _parse_data_set(body: bytes, fields: list[Field]) -> list[dict]:
    """
    The records of one data set, read with its template.

    What is left after the last record is padding, which RFC 7011 section 3.3 allows a set to end with and
    requires to be shorter than any record of the set: when fewer octets remain than the shortest record the
    template can describe, they are not read as one. That holds for a template with a variable-length field as
    for one without, whose records are all of one length.

    Raises
    ------
    ValueError
        If a record runs past the end of the set, or an address field is not the length of an address.
    """
    layout = fields.layout if isinstance(fields, _Template) else _layout(fields)
    records = []
    offset = 0
    shortest = layout.shortest

    # A template whose records are no bytes long describes nothing to read, and reading it would never move on:
    # the set's bytes are padding to it.
    if (shortest == 0):
        return records

    while (len(body) - offset >= shortest):
        if (layout.unreadable is not None):
            raise ValueError(layout.unreadable)

        record = dict(layout.blank)
        start = offset

        for (length, name, element) in layout.taking:
            if (length == VARIABLE_LENGTH):
                if (offset + 1 > len(body)):
                    raise ValueError("an IPFIX record ends before the length of a variable-length field")

                length = body[offset]
                offset += 1

                if (length == 255):
                    if (offset + 2 > len(body)):
                        raise ValueError("an IPFIX record ends inside the length of a variable-length field")

                    (length, ) = struct.unpack_from("!H", body, offset)
                    offset += 2

            if (offset + length > len(body)):
                raise ValueError("an IPFIX record runs past the end of its set")

            if (name is not None):
                record[name] = _value(element, body[offset:offset + length])

            offset += length

        if (offset == start):
            # Nothing was read, so nothing more will be.
            break

        if (layout.settled):
            record.update(layout.settled)

        records.append(record)

    return records


def decode_message(message: bytes,
                   exporter_address: str,
                   templates: dict,
                   received_ns: int = None,
                   capture: Capture = None) -> list[dict]:
    """
    The data records of one IPFIX message.

    Parameters
    ----------
    message : bytes
        One message, header included.
    exporter_address : str
        Where it came from; templates are scoped to it.
    templates : dict
        The templates seen so far, updated in place with any this message announces.
    received_ns : int, optional
        When the collector received it, in ns since the Unix epoch.
    capture : `Capture`, optional
        Where to count a data set skipped for want of its template.

    Returns
    -------
    list of dict
        One dict per data record.

    Raises
    ------
    ValueError
        If the message is not IPFIX version 10, its length disagrees with its header, or a set in it runs past its
        own bytes. `templates` keeps what the sets before the bad one announced, and no record of the message is
        returned. A template refused for having more than `MAX_TEMPLATE_FIELDS` fields is not kept either, and
        nor is the one its id named before.
    """
    if (len(message) < 16):
        raise ValueError(f"an IPFIX message header is 16 bytes, received {len(message)}")

    (version, length, export_time, _, domain) = struct.unpack_from("!HHIII", message, 0)

    if (version != IPFIX_VERSION):
        raise ValueError(f"not an IPFIX message: version {version}")

    if (length != len(message)):
        raise ValueError(f"IPFIX message length {length} disagrees with the {len(message)} bytes received")

    records = []
    offset = 16

    while (offset + 4 <= length):
        (set_id, set_length) = struct.unpack_from("!HH", message, offset)

        if (set_length < 4):
            raise ValueError(f"IPFIX set length {set_length} is shorter than its own header")

        body = message[offset + 4:offset + set_length]
        offset += set_length

        if (set_id == TEMPLATE_SET_ID):
            try:
                announced = _parse_template_set(body)
            except _TemplateRefused as refused:
                # The exporter has said what the id means now, and that is not read. What the id meant before is
                # no longer what its data sets are written in, so they are skipped and counted until the id is
                # announced again, not read with a template that has been replaced.
                templates.pop((exporter_address, domain, refused.template_id), None)

                raise ValueError(str(refused)) from refused

            for (template_id, fields) in announced:
                if (fields):
                    templates[(exporter_address, domain, template_id)] = _Template(fields)
                else:
                    # A withdrawal: the exporter has stopped using the template, and a data set that still
                    # names it is skipped and counted like any other whose template is not known.
                    templates.pop((exporter_address, domain, template_id), None)
        elif (set_id == OPTIONS_TEMPLATE_SET_ID):
            # Options describe the exporter rather than flows; nothing the normalization reads.
            continue
        elif (set_id >= 256):
            fields = templates.get((exporter_address, domain, set_id))

            if (not fields):
                if (capture is not None):
                    capture.skipped_sets += 1

                continue

            for record in _parse_data_set(body, fields):
                record["exporter_address"] = exporter_address
                record["observation_domain_id"] = domain
                record["export_time"] = export_time
                record["received_ns"] = received_ns
                records.append(record)

    return records


def _udp_payload(frame: bytes, port: int) -> typing.Optional[tuple[str, bytes]]:
    if (len(frame) < 14):
        return None

    ethertype = struct.unpack_from("!H", frame, 12)[0]
    offset = 14

    if (ethertype == ETHERTYPE_VLAN and len(frame) >= 18):
        ethertype = struct.unpack_from("!H", frame, 16)[0]
        offset = 18

    if (ethertype != ETHERTYPE_IPV4 or len(frame) < offset + 20):
        return None

    header_length = (frame[offset] & 0x0F) * 4
    (total_length, ) = struct.unpack_from("!H", frame, offset + 2)

    if (frame[offset + 9] != IPPROTO_UDP):
        return None

    source = str(ipaddress.IPv4Address(frame[offset + 12:offset + 16]))
    udp = offset + header_length

    # A header length of the sender's choosing, or a capture that kept less of the frame than it had.
    if (header_length < 20 or len(frame) < udp + 8):
        return None

    (destination_port, udp_length) = struct.unpack_from("!2xHH", frame, udp)

    if (destination_port != port):
        return None

    end = min(udp + udp_length, offset + total_length, len(frame))

    return (source, frame[udp + 8:end])


def read_frames(path: str) -> typing.Iterator[tuple[int, bytes]]:
    """
    Every frame in a classic libpcap capture of Ethernet frames, with its capture time in nanoseconds.

    Parameters
    ----------
    path : str
        A classic libpcap file (microsecond or nanosecond timestamps) of Ethernet frames.

    Raises
    ------
    ValueError
        If the file is not a libpcap capture of Ethernet frames.
    """
    with open(path, "rb") as handle:
        data = handle.read()

    if (len(data) < 24):
        raise ValueError(f"{path} is too short to be a pcap file")

    for (endian, scale) in (("<", 1000), (">", 1000), ("<", 1), (">", 1)):
        magic = struct.unpack_from(endian + "I", data, 0)[0]

        if (magic == (PCAP_MAGIC if scale == 1000 else PCAP_MAGIC_NANOSECOND)):
            break
    else:
        raise ValueError(f"{path} is not a libpcap file (pcapng is not read here; convert it with editcap -F pcap)")

    linktype = struct.unpack_from(endian + "I", data, 20)[0]

    if (linktype != LINKTYPE_ETHERNET):
        raise ValueError(f"{path} has link type {linktype}; only Ethernet captures are read")

    offset = 24

    while (offset + 16 <= len(data)):
        (seconds, fraction, included, _) = struct.unpack_from(endian + "IIII", data, offset)
        frame = data[offset + 16:offset + 16 + included]
        offset += 16 + included

        yield (seconds * 1_000_000_000 + fraction * scale, frame)


def read_pcap(path: str, port: int = IPFIX_PORT) -> Capture:
    """
    Every data record in a capture of IPFIX over UDP, in the order received.

    Parameters
    ----------
    path : str
        A classic libpcap file (microsecond or nanosecond timestamps) of Ethernet frames.
    port : int, default = 4739
        The UDP port the collector listens on.

    Returns
    -------
    `Capture`
        The records and what was skipped.

    Raises
    ------
    ValueError
        If the file is not a libpcap capture of Ethernet frames.
    """
    capture = Capture(records=[])
    templates: dict = {}

    for (received_ns, frame) in read_frames(path):
        payload = _udp_payload(frame, port)

        if (payload is None):
            capture.ignored_packets += 1
            continue

        (exporter, message) = payload

        # One datagram nobody can read costs that datagram. The port takes what anyone sends it, so the first
        # thing on it that is not IPFIX must not be the last thing read.
        try:
            records = decode_message(message, exporter, templates, received_ns, capture)
        except (ValueError, struct.error, IndexError) as error:
            capture.malformed += 1
            note = f"{type(error).__name__}: {str(error)[:200]}"

            if (note not in capture.notes and len(capture.notes) < MAX_NOTES):
                capture.notes.append(note)

            continue

        capture.messages += 1
        capture.records.extend(records)

    return capture


def template_for(names: typing.Sequence[str]) -> list[Field]:
    """
    Field specifiers for a template carrying the named elements, reverse ones included, at their natural lengths.

    Parameters
    ----------
    names : sequence of str
        Element names from `ELEMENTS`, or their `reverse` forms.

    Returns
    -------
    list of `Field`
        The specifiers, in order.
    """
    lengths = {"unsigned": 8, "ipv4": 4, "ipv6": 16, "milliseconds": 8}
    narrow = {
        "protocolIdentifier": 1,
        "minimumTTL": 1,
        "maximumTTL": 1,
        "sourceTransportPort": 2,
        "destinationTransportPort": 2,
        "bgpSourceAsNumber": 4,
        "bgpDestinationAsNumber": 4,
        "flowStartSeconds": 4,
        "postNAPTSourceTransportPort": 2,
        "postNAPTDestinationTransportPort": 2,
        "biflowDirection": 1
    }
    fields = []

    for name in names:
        enterprise = None
        forward = name

        if (name.startswith("reverse")):
            forward = name[len("reverse")].lower() + name[len("reverse") + 1:]
            enterprise = REVERSE_PEN

        element_id = _IDS_BY_NAME[forward]
        element = ELEMENTS[element_id]
        fields.append(Field(element_id, narrow.get(forward, lengths[element.kind]), enterprise))

    return fields


def _encode_value(field: Field, value: typing.Any) -> bytes:
    element = ELEMENTS[field.element_id]

    if (element.kind == "ipv4"):
        return ipaddress.IPv4Address(value).packed

    if (element.kind == "ipv6"):
        return ipaddress.IPv6Address(value).packed

    return int(value).to_bytes(field.length, "big")


def encode_message(domain: int,
                   export_time: int,
                   sequence: int,
                   template_id: int,
                   fields: list[Field],
                   records: list[dict],
                   announce: bool) -> bytes:
    """
    One IPFIX message: the template set when `announce`, then a data set of `records` in `fields` order.

    Parameters
    ----------
    domain : int
        The observation domain.
    export_time : int
        Seconds since the Unix epoch.
    sequence : int
        Data records sent in this domain before this message.
    template_id : int
        At least 256.
    fields : list of `Field`
        From `template_for`.
    records : list of dict
        Keyed by element name, reverse names for reverse fields.
    announce : bool
        Send the template set first.

    Returns
    -------
    bytes
        The message.
    """
    sets = b""

    if (announce):
        specifiers = b"".join(
            struct.pack("!HH", field.element_id | (0x8000 if field.enterprise is not None else 0), field.length) +
            (struct.pack("!I", field.enterprise) if field.enterprise is not None else b"") for field in fields)
        template = struct.pack("!HH", template_id, len(fields)) + specifiers
        sets += struct.pack("!HH", TEMPLATE_SET_ID, 4 + len(template)) + template

    data = b""

    for record in records:
        for field in fields:
            name = ELEMENTS[field.element_id].name
            data += _encode_value(field, record[reverse_name(name) if field.enterprise is not None else name])

    sets += struct.pack("!HH", template_id, 4 + len(data)) + data

    return struct.pack("!HHIII", IPFIX_VERSION, 16 + len(sets), export_time, sequence, domain) + sets


def _checksum(header: bytes) -> int:
    total = sum(struct.unpack(f"!{len(header) // 2}H", header))

    while (total >> 16):
        total = (total & 0xFFFF) + (total >> 16)

    return ~total & 0xFFFF


def write_frames(path: str, frames: typing.Iterable[tuple[int, bytes]]):
    """
    Write Ethernet frames to a classic libpcap file.

    Parameters
    ----------
    path : str
        Where to write.
    frames : iterable of (int, bytes)
        Capture time in ns (written to the microsecond) and the frame.
    """
    with open(path, "wb") as handle:
        handle.write(struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, 65535, LINKTYPE_ETHERNET))

        for (when_ns, frame) in frames:
            (seconds, remainder) = divmod(when_ns, 1_000_000_000)
            handle.write(struct.pack("<IIII", seconds, remainder // 1000, len(frame), len(frame)) + frame)


def _udp_frame(identifier: int, source: str, destination: str, port: int, payload: bytes) -> bytes:
    udp = struct.pack("!HHHH", 49152 + identifier % 16384, port, 8 + len(payload), 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s",
                     0x45,
                     0,
                     20 + len(udp),
                     identifier & 0xFFFF,
                     0,
                     64,
                     IPPROTO_UDP,
                     0,
                     ipaddress.IPv4Address(source).packed,
                     ipaddress.IPv4Address(destination).packed)
    ip = ip[:10] + struct.pack("!H", _checksum(ip)) + ip[12:]

    return b"\x02\x00\x00\x00\x00\x02" + b"\x02\x00\x00\x00\x00\x01" + struct.pack("!H", ETHERTYPE_IPV4) + ip + udp


def write_pcap(path: str, datagrams: typing.Iterable[tuple[int, str, str, bytes]], port: int = IPFIX_PORT):
    """
    Write UDP datagrams to a classic libpcap file as Ethernet frames.

    Parameters
    ----------
    path : str
        Where to write.
    datagrams : iterable of (int, str, str, bytes)
        Capture time in ns (written to the microsecond), source address, destination address, payload.
    port : int, default = 4739
        The destination port.
    """
    write_frames(path,
                 ((when_ns, _udp_frame(identifier, source, destination, port, payload))
                  for (identifier, (when_ns, source, destination, payload)) in enumerate(datagrams)))
