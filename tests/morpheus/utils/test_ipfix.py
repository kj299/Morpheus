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

import struct
import sys
import typing

import pytest

from morpheus.utils import ipfix

NAMES = ("flowStartMilliseconds",
         "sourceIPv4Address",
         "sourceTransportPort",
         "destinationIPv4Address",
         "destinationTransportPort",
         "protocolIdentifier",
         "minimumTTL",
         "octetDeltaCount",
         "reverseOctetDeltaCount",
         "bgpDestinationAsNumber")


def _record(index: int) -> dict:
    return {
        "flowStartMilliseconds": 1_000 * index,
        "sourceIPv4Address": f"10.0.0.{index}",
        "sourceTransportPort": 49152 + index,
        "destinationIPv4Address": "10.0.1.1",
        "destinationTransportPort": 443,
        "protocolIdentifier": 6,
        "minimumTTL": 64,
        "octetDeltaCount": 100 * index,
        "reverseOctetDeltaCount": 2**40 + index,
        "bgpDestinationAsNumber": 64500,
    }


def test_a_capture_reads_back_what_was_written(tmp_path):
    fields = ipfix.template_for(NAMES)
    datagrams = [
        (5 * 10**9 + 250_000,
         "192.0.2.11",
         "192.0.2.100",
         ipfix.encode_message(256, 5, 0, 256, fields, [_record(1), _record(2)], announce=True)),
        (6 * 10**9, "192.0.2.11", "192.0.2.100", ipfix.encode_message(256, 6, 2, 256, fields, [_record(3)], False)),
    ]
    path = str(tmp_path / "flows.pcap")
    ipfix.write_pcap(path, datagrams)

    capture = ipfix.read_pcap(path)

    assert capture.messages == 2
    assert capture.skipped_sets == 0
    assert [{name: record[name] for name in NAMES} for record in capture.records] == [_record(i) for i in (1, 2, 3)]
    assert [record["received_ns"] for record in capture.records] == [5 * 10**9 + 250_000] * 2 + [6 * 10**9]
    assert {(record["exporter_address"], record["observation_domain_id"])
            for record in capture.records} == {("192.0.2.11", 256)}
    # The reverse counter is RFC 5103's, enterprise 29305, and a 64-bit value survives.
    assert [field.enterprise for field in fields if field.element_id == 1] == [None, ipfix.REVERSE_PEN]


def test_a_data_set_before_its_template_is_skipped_and_counted(tmp_path):
    fields = ipfix.template_for(NAMES)
    path = str(tmp_path / "flows.pcap")
    ipfix.write_pcap(
        path,
        [
            (10**9, "192.0.2.11", "192.0.2.100", ipfix.encode_message(256, 1, 0, 256, fields, [_record(1)], False)),
            (2 * 10**9, "192.0.2.11", "192.0.2.100", ipfix.encode_message(256, 2, 1, 256, fields, [_record(2)], True)),
        ])

    capture = ipfix.read_pcap(path)

    assert capture.skipped_sets == 1
    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.2"]


def test_templates_are_scoped_to_their_exporter_and_domain():
    fields = ipfix.template_for(NAMES)
    templates: dict = {}
    ipfix.decode_message(ipfix.encode_message(256, 1, 0, 256, fields, [_record(1)], True), "192.0.2.11", templates)

    other_domain = ipfix.encode_message(512, 1, 0, 256, fields, [_record(2)], False)
    other_exporter = ipfix.encode_message(256, 1, 0, 256, fields, [_record(3)], False)
    capture = ipfix.Capture(records=[])

    assert not ipfix.decode_message(other_domain, "192.0.2.11", templates, capture=capture)
    assert not ipfix.decode_message(other_exporter, "192.0.2.12", templates, capture=capture)
    assert capture.skipped_sets == 2


def test_an_element_nobody_reads_is_skipped_by_its_length_variable_ones_included():
    # A template with an unknown fixed element (id 300, 4 bytes), a variable-length one (id 82, interfaceName) and
    # then a known one: the known one must still decode.
    template = struct.pack("!HH", 256, 3) + struct.pack("!HH", 300, 4) + struct.pack("!HH", 82, 65535) + struct.pack(
        "!HH", 8, 4)
    data = b"\x00\x00\x00\x07" + bytes([5]) + b"eth0/" + bytes([10, 0, 0, 9])
    sets = struct.pack("!HH", 2, 4 + len(template)) + template + struct.pack("!HH", 256, 4 + len(data)) + data
    message = struct.pack("!HHIII", 10, 16 + len(sets), 1, 0, 1) + sets

    records = ipfix.decode_message(message, "192.0.2.11", {})

    assert len(records) == 1
    record = records[0]

    assert record["sourceIPv4Address"] == "10.0.0.9"
    assert "interfaceName" not in record


def test_a_message_that_is_not_ipfix_is_refused():
    fields = ipfix.template_for(NAMES)
    message = bytearray(ipfix.encode_message(256, 1, 0, 256, fields, [_record(1)], True))
    message[1] = 9

    with pytest.raises(ValueError, match="version 9"):
        ipfix.decode_message(bytes(message), "192.0.2.11", {})

    with pytest.raises(ValueError, match="disagrees"):
        ipfix.decode_message(ipfix.encode_message(256, 1, 0, 256, fields, [_record(1)], True)[:-1], "x", {})


def test_a_file_that_is_not_a_pcap_is_refused(tmp_path):
    path = tmp_path / "not.pcap"
    path.write_bytes(b"\x0a\x0d\x0d\x0a" + b"\x00" * 40)

    with pytest.raises(ValueError, match="pcapng"):
        ipfix.read_pcap(str(path))


def test_traffic_to_another_port_is_ignored(tmp_path):
    fields = ipfix.template_for(NAMES)
    path = str(tmp_path / "flows.pcap")
    ipfix.write_pcap(
        path, [(10**9, "192.0.2.11", "192.0.2.100", ipfix.encode_message(256, 1, 0, 256, fields, [_record(1)], True))],
        port=2055)

    capture = ipfix.read_pcap(path)

    assert (capture.records, capture.ignored_packets) == ([], 1)
    assert len(ipfix.read_pcap(path, port=2055).records) == 1


def _message(*sets: tuple, domain: int = 256) -> bytes:
    """One IPFIX message of the given `(set id, body)` sets, with a header that states its true length."""
    body = b"".join(struct.pack("!HH", set_id, 4 + len(content)) + content for (set_id, content) in sets)

    return struct.pack("!HHIII", 10, 16 + len(body), 5, 0, domain) + body


def _capture_of(tmp_path, middle: list) -> ipfix.Capture:
    """A capture of one good message, the given datagrams, and a second good message, from one exporter."""
    fields = ipfix.template_for(NAMES)
    datagrams = [
        ipfix.encode_message(256, 5, 0, 256, fields, [_record(1)], True),
        *middle,
        ipfix.encode_message(256, 6, 1, 256, fields, [_record(2)], True)
    ]
    path = str(tmp_path / "flows.pcap")
    ipfix.write_pcap(path,
                     [(index * 10**9, "192.0.2.11", "192.0.2.100", datagram)
                      for (index, datagram) in enumerate(datagrams, start=1)])

    return ipfix.read_pcap(path)


@pytest.mark.parametrize(
    "datagram",
    [
        # Not IPFIX at all: a NetFlow v9 header, or anything else sent to the port.
        b"\x00\x09" + b"A" * 30,  # Shorter than a message header.
        b"\x00\x0a\x00",
        # A template that claims a hundred fields and carries one.
        _message((2, struct.pack("!HH", 300, 100) + struct.pack("!HH", 8, 4))),
        # A template cut inside an enterprise number.
        _message((2, struct.pack("!HH", 300, 1) + struct.pack("!HH", 0x8001, 8) + b"\x00\x00")),
        # A set whose length is shorter than its own header.
        struct.pack("!HHIII", 10, 20, 5, 0, 256) + struct.pack("!HH", 256, 2),
    ],
    ids=["not_ipfix", "short_header", "template_claims_more_fields", "template_cut_short", "set_shorter_than_header"])
def test_a_datagram_that_cannot_be_read_costs_only_itself(tmp_path, datagram: bytes):
    """REGRESSION: `read_pcap` let `decode_message`'s error, or a `struct.error` from a template longer than its
    set, end the read, so one datagram to the collector's port lost every record of the capture. UDP takes what
    anyone sends it."""
    capture = _capture_of(tmp_path, [datagram])

    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.1", "10.0.0.2"]
    assert (capture.messages, capture.malformed) == (2, 1)


def test_a_record_that_runs_past_its_set_is_counted_and_not_indexed(tmp_path):
    """REGRESSION: a variable-length field's length byte was read at whatever offset the record had reached, past
    the end of the set (`IndexError`), and a length of 255 read two more bytes that were not there."""
    variable = _message((2, struct.pack("!HH", 301, 1) + struct.pack("!HH", 82, 65535)))
    capture = _capture_of(tmp_path, [variable, _message((301, b"\xff")), _message((301, b"\x05ab"))])

    assert len(capture.records) == 2 and capture.malformed == 2
    assert capture.messages == 3  # the template's own message is a good one


def test_a_withdrawn_template_reads_no_records_and_the_read_ends(tmp_path):
    """REGRESSION: a template with no fields (a withdrawal, RFC 7011 section 8.1) was kept as a template of no
    length, and a data set read with it appended an empty record for ever: the reader ran out of memory on two
    datagrams. So did a template whose fields are all zero bytes long."""
    withdrawal = _message((2, struct.pack("!HH", 256, 0)))
    data = _message((256, b"\x00" * 8))
    capture = _capture_of(tmp_path, [withdrawal, data])

    # The data set after the withdrawal has no template, as one before its template has none.
    assert capture.skipped_sets == 1 and capture.malformed == 0
    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.1", "10.0.0.2"]

    templates = {}
    ipfix.decode_message(_message((2, struct.pack("!HH", 256, 0))), "192.0.2.11", templates)
    assert templates == {}

    zero = _message((2, struct.pack("!HH", 302, 1) + struct.pack("!HH", 1, 0)), (302, b"\x00" * 4))
    empty_variable = _message((2, struct.pack("!HH", 303, 1) + struct.pack("!HH", 82, 65535)), (303, b"\x00" * 3))

    assert ipfix.decode_message(zero, "192.0.2.11", {}) == []
    # Three records of one empty variable-length field each: every one moves the read on by its length byte.
    assert len(ipfix.decode_message(empty_variable, "192.0.2.11", {})) == 3


def test_a_frame_cut_short_of_its_udp_header_is_ignored(tmp_path):
    """REGRESSION: the UDP header was unpacked before the frame was known to hold one, so any IPv4 frame in the
    capture whose IP header length ran past its bytes ended the read, whatever port it was for."""
    fields = ipfix.template_for(NAMES)
    good = ipfix.encode_message(256, 5, 0, 256, fields, [_record(1)], True)
    path = str(tmp_path / "flows.pcap")
    ipfix.write_pcap(path, [(10**9, "192.0.2.11", "192.0.2.100", good)])
    (_, frame) = next(ipfix.read_frames(path))
    # The same frame claiming a 60-byte IP header, then cut to 40 bytes; and one claiming a header of no length.
    long_header = bytes([*frame[:14], 0x4F, *frame[15:40]])
    no_header = bytes([*frame[:14], 0x40, *frame[15:]])
    ipfix.write_frames(path, [(10**9, long_header), (2 * 10**9, no_header), (3 * 10**9, frame)])

    capture = ipfix.read_pcap(path)

    assert (len(capture.records), capture.ignored_packets, capture.malformed) == (1, 2, 0)


def _template(template_id: int, *fields: tuple) -> bytes:
    """A template record of `(element id, length)` field specifiers, none with an enterprise number."""
    return struct.pack("!HH", template_id, len(fields)) + b"".join(struct.pack("!HH", *field) for field in fields)


PADDED = {
    # The fields of a template, the last of them octetDeltaCount, and the octets of a record that come before it.
    "variable_length_with_an_address": ([(96, 65535), (8, 4), (1, 8)], b"\x04http" + bytes([10, 0, 0, 9])),
    "variable_length": ([(96, 65535), (7, 2), (1, 8)], b"\x04http" + struct.pack("!H", 443)),
    "fixed_length": ([(8, 4), (1, 8)], bytes([10, 0, 0, 9])),
}


@pytest.mark.parametrize("padding", [1, 2, 3])
@pytest.mark.parametrize("shape", sorted(PADDED))
def test_padding_after_the_last_record_of_a_set_is_not_read_as_a_record(tmp_path, shape: str, padding: int):
    """REGRESSION: RFC 7011 section 3.3 lets a set end in padding shorter than any record of it, and exporters pad
    to four octets. With a variable-length field in the template the padding was read as one more record: that was
    a record made of padding, or an error where the template held an address, and once a record that ran past its
    set was refused it cost the padded set's whole message, three good records included."""
    (fields, before) = PADDED[shape]
    data = b"".join(before + struct.pack("!Q", 100 + index) for index in (1, 2, 3)) + bytes(padding)
    # The second data set is padding and nothing else, which is no record either.
    capture = _capture_of(tmp_path, [_message((2, _template(300, *fields)), (300, data), (300, bytes(padding)))])

    assert [record["octetDeltaCount"] for record in capture.records] == [100, 101, 102, 103, 200]
    assert (capture.messages, capture.malformed, capture.notes) == (3, 0, [])


@pytest.mark.parametrize("count", [1001, 16000])
def test_a_template_of_more_fields_than_are_read_costs_its_own_datagram(tmp_path, count: int):
    """REGRESSION: one datagram can announce a template of 16,000 fields, and every record read with it cost
    16,000 steps: a capture of 68 KB took 12.7 seconds to read. Such a template is refused, the data sets that name
    it are skipped and counted, and the messages around it are read."""
    template = _template(300, *[(1, 1)] * count)
    capture = _capture_of(tmp_path, [_message((2, template), (300, bytes(8))), _message((300, bytes(8)))])

    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.1", "10.0.0.2"]
    assert (capture.messages, capture.malformed, capture.skipped_sets) == (3, 1, 1)
    assert capture.notes == [
        f"ValueError: IPFIX template 300 has {count} fields; at most 1000 are read, so the template is refused"
    ]


def test_a_template_of_as_many_fields_as_are_read_is_read_with(tmp_path):
    """The limit is on what is refused: a template of exactly `MAX_TEMPLATE_FIELDS` fields decodes."""
    assert ipfix.MAX_TEMPLATE_FIELDS == 1000

    template = _template(300, *[(1, 1)] * 1000)
    capture = _capture_of(tmp_path, [_message((2, template), (300, b"\x07" * 2000))])

    assert [record["octetDeltaCount"] for record in capture.records] == [100, 7, 7, 200]
    assert (capture.messages, capture.malformed) == (3, 0)


def test_a_refused_template_ends_the_one_its_id_named_before(tmp_path):
    """An exporter that announces an id again has said its data sets are written another way. When what it
    announced is refused, they are not read with the template the id named before: they are skipped and counted
    until the id is announced again."""
    fields = ipfix.template_for(NAMES)
    refused = _message((2, _template(256, *[(1, 1)] * 1001)))
    data_only = ipfix.encode_message(256, 6, 1, 256, fields, [_record(3)], False)
    # `_capture_of` announces template 256 in its first message and again in its last.
    capture = _capture_of(tmp_path, [data_only, refused, data_only])

    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.1", "10.0.0.3", "10.0.0.2"]
    assert (capture.messages, capture.malformed, capture.skipped_sets) == (4, 1, 1)


def test_the_reasons_for_malformed_datagrams_are_kept_once_each_and_only_the_first_of_them(tmp_path):
    """`Capture.notes` says why datagrams were counted as malformed. Each reason is written from a datagram anyone
    could have sent, so a reason is kept once however often it recurs, and no more than `MAX_NOTES` are kept."""
    assert ipfix.MAX_NOTES == 10

    versions = list(range(20, 35))
    # Each of fifteen reasons twice running, so a reason kept twice would stand among the first ten.
    capture = _capture_of(tmp_path, [struct.pack("!H", version) + bytes(30) for version in versions for _ in "ab"])

    assert (capture.messages, capture.malformed) == (2, 30)
    assert capture.notes == [f"ValueError: not an IPFIX message: version {version}" for version in versions[:10]]


def _lines_run(call: typing.Callable) -> int:
    """
    How many lines of `morpheus.utils.ipfix` ran during `call`. It is what the reading cost, counted and not timed,
    so it is the same on a loaded machine as on an idle one.
    """
    count = 0
    source = ipfix.__file__

    def trace(frame, event, _):
        nonlocal count

        if (frame.f_code.co_filename != source):
            return None

        if (event == "line"):
            count += 1

        return trace

    previous = sys.gettrace()
    sys.settrace(trace)

    try:
        call()
    finally:
        sys.settrace(previous)

    return count


LINES_PER_OCTET = 50
"""
The most lines of the module that may run for each octet of a message. Reading a record of one octet runs about
twenty, whatever its template; before the fixes below, the same record ran eleven thousand under a template of a
thousand fields.
"""


@pytest.mark.parametrize(
    "taken,sets", [(1, [(300, b"\x07" * 120)]), (1, [(300, b"\x07")] * 120), (1, [(300, b"")] * 120),
                   (0, [(300, b"\x07")] * 120)],
    ids=["many_records_in_a_set", "many_sets_of_a_record", "many_empty_sets", "no_field_takes_an_octet"])
def test_reading_costs_the_octets_received_and_not_the_fields_of_the_template(taken: int, sets: list):
    """REGRESSION: the limit on a template's fields does not bound the time by itself. A thousand fields are
    inside it, 999 of them of no length, and each was read with every record: a 64 KB data set of one-octet
    records cost 65 million steps (13 seconds). Read once for each data set instead, they still cost a message of
    13,000 one-octet sets 13 million steps (3 seconds), and so did adding up the length of the template's records,
    which was done with every data set from the first. What a template's records need is worked out when it is
    announced, and a record costs the octets it takes."""
    announce = _message((2, _template(300, (1, taken), *[(2, 0)] * 999)))
    message = _message(*sets)
    templates: dict = {}
    records: list = []

    assert _lines_run(
        lambda: ipfix.decode_message(announce, "192.0.2.11", templates)) <= LINES_PER_OCTET * len(announce)
    assert _lines_run(lambda: records.extend(ipfix.decode_message(message, "192.0.2.11", templates, 9))
                      ) <= LINES_PER_OCTET * len(message)

    expected = sum(len(body) for (_, body) in sets) if taken else 0

    assert len(templates) == 1 and len(records) == expected
    assert all(
        record == {
            "octetDeltaCount": 7,
            "packetDeltaCount": 0,
            "exporter_address": "192.0.2.11",
            "observation_domain_id": 256,
            "export_time": 5,
            "received_ns": 9
        } for record in records)


def test_a_field_of_no_length_reads_as_it_does_when_every_field_is_read_in_turn():
    """Fields of no length are not read again with every record, and a record must not show it: its names stand
    in the order the template first gives them, and a name given twice keeps the value of its last field, whether
    that is the one with octets or the one without."""
    data = struct.pack("!HQ", 443, 9) * 2

    def read(*fields: tuple) -> list:
        return [
            list(record.items())[:-4]
            for record in ipfix.decode_message(_message((2, _template(300, *fields)), (300, data)), "192.0.2.11", {})
        ]

    # packetDeltaCount has no octets and is named first; an element nobody reads has none either.
    assert read((2, 0), (7, 2), (300, 0), (1, 8)) == [[("packetDeltaCount", 0), ("sourceTransportPort", 443),
                                                       ("octetDeltaCount", 9)]] * 2
    # octetDeltaCount twice: the field without octets is the last, so its value is the one kept.
    assert read((7, 2), (1, 8), (1, 0)) == [[("sourceTransportPort", 443), ("octetDeltaCount", 0)]] * 2
    # And the other way about, the field with octets is the last.
    assert read((1, 0), (7, 2), (1, 8)) == [[("octetDeltaCount", 9), ("sourceTransportPort", 443)]] * 2


def test_an_address_field_of_no_length_costs_the_data_sets_read_with_it(tmp_path):
    """An address cannot be read from no octets. A template that gives one no length raised from the address
    parser with every record; it is now found when the template is announced, and still costs each message that
    holds a record of it, and no other."""
    template = _message((2, _template(300, (8, 0), (1, 8))))
    capture = _capture_of(tmp_path, [template, _message((300, bytes(16))), _message((300, bytes(3)))])

    assert [record["sourceIPv4Address"] for record in capture.records] == ["10.0.0.1", "10.0.0.2"]
    # The template's own message is good, and so is the data set too short to hold a record.
    assert (capture.messages, capture.malformed) == (4, 1)
    assert capture.notes == [
        "ValueError: IPFIX field sourceIPv4Address has no length in its template, and an address has one"
    ]


def test_a_template_a_caller_supplies_is_read_with_and_one_announced_is_kept_as_its_fields():
    """`templates` is the caller's: a template put there as a plain list of fields is read with, and one this
    module stores is still equal to the list of its fields."""
    fields = ipfix.template_for(NAMES)
    templates = {("192.0.2.11", 256, 256): fields}
    records = ipfix.decode_message(ipfix.encode_message(256, 5, 0, 256, fields, [_record(1)], False),
                                   "192.0.2.11",
                                   templates)

    assert [{name: record[name] for name in NAMES} for record in records] == [_record(1)]

    ipfix.decode_message(ipfix.encode_message(256, 5, 0, 257, fields, [], True), "192.0.2.11", templates)

    assert templates[("192.0.2.11", 256, 257)] == fields
