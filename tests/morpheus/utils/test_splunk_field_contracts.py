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
"""
Every field the shipped searches read must be a field something writes.

A search that names a field nothing emits does not fail. It returns no rows, or returns rows with a blank column,
and a detection that fires on nothing looks exactly like a detection with nothing to find. Three defects in this
app were that shape, and one of them -- `lineage_id`, selected by all four detections and populated by no stage --
survived every other check in the repository because nothing here compared the two artifacts against each other.

There is no search head in this repository and there will not be one in CI, so this is the largest share of
search-head risk the repo can carry on its own: parse the searches, resolve each field they reference against
what the stages declare, what the lookups define, and what the search itself creates, and require anything left
over to be listed as knowingly unproduced with a reason.

The registry starts non-empty, which is the point. Naming the void is what makes it shrink deliberately rather
than by accident.
"""

import functools
import glob
import os
import re

import pytest

from morpheus.utils import siem_sourcetypes
from morpheus.utils import splunk_conf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
APP = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "TA-morpheus-lineage", "default")
SAVEDSEARCHES = os.path.join(APP, "savedsearches.conf")
TRANSFORMS = os.path.join(APP, "transforms.conf")
PROPS = os.path.join(APP, "props.conf")

# Splunk's own, plus the ones every search may lean on.
SPLUNK_INTRINSICS = {"_time", "_key", "_raw", "_indextime", "index", "sourcetype", "source", "host", "count"}

ADDINFO_FIELDS = {"info_min_time", "info_max_time", "info_sid", "info_search_time"}
"""What `addinfo` puts on every row: the range the search is run over, its identifier and when it ran."""

KNOWN_UNPRODUCED: dict = {}
"""Fields the searches read that nothing in this repository writes, each with the reason it is still referenced.

When this file was written it named two: `lineage_id`, selected by all four detections and computed by no stage,
and `binding_table`, the field the L2/L3 refresh search filters on and which `to_bucketed_records` emitted only
when a caller remembered to ask for it. Both are now produced. A third, `join_method`, appeared when the linter
learned to read an aggregate's argument: Chain assembly collected it into `methods`, and it is the name
LineageStampStage gives a parent-child edge's method, which no pipeline stamps. The attribution method every scored
event does carry is BindingResolverStage's `resolution_method`, so the search now reads that and the registry is
empty again.

An entry here is a claim that a gap is known and deliberate, and the tests below make it an uncomfortable one: it
must be read by some search, it must carry a real reason, and it must stop being registered the moment something
produces it."""


def searches() -> dict:
    """Every scheduled search in the app, by name."""
    parsed = splunk_conf.read(SAVEDSEARCHES)

    return {name: parsed[name]["search"] for name in parsed.sections() if parsed.has_option(name, "search")}


LIVENESS = os.path.join(REPO_ROOT, "tests", "morpheus", "determinism")
"""Where the stage parameter liveness registry lives: one scenario, with constructor arguments, per fork stage."""


@functools.lru_cache(maxsize=1)
def stage_columns() -> frozenset:
    """
    Every column the fork's stages declare they write, read from the stages themselves.

    The stages are the ones the liveness registry constructs, each with the arguments its scenario gives it. That
    registry is held total by its own test, which scans the stage directories, so a stage that arrives is read here
    without being added to a second list. A column a stage writes only because of how it was configured -- the
    value columns of the binding table a resolver was handed -- is whatever the registry's scenario configures.
    """
    import sys  # pylint: disable=import-outside-toplevel

    # Imported here so this module stays importable without a Morpheus runtime for the parsing tests above.
    sys.path.insert(0, LIVENESS)

    try:
        import test_stage_parameter_liveness as liveness  # pylint: disable=import-outside-toplevel,import-error
    finally:
        sys.path.remove(LIVENESS)

    config = liveness._config()  # pylint: disable=protected-access
    columns = set()

    for scenario in liveness.REGISTRY.values():
        columns.update(scenario.stage(config, **scenario.base).get_needed_columns())

    # The health and edge stages replace their payload rather than adding columns to it, so they declare none; the
    # record each writes in their place is its contract.
    from morpheus.stages.lineage.edge_emit_stage import EDGE_COLUMNS  # pylint: disable=import-outside-toplevel
    from morpheus.stages.lineage.pipeline_health_stage import HEALTH_COLUMNS  # pylint: disable=import-outside-toplevel

    return frozenset(columns | set(HEALTH_COLUMNS) | set(EDGE_COLUMNS))


def lookup_fields() -> set:
    """Every field the KV Store lookups define, from transforms.conf's own `fields_list`."""
    parsed = splunk_conf.read(TRANSFORMS)
    fields = set()

    for name in parsed.sections():
        if (parsed.has_option(name, "fields_list")):
            fields.update(part.strip() for part in parsed[name]["fields_list"].split(","))

    return {field for field in fields if field}


def created_in(search: str) -> set:
    """Fields the search itself brings into existence, so they need no producer upstream."""
    created = set()

    for clause in re.findall(r"\|\s*eval\s+(.*?)(?=\||$)", search):
        created.update(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=", clause))

    # `stats max(x) AS peak` and `values(y) as ys` -- Splunk accepts either case.
    created.update(re.findall(r"\bas\s+([A-Za-z_][A-Za-z0-9_]*)", search, flags=re.IGNORECASE))

    # `lookup <table> <match fields> OUTPUT a b` defines a and b for the rest of the pipeline.
    for clause in re.findall(r"\bOUTPUT(?:NEW)?\s+([^|]*)", search, flags=re.IGNORECASE):
        created.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", clause))

    if (re.search(r"\|\s*addinfo\b", search)):
        created.update(ADDINFO_FIELDS)

    return created


def _identifiers(expression: str) -> set:
    """Bare identifiers in an expression, with string literals removed so their contents are not read as fields."""
    without_strings = re.sub(r"\"[^\"]*\"|'[^']*'", " ", expression)

    # A function call is not a field reference; `floor(` and `now(` name operations, not columns.
    without_calls = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", " ", without_strings)

    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", without_calls))


def _parenthesised(text: str) -> list:
    """The contents of each top-level parenthesised group, so `max(eval(if(a, b, c)))` yields its whole argument."""
    (groups, depth, start) = ([], 0, 0)

    for (position, character) in enumerate(text):
        if (character == "("):
            if (depth == 0):
                start = position + 1

            depth += 1
        elif (character == ")" and depth > 0):
            depth -= 1

            if (depth == 0):
                groups.append(text[start:position])

    return groups


FILLNULL = re.compile(r"\|\s*fillnull\b(?:\s+value\s*=\s*(?:\"[^\"]*\"|\S+))?([^|]*)")
"""A `fillnull` command, its group the fields it fills."""


def referenced_in(search: str) -> set:
    """Fields the search reads: filter terms, table and dedup lists, and where expressions."""
    referenced = set()

    # `fillnull value="unknown" exporter_id` reads the field and not its option, which every rule below would take
    # for a filter on a field named `value`.
    for clause in FILLNULL.findall(search):
        referenced.update(_identifiers(clause))

    search = FILLNULL.sub(" ", search)

    # `field=value`, the shape of every filter term.
    referenced.update(re.findall(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\s*=", search))

    # `field>=20`, `field<0.2`, `field!=x`: a threshold is a filter term too. Missing these was a blind spot, and
    # the worst kind -- a threshold on a field nothing emits compares a null with a number and drops every row.
    referenced.update(re.findall(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\s*(?:[<>]=?|!=)", search))

    # An aggregate's argument is read as surely as a filter's: `max(flow_data_len) AS transferred` reads
    # flow_data_len, and naming a column nothing writes there yields a null aggregate rather than an error.
    for clause in re.findall(r"\|\s*(?:stats|eventstats|streamstats|tstats|chart|timechart)\s+([^|\]]*)", search):
        for argument in _parenthesised(clause):
            referenced.update(_identifiers(argument))

    for clause in re.findall(r"\|\s*(?:table|dedup|fields)\s+([^|]*)", search):
        referenced.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", clause))

    for clause in re.findall(r"\|\s*where\s+([^|]*)", search):
        referenced.update(_identifiers(clause))

    # An eval's right-hand side reads fields too, and missing it was this linter's own blind spot: a search could
    # compute a value from a field nothing emits and every check here would still pass.
    for clause in re.findall(r"\|\s*eval\s+([^|]*)", search):
        assigned = set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=", clause))
        referenced.update(_identifiers(re.sub(r"[A-Za-z_][A-Za-z0-9_]*\s*=", " ", clause)) - assigned)

    for clause in re.findall(r"\bby\s+([^|]*)", search):
        referenced.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", clause))

    return referenced


# SPL keywords and operators the regexes above cannot tell from field names.
SPL_WORDS = {
    "search",
    "eval",
    "where",
    "table",
    "dedup",
    "keepempty",
    "makemv",
    "delim",
    "stats",
    "fields",
    "lookup",
    "outputlookup",
    "inputlookup",
    "by",
    "as",
    "OUTPUT",
    "output",
    "OUTPUTNEW",
    "append",
    "AND",
    "OR",
    "NOT",
    "and",
    "or",
    "not",
    "in",
    "if",
    "case",
    "null",
    "true",
    "false",
    "values",
    "count",
    "dc",
    "min",
    "max",
    "sum",
    "avg",
    "latest",
    "earliest",
    "eventstats",
    "streamstats",
    "sort",
    "head",
    "rename",
    "collect",
    "tstats",
    "makeresults",
    "coalesce",
    "mvindex",
    "split",
    "tonumber",
    "tostring",
    "round",
    "now",
    "relative_time",
    "strftime",
    "strptime",
    "like",
    "match",
    "isnotnull",
    "isnull",
    "nullif",
    "spath",
    "mvexpand",
    "bin",
    "span",
    # `streamstats current=f` excludes the current row from the running figures, which is how R-P-L3-005 reads
    # each window against the two before it rather than against itself. An argument to the command, not a field.
    "current",
    # `streamstats window=1` carries exactly the previous row forward, which is how R-C-005 reads the sign-in a
    # journey was measured from. An argument to the command, not a field.
    "window",
    # `join type=inner max=0` is how R-C-001 joins its three steps: an inner join keeping every match rather than
    # the first. Arguments to the command, not fields.
    "join",
    "type",
    "key_field",
    "kv_store",
    "local",
    "prefix",
    "limit",
}


def golden_columns() -> set:
    """
    Every column the composed pipelines actually emit, read from the checked-in goldens.

    The stages' `needed_columns` say what each stage *adds*; a search also reads what the collector supplied and
    the pipeline carried through, and the goldens are the only artifact in the repository that records both. They
    are regenerated deliberately, so this stays honest as the corpus grows.
    """
    columns = set()

    for path in GOLDEN_PATHS:
        with open(path, encoding="utf-8") as handle:
            columns.update(handle.readline().strip().split(","))

    return columns


def bucketed_columns() -> set:
    """The keys a bucketed binding row carries, from the producer rather than from a copy of its documentation."""
    from morpheus.utils.binding_table import Binding
    from morpheus.utils.binding_table import BindingTable

    table = BindingTable(name="dhcp_lease",
                         value_columns=["port_key"],
                         bindings=[Binding(key="10.0.0.1", start_ns=0, end_ns=10**11, values=("p", ), uid="u")])

    return set(table.to_bucketed_records()[0])


COLLECT_INTO = re.compile(r"\|\s*collect\s+index\s*=\s*\"?(\w+)\"?")
INDEX_FILTER = re.compile(r"(?<![\w.])index\s*=\s*\"?(\w+)\"?")


def written_by(search: str) -> set:
    """
    The fields a search's own rows carry when it writes them somewhere: what it creates, what its last `table`
    projects, and what its last `stats` groups by.
    """
    written = set(created_in(search))
    tables = re.findall(r"\|\s*table\s+([^|]*)", search)

    if (tables):
        written.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", tables[-1]))

    groupings = re.findall(r"\|\s*stats\s[^|]*?\bby\s+([^|]*)", search, flags=re.IGNORECASE)

    if (groupings):
        written.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", groupings[-1]))

    return written


def collected_fields() -> dict:
    """
    For each index a search in this app writes with `| collect`, the fields those searches put on its records.

    This is the write side of the one contract between two searches this app has. Every detection collects its
    rows into `behavior_risk` and Chain assembly reads them there; the behavior summary collects into
    `behavior_summary` and R-P-L3-005 reads it. A field one search creates resolves for another only through an
    index the first writes and the second reads -- it once resolved for any search at all, through an assumed
    notable index nothing wrote, and Chain assembly summed a `risk_score` no search had ever stored.
    """
    written = {}

    for search in searches().values():
        for index in COLLECT_INTO.findall(search):
            written.setdefault(index, set()).update(written_by(search))

    return written


def from_other_searches(search: str) -> set:
    """The fields a search may read because another search collected them into an index this one queries."""
    indexes = set(INDEX_FILTER.findall(COLLECT_INTO.sub(" ", search)))
    collected = collected_fields()

    return set().union(*(collected.get(index, set()) for index in indexes))


def producible() -> set:
    """Everything a field reference can resolve to without another search's help."""
    return (stage_columns() | golden_columns() | bucketed_columns() | lookup_fields() | SPLUNK_INTRINSICS
            | set(KNOWN_UNPRODUCED) | SPL_WORDS)


STATS_COMMANDS = {"stats", "tstats", "chart", "timechart"}
"""Commands that replace the rows with their own output, keeping only the aggregates and the group-by fields."""

JOINING_COMMANDS = {"join", "append", "appendcols"}
"""Commands that bring a subsearch's fields into the pipeline."""

OPTION_COMMANDS = {"collect", "outputlookup"}
"""Commands whose `name=value` arguments are options, not fields: `collect index=behavior_summary` reads nothing."""


def _split_top_level(text: str) -> list:
    """Split a pipeline on `|`, leaving pipes inside a quoted string or a `[subsearch]` alone."""
    (parts, depth, quote, current) = ([], 0, None, [])

    for character in text:
        if (quote is not None):
            quote = None if character == quote else quote
        elif (character in "\"'"):
            quote = character
        elif (character == "["):
            depth += 1
        elif (character == "]"):
            depth -= 1
        elif (character == "|" and depth == 0):
            parts.append("".join(current))
            current = []
            continue

        current.append(character)

    parts.append("".join(current))

    return [part.strip() for part in parts]


def _subsearches(command: str) -> tuple:
    """(the command with its top-level subsearches removed, the text of each subsearch)."""
    (outside, inside, depth, current) = ([], [], 0, [])

    for character in command:
        if (character == "["):
            depth += 1

            if (depth == 1):
                continue
        elif (character == "]"):
            depth -= 1

            if (depth == 0):
                inside.append("".join(current).strip())
                current = []
                continue

        (current if depth > 0 else outside).append(character)

    return ("".join(outside), [re.sub(r"^search\s+", "", sub) for sub in inside])


def _stats_outputs(body: str) -> set:
    """The fields a `stats` leaves: its named aggregates, its group-by fields, and `count` if it counts unnamed."""
    head = re.split(r"\bby\b", body, maxsplit=1, flags=re.IGNORECASE)
    outputs = set(re.findall(r"\bas\s+([A-Za-z_][A-Za-z0-9_]*)", head[0], flags=re.IGNORECASE))

    if (len(head) > 1):
        outputs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", head[1]))

    if (re.search(r"\bcount\b(?!\s*\()(?!\s+as\b)", head[0], flags=re.IGNORECASE)):
        outputs.add("count")

    return outputs


def walk_pipeline(search: str) -> tuple:
    """
    Follow which fields exist at each command, and report every field read after a `stats` removed it.

    `stats` replaces the rows with its own output. A field it neither aggregates into a name nor groups by is gone
    for the rest of the pipeline, and reading it afterwards does not fail: every row reads null, a `where` on it
    drops them all, and a `table` shows an empty column. Checking a search's fields against what the stages write
    cannot see this, because the field *is* written -- just not by anything still in the pipeline.

    Returns (fields read after they were dropped, the fields the pipeline ends with). The second is None while no
    `stats` has narrowed the pipeline, meaning every upstream field may still be present.
    """
    (missing, available) = (set(), None)

    for command in _split_top_level(search)[1:]:
        (body, subsearches) = _subsearches(command)
        words = body.split()
        name = words[0].lower() if words else ""
        piece = "| " + body
        sub_outputs = []

        for subsearch in subsearches:
            (sub_missing, sub_available) = walk_pipeline(subsearch)
            missing |= sub_missing
            sub_outputs.append(sub_available)

        if (available is not None and name not in OPTION_COMMANDS):
            missing |= referenced_in(piece) - created_in(piece) - available - SPL_WORDS

        if (name in STATS_COMMANDS):
            available = _stats_outputs(" ".join(words[1:]))
        elif (name in ("table", "fields") and words[1:2] != ["-"]):
            available = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", " ".join(words[1:])))
        elif (name in JOINING_COMMANDS):
            for sub_available in sub_outputs:
                if (available is not None):
                    available = None if sub_available is None else available | sub_available
        elif (available is not None):
            available |= created_in(piece)

    return (missing, available)


# --- The checks -----------------------------------------------------------------------------------------------


def test_the_app_is_where_we_think_it_is():
    # Without this every assertion below passes over an empty parse, which is the failure mode a linter must not
    # have: it would report a clean bill of health for a file it never read.
    assert len(searches()) == len(splunk_conf.stanzas(SAVEDSEARCHES)) > 0
    assert len(lookup_fields()) > 0
    assert len(stage_columns()) > 40


@pytest.mark.parametrize(
    "command", ['fillnull value="unknown" exporter_id', "fillnull value=0 exporter_id", "fillnull exporter_id"])
def test_fillnull_reads_its_fields_and_not_its_option(command: str):
    assert referenced_in(f"index=behavior_events | {command} | where shifted > 1") == {
        "index", "exporter_id", "shifted"
    }


@pytest.mark.parametrize("name", sorted(searches()))
def test_every_field_a_search_reads_is_a_field_something_writes(name: str):
    search = searches()[name]
    unresolved = referenced_in(search) - created_in(search) - producible() - from_other_searches(search)

    assert not unresolved, (
        f"{name} reads {sorted(unresolved)}, which nothing in this repository writes. Either a stage should emit "
        f"it, or it belongs in KNOWN_UNPRODUCED with the reason it does not.")


GOLDEN_PATHS = tuple(
    sorted(glob.glob(os.path.join(REPO_ROOT, "tests", "morpheus", "determinism", "golden_*_expected.csv"))))
"""Every composed pipeline's golden. Globbed rather than listed, so a corpus whose golden is committed is read here
without anyone having to remember to name it."""


def test_the_goldens_are_found():
    # An empty glob would make every golden-backed check above vacuous rather than failing.
    assert len(GOLDEN_PATHS) > 0, "no golden_*_expected.csv found beside the determinism harnesses"


def layer_columns() -> dict:
    """Per OSI layer, the columns populated on at least one of that layer's events in the goldens."""
    import collections  # pylint: disable=import-outside-toplevel
    import csv  # pylint: disable=import-outside-toplevel

    found = collections.defaultdict(set)

    for path in GOLDEN_PATHS:
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                layer = row.get("osi_layer")

                if (layer):
                    found[layer].update(column for (column, value) in row.items() if value != "")

    return found


def chain_steps(search: str) -> list:
    """(layer, text) for each step of a chained search: its base search, and each subsearch it joins."""
    steps = [search.split("| join", 1)[0]] + re.findall(r"\[search\s+([^\]]*)\]", search)
    found = []

    for step in steps:
        layer = re.search(r"sourcetype=morpheus:score:l(\d)", step)

        if (layer is not None):
            found.append((layer.group(1), step))

    return found


def unread_by_layer(search: str, columns: dict) -> dict:
    """Fields each step reads that no event of the step's layer carries, by layer."""
    missing = {}

    for (layer, step) in chain_steps(search):
        fields = referenced_in(step) - created_in(step) - SPLUNK_INTRINSICS - SPL_WORDS
        unresolved = fields - columns.get(layer, set())

        if (len(unresolved) > 0):
            missing[layer] = sorted(unresolved)

    return missing


JOINED_IN_THE_PIPELINE = {
    "R-C-005 - Credential replay across the stack":
        "layer 5 sign-ins resolved to layer 2 ports and sites by BindingResolverStage through the leases and MAC "
        "bindings, so the search reads one layer's events that already carry the other's answer",
}
"""Chained rules whose join is made before the events are written, so their search reads a single layer."""


def test_a_chained_rule_reads_each_step_from_a_layer_that_writes_it():
    """
    The defect this test was written for, which the check above could not see.

    R-C-002 once correlated two detections' notables and grouped them `by src_ip dest_ip`. `dest_ip` is the Splunk
    CIM name and upstream Morpheus's default column; every stage in this fork emits `dst_ip`. Grouping on it put a
    null in one of two group keys on every notable, which does not fail and does not return nothing -- it collapses
    every fingerprint and every beacon in the window into one group and reports any of them against any other.

    `test_every_field_a_search_reads_is_a_field_something_writes` passed throughout, because `dest_ip` *is*
    produced: by the lineage pipeline, which is not the layer whose events R-C-002 reads. "Something, somewhere,
    writes this" is the wrong question for a chained rule. The chained rules now read scored events rather than
    notables, so the right question is whether the layer each step reads puts the field on its events -- which is
    what this asserts, from the goldens, for the base search and every subsearch a chain joins.
    """
    columns = layer_columns()
    chains = {name: search for (name, search) in searches().items() if name.startswith("R-C-")}

    assert len(chains) >= 3, "fewer chained rules than this fork ships; this test has stopped covering them"

    for (name, search) in chains.items():
        steps = 1 if name in JOINED_IN_THE_PIPELINE else 2
        assert len(chain_steps(search)) >= steps, f"{name} has fewer than {steps} steps this test can read"
        assert not unread_by_layer(search, columns), (
            f"{name} reads fields no event of that layer carries: {unread_by_layer(search, columns)}. A chain "
            f"joining on a field its step does not write does not fail -- it joins nulls and correlates the wrong "
            f"pairs.")


def test_a_join_on_a_field_its_layer_does_not_write_would_be_caught():
    # The negative control, with the defect that started this: a layer 6 step joined on `dest_ip`.
    search = ("index=behavior_events sourcetype=morpheus:score:l3 flow_regularity_mature=true "
              "| join type=inner src_ip dest_ip [search index=behavior_events sourcetype=morpheus:score:l6 "
              "ja4_client_first_seen=true | fields src_ip dest_ip]")

    assert unread_by_layer(search, layer_columns()) == {"6": ["dest_ip"]}


def test_the_field_every_detection_selects_is_populated():
    # The defect this file was written for. `lineage_id` appeared in all four detections' table clauses while
    # `utils.lineage.lineage_id` had no caller anywhere in the tree, so the column was always blank.
    selecting = {name for (name, search) in searches().items() if "lineage_id" in search}

    assert len(selecting) >= 4, "the detections stopped selecting lineage_id"
    assert "lineage_id" in stage_columns(), "lineage_id is selected by the detections and written by no stage"


def test_the_registry_of_unproduced_fields_is_honest():
    # Every entry must still be referenced by some search. An entry nobody reads is a stale excuse, and leaving it
    # would let a field quietly lose its producer without anything noticing.
    read_anywhere = set()

    for search in searches().values():
        read_anywhere.update(referenced_in(search))

    for (field, reason) in KNOWN_UNPRODUCED.items():
        assert field in read_anywhere, f"{field} is registered as unproduced but no search reads it"
        assert len(reason) > 40, f"{field} needs a reason, not a placeholder"
        assert field not in stage_columns(), f"{field} is registered as unproduced but a stage now writes it"


@pytest.mark.parametrize("stanza", sorted(siem_sourcetypes.stanza_names()))
def test_every_time_prefix_field_is_named_by_a_producer(stanza: str):
    # The other direction of the same contract: props.conf anchors _time on a field, and something has to write
    # it. For an unproduced sourcetype the answer is that nothing does, which siem_sourcetypes already records.
    entry = siem_sourcetypes.describe(stanza)
    anchor = entry.time_column

    if (isinstance(entry, siem_sourcetypes.Unproduced)):
        pytest.skip(f"{stanza} has no producer: {entry.missing}")

    assert anchor in producible() - SPL_WORDS - SPLUNK_INTRINSICS, (
        f"{stanza} anchors _time on {anchor!r} and no stage writes it; every event on this sourcetype would be "
        f"stamped at index time.")


@pytest.mark.parametrize("name", sorted(searches()))
def test_no_search_reads_a_field_its_own_stats_dropped(name: str):
    (dropped, _) = walk_pipeline(searches()[name])

    assert not dropped, (
        f"{name} reads {sorted(dropped)} after a stats that neither aggregates nor groups by it. Every row reads "
        f"null there; aggregate it, group by it, or read it before the stats.")


def test_a_field_another_search_creates_resolves_only_through_an_index_it_collects_into():
    # The negative control for the write side: `risk_score` is created by every detection and collected into
    # behavior_risk, so a reader of behavior_risk may read it and a reader of the scored events may not.
    on_events = "index=behavior_events sourcetype=morpheus:score:l3 | stats sum(risk_score) AS total BY src_ip"
    on_risk = "index=behavior_risk rule_id=* | stats sum(risk_score) AS total BY entity_key"

    for (search, resolves) in ((on_events, False), (on_risk, True)):
        unresolved = referenced_in(search) - created_in(search) - producible() - from_other_searches(search)

        assert ("risk_score" not in unresolved) is resolves, search


def test_every_detection_writes_what_chain_assembly_reads_from_its_record():
    risk = collected_fields()["behavior_risk"]

    assert {"rule_id", "risk_score", "osi_layer", "entity_key", "lineage_id", "_time"} <= risk
    assert {"peak_destinations", "entity_key", "lineage_id"} <= collected_fields()["behavior_summary"]


def test_a_threshold_on_a_field_nothing_writes_would_be_caught():
    invented = "a_field_no_stage_will_ever_emit"
    # A bare filter term, with no `where` or `table` to catch it another way.
    search = f"index=behavior_events sourcetype=morpheus:score:l3 {invented}>=20 | stats count BY src_ip"

    assert invented in referenced_in(search) - created_in(search) - producible()


def test_an_aggregate_of_a_field_nothing_writes_would_be_caught():
    invented = "a_field_no_stage_will_ever_emit"
    search = (f"index=behavior_events sourcetype=morpheus:score:l3 "
              f"| stats max({invented}) AS peak min(eval(if(dsts_per_src > 3, _time, null()))) AS first BY src_ip")

    assert invented in referenced_in(search) - created_in(search) - producible()


def test_a_field_read_after_the_stats_that_dropped_it_would_be_caught():
    # dst_ip exists before the stats, which keeps only src_ip and the two named aggregates; reading it afterwards
    # reads null. peak and eval'd fields remain readable, and a joined subsearch's fields join the pipeline.
    search = ("index=behavior_events sourcetype=morpheus:score:l3 | stats max(dsts_per_src) AS peak count BY src_ip "
              "| eval doubled = peak * 2 | join type=inner src_ip [search index=behavior_events | stats "
              "min(_time) AS t_login BY src_ip] | where doubled > count AND t_login > 0 AND dst_ip != \"10.0.0.1\"")

    assert walk_pipeline(search) == ({"dst_ip"}, {"src_ip", "peak", "count", "doubled", "t_login"})


def test_a_bogus_field_would_be_caught():
    # The linter's own negative control. A parser that resolves everything reports a clean bill of health for a
    # search naming a field that does not exist, which is exactly the failure it exists to prevent.
    invented = "a_field_no_stage_will_ever_emit"
    search = f"index=behavior_events sourcetype=morpheus:score:l2 {invented}=true | table _time {invented}"

    assert invented in referenced_in(search) - created_in(search) - producible()


# --- What each search reads from its sourcetype, against that sourcetype's wire contract -------------------------
#
# The checks above ask whether *something* writes a field. A deployment's guarantee is narrower: `SiemWireStage`
# refuses a frame missing a column its sourcetype's contract requires, and accepts one missing anything else. A
# search that filters on a column outside the contract therefore works against the corpus, where every stage ran,
# and silently empties against a producer that dropped the column, which the contract said it could. "Binding
# health" read `resolution_method` on `morpheus:score:l3` for weeks, a sourcetype whose producer never writes it,
# and nothing here noticed because *a* producer somewhere did.

SOURCETYPE_FILTER = re.compile(r"sourcetype\s*=\s*\"?([A-Za-z0-9:_*]+)\"?")
NARROWING_COMMANDS = STATS_COMMANDS | JOINING_COMMANDS
PROJECTING_COMMANDS = {"table", "fields"}


def union_members(base: str) -> list:
    """
    What a base search reads from: one sourcetype, or each member of a union of parenthesised groups.

    `(index=a sourcetype=x) OR (index=b sourcetype=y) OR (index=c rule_id=*)` reads three things. A group naming no
    sourcetype is named by its index, which is how a reader of an index another search collects into is checked
    against what that search wrote.
    """
    groups = re.findall(r"\(([^()]*)\)", base)

    if (len(groups) > 1 and re.search(r"\)\s+OR\s+\(", base)):
        members = []

        for group in groups:
            sourcetype = SOURCETYPE_FILTER.search(group)
            index = INDEX_FILTER.search(group)

            if (sourcetype is not None):
                members.append(sourcetype.group(1))
            elif (index is not None):
                members.append(f"index={index.group(1)}")

        return members

    match = SOURCETYPE_FILTER.search(base)

    return [match.group(1)] if match is not None else []


def contract_columns(sourcetype: str) -> set:
    """
    Every column the wire contract guarantees for a sourcetype, or for every sourcetype a wildcard names; for an
    `index=` member, what the searches collecting into that index write; for a union, what any member guarantees.
    """
    from morpheus.utils.siem_sourcetypes import PRODUCED  # pylint: disable=import-outside-toplevel

    if (" OR " in sourcetype):
        return set().union(*(contract_columns(member) for member in sourcetype.split(" OR ")))

    if (sourcetype.startswith("index=")):
        return collected_fields().get(sourcetype[len("index="):], set())

    pattern = re.compile("^" + re.escape(sourcetype).replace("\\*", ".*") + "$")
    columns = set()

    for (name, contract) in PRODUCED.items():
        if (pattern.match(name)):
            columns.update(contract.required_columns)

            for variant in (contract.variant_columns or ()):
                columns.update(variant)

    return columns


def _read_by_command(name: str, body: str, created: set) -> set:
    """The fields one command reads from the rows it receives, by command."""
    words = body.split()

    if (name == "rename"):
        return set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s+AS\s+", body, flags=re.IGNORECASE)) - created

    if (name == "sort"):
        return {word.lstrip("-+") for word in words[1:] if not word.lstrip("-+").isdigit()} - created

    if (name in JOINING_COMMANDS):
        # `join type=inner a b [subsearch]`: the join fields are read from the rows; the options are not fields.
        return {word for word in words[1:] if "=" not in word and re.fullmatch(r"[A-Za-z_]\w*", word)} - created

    return referenced_in("| " + body) - created_in("| " + body) - created


def reads_by_sourcetype(search: str) -> dict:
    """
    The fields each base search reads from its sourcetype, before anything narrows or widens the rows.

    Attribution stops at the first `stats` (its arguments and group-by fields are read from the source rows and
    counted; what follows reads its output) and at the first `join` (the rows then carry the subsearch's fields
    too). Projections (`table`, `fields`) are not reads: a missing column there shows empty rather than dropping
    rows. Every subsearch is walked the same way, so a chained rule's three base searches are each attributed to
    their own sourcetype.

    A union's reads are attributed to the union, whose rows carry a field when any member does. Its first `stats`
    group-by fields are attributed to every member as well: a member whose rows lack a group-by field has every
    row dropped from the aggregate, which is the union quietly reading one fewer source.
    """
    reads = {}

    def visit(pipeline: str):
        segments = _split_top_level(pipeline)
        base = re.sub(r"^search\s+", "", segments[0])
        members = union_members(base)
        (created, collected) = (set(), set())
        attributing = len(members) > 0

        if (attributing):
            collected |= referenced_in("| search " + base)

        for segment in segments[1:]:
            (body, subsearches) = _subsearches(segment)

            for subsearch in subsearches:
                visit(subsearch)

            words = body.split()
            name = words[0].lower() if words else ""

            if (not attributing or name in PROJECTING_COMMANDS or name in OPTION_COMMANDS):
                continue

            collected |= _read_by_command(name, body, created)
            created |= created_in("| " + body)

            if (name in STATS_COMMANDS and len(members) > 1):
                grouping = re.search(r"\bby\s+(.*)$", body, flags=re.IGNORECASE)
                keys = set(re.findall(r"[A-Za-z_]\w*", grouping.group(1))) - created if grouping else set()

                for member in members:
                    reads.setdefault(member, set()).update(keys - SPL_WORDS - SPLUNK_INTRINSICS - {"_time"})

            if (name in NARROWING_COMMANDS):
                attributing = False

        if (members):
            reads.setdefault(" OR ".join(members), set()).update(collected - SPL_WORDS - SPLUNK_INTRINSICS - {"_time"})

    visit(search)

    return reads


KNOWN_HOLLOW_READS: dict = {}
"""
Reads this linter knows are hollow and the retrospective tracks: a search reading a field its sourcetype's contract
cannot promise because nothing produces it. Each is listed with the issue that closes it, so the check below stays
red on anything new while these stay visible rather than silently excused. An entry whose field the contract has
since gained, or whose search no longer reads it, fails `test_the_registry_of_hollow_reads_is_honest`.
"""


@pytest.mark.parametrize("name", sorted(searches()))
def test_every_field_a_search_reads_from_its_sourcetype_is_in_that_sourcetypes_contract(name: str):
    for (sourcetype, fields) in reads_by_sourcetype(searches()[name]).items():
        contract = contract_columns(sourcetype)

        assert contract, f"{name} reads sourcetype={sourcetype}, which no wire contract describes"

        missing = sorted(fields - contract - set(KNOWN_HOLLOW_READS.get((name, sourcetype), {})))

        assert not missing, (f"{name} reads {missing} from {sourcetype}, which that sourcetype's contract does not "
                             f"guarantee: SiemWireStage would accept a frame without them and the search would "
                             f"silently return nothing. Add them to required_columns or a variant in "
                             f"morpheus.utils.siem_sourcetypes, or stop reading them.")


def test_a_read_outside_the_contract_would_be_caught():
    # The negative control for the check above: a search filtering on a field its sourcetype never guarantees.
    search = ("index=behavior_events sourcetype=morpheus:score:l3 resolution_method=unresolved "
              "| stats count AS total BY src_ip | where total > 0")
    reads = reads_by_sourcetype(search)

    assert "resolution_method" in reads["morpheus:score:l3"]
    assert "resolution_method" not in contract_columns("morpheus:score:l3")
    assert "total" not in reads["morpheus:score:l3"], "a field the search itself creates is not a read"


def test_the_searchs_own_range_is_a_field_only_after_addinfo():
    # R-C-002 asks how much was read before a fingerprint. Without the command the field is null, the comparison is
    # never true, and the rule is silent.
    search = "index=behavior_events sourcetype=morpheus:score:l6 | addinfo | where _time >= info_min_time + 7200"
    without = search.replace("| addinfo ", "")

    assert "info_min_time" not in reads_by_sourcetype(search)["morpheus:score:l6"]
    assert "info_min_time" in reads_by_sourcetype(without)["morpheus:score:l6"]
    assert "info_min_time" in referenced_in(without) - created_in(without) - producible()


def test_a_chained_rule_attributes_each_base_search_to_its_own_sourcetype():
    reads = reads_by_sourcetype(searches()["R-C-001 - Lateral movement chain"])

    assert {"dsts_per_src", "src_ip", "window_id"} <= reads["morpheus:score:l3"]
    assert {"auth_result", "target_host_first_seen", "source_ip", "target_host_key"} <= reads["morpheus:score:l5"]
    assert {"endpoint_pair_novel", "endpoint_host"} <= reads["morpheus:score:l7"]
    assert "previous_peak" not in reads["morpheus:score:l3"], "a stats output is read from the stats, not the source"


def test_a_wildcard_sourcetype_is_checked_against_every_sourcetype_it_names():
    columns = contract_columns("morpheus:score:l*")

    assert {"dsts_per_src", "travel_status", "ja4_client"} <= columns
    assert "bind_gap_ns" not in columns

    # The summary's glob names the host segment's rows as well as the seven layers'; the narrower one does not.
    assert "frame_rows" in contract_columns("morpheus:score:*") and "frame_rows" not in columns


def test_the_registry_of_hollow_reads_is_honest():
    # An allowlist that outlives its reason is the same defect it was written to make visible.
    for ((name, sourcetype), fields) in KNOWN_HOLLOW_READS.items():
        reads = reads_by_sourcetype(searches()[name]).get(sourcetype, set())
        contract = contract_columns(sourcetype)

        for (field, reason) in fields.items():
            assert field in reads, f"{name} no longer reads {field} from {sourcetype}; drop the entry ({reason})"
            assert field not in contract, f"{sourcetype} now guarantees {field}; drop the entry ({reason})"
            assert "issue #" in reason, f"{name}/{field}: every hollow read names the issue that closes it"


STACK_RULE = "R-B-L4-004 - Stack fingerprint mismatch"

CLAIMED_STACK = re.compile(r"eval\s+claimed_stack\s*=\s*case\((?P<arms>.*?)\)\s*\|")

CASE_ARM = re.compile(r"(?P<condition>(?:http_ua_os=\"\w+\"(?:\s+OR\s+)?)+),\s*\"(?P<stack>\w+)\"")


def claimed_stacks(search: str) -> dict:
    """The operating system to TCP stack mapping a search's `claimed_stack` case() spells out."""
    match = CLAIMED_STACK.search(search)

    assert match is not None, "the search no longer derives claimed_stack with a case() over http_ua_os"

    mapping = {}

    for arm in CASE_ARM.finditer(match.group("arms")):
        for system in re.findall(r"http_ua_os=\"(\w+)\"", arm.group("condition")):
            assert system not in mapping, f"{system} is claimed by two arms"
            mapping[system] = arm.group("stack")

    return mapping


def test_the_stack_mismatch_search_claims_the_stack_the_package_says_each_system_runs():
    # R-B-L4-004 compares the stack a flow's fingerprint belongs to with the stack the host's user agent claims,
    # and has to turn an operating system into a stack to do it. The search spells that mapping out in SPL, and
    # `morpheus.utils.user_agent.STACK_FAMILY` is the authority for it: `TC7HttpStage` names the systems and
    # `morpheus.utils.stack_fingerprint` the stacks. A system added to one and not the other is a host the rule
    # either never fires on or always does.
    from morpheus.utils.stack_fingerprint import FAMILIES  # pylint: disable=import-outside-toplevel
    from morpheus.utils.user_agent import OS_TOKENS  # pylint: disable=import-outside-toplevel
    from morpheus.utils.user_agent import STACK_FAMILY  # pylint: disable=import-outside-toplevel

    assert claimed_stacks(searches()[STACK_RULE]) == STACK_FAMILY

    # And the authority covers what the stages can emit on either side of the comparison.
    assert set(STACK_FAMILY) == {system for (_, system) in OS_TOKENS}
    assert set(STACK_FAMILY.values()) <= set(FAMILIES.values())


def test_a_search_that_claimed_a_different_stack_would_be_caught():
    drifted = searches()[STACK_RULE].replace('http_ua_os="macos" OR http_ua_os="ios", "darwin"',
                                             'http_ua_os="macos", "darwin", http_ua_os="ios", "linux"')

    assert claimed_stacks(drifted)["ios"] == "linux"
    assert claimed_stacks(drifted) != claimed_stacks(searches()[STACK_RULE])
