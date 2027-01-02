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
Counts are read from what they count (guide 13, plan item 7; plan section 4.6b).

Stage counts, rule counts, golden file lists and number words in prose drifted every time something was added: a
README said fifty-seven stages when sixty-two shipped, a docstring said `props.conf` declared nineteen stanzas when it
declared twenty, and two tests named every composed corpus by hand, one of them checking its list against the disk
rather than reading the disk. Tests now read a count from its source of truth and prose says "every" where it can.
These hold the tests to it:

- no test spells out a whole collection a glob finds -- every corpus, every segment, every composition, every
  sourcetype, index, saved search or input class -- or all of one but one;
- no test keeps a table of number words: a count a document spells out is read with `_utils.number_words.from_words`.

And they hold a few pages to what they count: the clock-skew table to the sweep, and the guides' counts of the sample
events, the layer 7 sub-classes, the card's runs, the stages and the corpus builders; and the comments and the saved
searches' descriptions to the detections and thresholds the app ships.
"""

import ast
import csv
import glob
import importlib
import importlib.util
import json
import os
import re
import sys
import typing

import pytest

from _utils.number_words import from_words
from morpheus.utils import splunk_conf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
APP = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "TA-morpheus-lineage", "default")
SAMPLES = os.path.join(REPO_ROOT, "examples", "behavioral_analytics", "samples")
NUMBERS = "tests/_utils/number_words.py"
SELF = os.path.relpath(os.path.abspath(__file__), REPO_ROOT)
"""This file, whose negative controls are the tables it looks for."""

sys.path.insert(0, HERE)

# pylint: disable=wrong-import-position
import run_golden  # noqa: E402
from test_one_definition import fork_python_files  # noqa: E402


def collections() -> dict[str, set]:
    """Every collection a test might be tempted to list, each read from where it is defined."""
    return {
        "corpora": set(run_golden.CORPORA),
        "segments": {name
                     for name in os.listdir(SAMPLES) if os.path.isdir(os.path.join(SAMPLES, name))},
        "compositions": {
            os.path.basename(path)[:-len(".py")]
            for path in glob.glob(os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "compositions", "*.py"))
        } - {"__init__"},
        "input classes": {
            os.path.basename(path)[:-len(".jsonlines")]
            for path in glob.glob(os.path.join(SAMPLES, "*", "*.jsonlines"))
        },
        "sourcetypes": set(splunk_conf.stanzas(os.path.join(APP, "props.conf"))),
        "indexes": set(splunk_conf.stanzas(os.path.join(APP, "indexes.conf"))),
        "saved searches": set(splunk_conf.stanzas(os.path.join(APP, "savedsearches.conf"))),
    }


def spelled_out_collections(source: str, known: dict[str, set]) -> list[str]:
    """Each literal in `source` that lists a whole collection, or all of it but one, by line."""
    found = []

    for node in ast.walk(ast.parse(source)):
        if (not isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict))):
            continue

        elements = node.keys if isinstance(node, ast.Dict) else node.elts
        strings = {
            element.value
            for element in elements if isinstance(element, ast.Constant) and isinstance(element.value, str)
        }

        if (len(strings) < 3 or len(strings) != len(elements)):
            continue

        found.extend(f"line {node.lineno}: {name}, {len(strings)} of {len(members)}"
                     for (name, members) in known.items() if strings <= members and len(strings) >= len(members) - 1)

    return found


def _is_number_word(value) -> bool:
    try:
        from_words(value)
    except (ValueError, AttributeError):
        return False

    return True


def number_word_tables(source: str) -> list[str]:
    """Each table of number words in `source`: a mapping of three or more of them, or the words in one string."""
    found = []

    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Dict)):
            words = [key.value for key in node.keys if isinstance(key, ast.Constant) and _is_number_word(key.value)]

            if (len(words) >= 3):
                found.append(f"line {node.lineno}: a table of {len(words)} number words")
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str) and "one two three" in node.value):
            found.append(f"line {node.lineno}: the number words in a string")

    return found


def _test_sources() -> dict[str, str]:
    found = {}

    for path in fork_python_files():
        if (path.startswith("tests/") and path not in (NUMBERS, SELF)):
            with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
                found[path] = handle.read()

    return found


def test_the_collections_are_found():
    sizes = {name: len(members) for (name, members) in collections().items()}

    assert all(size >= 3 for size in sizes.values()), sizes


def test_no_test_spells_out_a_collection_a_glob_finds():
    known = collections()
    found = {
        path: offences
        for (path, source) in _test_sources().items()
        for offences in [spelled_out_collections(source, known)] if offences
    }

    assert found == {}


@pytest.mark.parametrize("dropped", [0, 1])
def test_the_check_sees_a_collection_spelled_out(dropped: int):
    members = sorted(collections()["corpora"])
    source = f"CORPORA = {tuple(members[dropped:])!r}\n"

    assert spelled_out_collections(
        source, collections()) == [f"line 1: corpora, {len(members) - dropped} of "
                                   f"{len(members)}"]


def test_the_check_passes_a_selection():
    source = 'RESTARTABLE = ("endpoint", "saas", "session")\n'

    assert spelled_out_collections(source, collections()) == []


def test_no_test_keeps_a_table_of_number_words():
    found = {
        path: offences
        for (path, source) in _test_sources().items()
        for offences in [number_word_tables(source)] if offences
    }

    assert found == {}


def test_the_check_sees_a_table_of_number_words():
    source = 'WORDS = {"nineteen": 19, "twenty": 20, "twenty-one": 21}\nUNITS = "zero one two three".split()\n'

    assert len(number_word_tables(source)) == 2


@pytest.mark.parametrize("word,number",
                         [("none", 0), ("eleven", 11), ("Twenty", 20), ("fifty-eight", 58), ("Eighty-two", 82),
                          ("ninety-nine", 99)])
def test_a_spelled_count_is_read_as_its_number(word: str, number: int):
    assert from_words(word) == number


@pytest.mark.parametrize("word", ["twenty-eleven", "hundred", "eighty-", "", "two hundred"])
def test_a_word_that_is_not_a_count_is_refused(word: str):
    with pytest.raises(ValueError):
        from_words(word)


QUARANTINE_ROWS = {
    "Network, layer 3": ("network", "layer_3_decisions"),
    "Session, layer 5": ("session", "layer_5_decisions"),
    "Presentation, layer 6": ("presentation", "layer_6_decisions"),
    "Host score, `R-P-L3-009`": ("host_score", "host_decisions"),
}
"""The rows of the clock-skew table's quarantine column this file reads, each with its corpus and its reductions.
`test_clock_skew_experiment.py` reads the estate's and the application's."""


@pytest.fixture(name="skew", scope="module")
def skew_fixture():
    """`examples/clock_skew/run_experiment.py` as a module. Nothing runs at import; `main` is guarded."""
    path = os.path.join(REPO_ROOT, "examples", "clock_skew", "run_experiment.py")
    spec = importlib.util.spec_from_file_location("clock_skew_for_its_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def _quarantine_rows() -> dict:
    """Each corpus of the quarantine table, and what its row says quarantine does to it."""
    with open(os.path.join(REPO_ROOT, "examples", "clock_skew", "README.md"), encoding="utf-8") as handle:
        rows = [line.strip().strip("|").split(" | ") for line in handle if line.startswith("| ") and " held" in line]

    return {row[0].strip(): row[2] for row in rows if len(row) == 3}


@pytest.mark.slow
@pytest.mark.cpu_mode
@pytest.mark.parametrize("row", sorted(QUARANTINE_ROWS))
def test_the_quarantine_table_counts_what_the_sweep_holds_and_loses(skew, row: str):
    # The layer 3 row still gave the records and the accusations of a corpus that had grown by a tenth since.
    (corpus, decisions) = QUARANTINE_ROWS[row]
    report = skew.sweep(f"{corpus}, quarantine on",
                        importlib.import_module(f"{corpus}_pipeline"),
                        getattr(skew.rules, decisions),
                        magnitudes=(10 * skew.SECOND_NS, ),
                        report_offsets=True)
    (run, ) = report["runs"]
    at_ten_seconds = _quarantine_rows()[row].split("at 10s")[1]
    records = re.search(r"([\d,]+) records", at_ten_seconds)
    (changed, lost) = re.search(r"([\w-]+) rules? loses? all ([\w-]+) accusations", at_ten_seconds).groups()

    assert from_words(changed) == len(run["rules_changed"]) == len(report["baseline_decisions"])
    assert from_words(lost) == sum(len(entry["no_longer_flagged"]) for entry in run["rules"].values())
    # The session's row names the two feeds held and no number of records.
    assert (records is None) == (corpus == "session")
    assert records is None or int(records.group(1).replace(",", "")) == run["quarantined"]


OSI_GUIDE = "11_predictive_behavioral_analytics_osi"


def _guide(name: str) -> str:
    """A guide's text on one line, so a sentence is found wherever it wraps."""
    with open(os.path.join(REPO_ROOT, "docs", "source", "developer_guide", "guides", f"{name}.md"),
              encoding="utf-8") as handle:
        return re.sub(r"\s+", " ", handle.read())


def test_the_guide_repeats_the_quarantine_table():
    (sentence, ) = re.findall(r"at ten seconds, (sixteen accusations on the estate, .*?) -- at spreads",
                              _guide(OSI_GUIDE))
    repeated = dict(
        (where, count)
        for (count, where) in re.findall(r"([\w-]+)(?: accusations)? on (the estate|layer \d|DNS and HTTP)", sentence))
    stated = {}

    for (corpus, row) in _quarantine_rows().items():
        where = {
            "Estate, layers 1 and 2": "the estate", "Application": "DNS and HTTP"
        }.get(corpus, corpus.split(", ")[-1])
        lost = re.search(r"lose all ([\w-]+) accusations", row)

        if lost is not None and where in repeated:
            stated[where] = lost.group(1)

    assert len(stated) == 6
    assert repeated == stated


def _layer_7_sub_classes() -> int:
    with open(os.path.join(REPO_ROOT, "examples", "behavioral_analytics", "input_contracts.json"),
              encoding="utf-8") as handle:
        contracts = json.load(handle)["classes"]

    # The host inventory is the EDR's report on machines, an input of the lineage and not a class of its own records.
    return len([name for name in contracts if name.startswith("tc7_") and name != "tc7_host_inventory"])


def _clock_guarded_stages() -> int:
    """The TC-3 to TC-7 stages whose constructor takes `max_clock_skew_seconds`."""
    guarded = 0

    for path in glob.glob(os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "stages", "telemetry", "tc*.py")):
        if re.match(r"tc[3-7]_", os.path.basename(path)):
            with open(path, encoding="utf-8") as handle:
                guarded += bool(re.search(r"^\s+max_clock_skew_seconds: ", handle.read(), re.M))

    return guarded


def _sample_edges() -> int:
    with open(os.path.join(APP, "..", "..", "validate", "sample_events", "manifest.json"), encoding="utf-8") as handle:
        return json.load(handle)["events_per_sourcetype"]["morpheus:edge"]


def _newest_layer_5_artifact() -> str:
    return max(os.listdir(os.path.join(REPO_ROOT, "examples", "layer5_model", "artifacts")))


def _corpus_builders() -> int:
    """Every corpus but the lineage's, which is one frame of its own shape that no input contract describes."""
    return len(run_golden.CORPORA) - 1


# Each was right when it was written, and what it counts has grown since.
@pytest.mark.parametrize(
    "guide,words,counted",
    [(OSI_GUIDE, r"and the sample events hold (\d+)", _sample_edges),
     (OSI_GUIDE, r"one of the ([\w-]+) sub-classes this fork builds at layer 7", _layer_7_sub_classes),
     (OSI_GUIDE, r"its standing card artifact is the run of (\d{4}-\d\d-\d\d)", _newest_layer_5_artifact),
     (OSI_GUIDE, r"([\w-]+) TC-3 to TC-7 stages and `WindowSealStage` take", _clock_guarded_stages),
     (OSI_GUIDE, r"holds all ([\w-]+) corpus builders", _corpus_builders),
     ("12_behavioral_analytics_retrospective", r"holds all ([\w-]+) corpus builders", _corpus_builders)],
    ids=["edges", "layer 7", "card run", "guarded stages", "builders", "builders again"])
def test_a_guide_states_the_count_there_is(guide: str, words: str, counted: typing.Callable):
    (stated, ) = re.findall(words, _guide(guide))
    expected = counted()

    if (isinstance(expected, int)):
        stated = int(stated) if stated.isdigit() else from_words(stated)

    assert stated == expected


def test_the_monitor_examples_count_the_lines_of_the_sample_they_read():
    # The sample grew from 1,184 lines to 1,947 and the output the page shows did not.
    with open(os.path.join(REPO_ROOT, "docs", "source", "basics", "building_a_pipeline.md"), encoding="utf-8") as page:
        blocks = re.split(r"^### ", page.read(), flags=re.MULTILINE)

    checked = 0

    for block in blocks:
        counts = {int(number) for number in re.findall(r"Throughput\[Complete\]: (\d+) ", block)}

        if (counts):
            (sample, ) = set(re.findall(r"from-file --filename (\S+)", block))

            with open(os.path.join(REPO_ROOT, sample), encoding="utf-8") as lines:
                assert counts == {sum(1 for _ in lines)}, sample

            checked += 1

    assert checked == 2


def test_the_fixture_table_names_the_exporters_the_layer_3_sample_has():
    # It said three routers. The sample has had four of them, and a firewall, since 2026-12-30.
    folder = os.path.join(REPO_ROOT, "examples", "behavioral_analytics")

    with open(os.path.join(folder, "README.md"), encoding="utf-8") as readme:
        ((routers, firewalls), ) = re.findall(r"IPFIX from ([\w-]+) routers and ([\w-]+) firewall", readme.read())

    with open(os.path.join(folder, "samples", "network", "tc3.jsonlines"), encoding="utf-8") as sample:
        names = {json.loads(line)["exporter_id"].partition(":")[0] for line in sample}

    kinds = [name.partition("-")[0] for name in names]

    assert firewalls == "a"
    assert {"rtr": from_words(routers), "fw": 1} == {kind: kinds.count(kind) for kind in kinds}


SEARCHES = splunk_conf.searches(os.path.join(APP, "savedsearches.conf"))


def _number(word: str) -> typing.Optional[int]:
    try:
        return int(word) if word.isdigit() else from_words(word)
    except ValueError:
        return None


def _rule_counts() -> dict:
    """Per layer, how many detections there are, and how many of them read no other class's scores."""
    counts = {}

    for layer in "1234567":
        scores = [
            set(re.findall(r"sourcetype=morpheus:score:(\w+)", text)) for (name, text) in SEARCHES.items()
            if re.match(rf"R-[A-Z]-L{layer}-", name)
        ]
        counts[layer] = {len(scores), sum(not read or f"l{layer}" in read for read in scores)}

    return counts


def test_a_comment_that_counts_the_detections_counts_the_ones_there_are():
    # One said sixty-two detections are shipped, one that five read layer 6, one that eight read layer 3.
    counts = _rule_counts()
    shipped = {sum(name.startswith("R-") for name in SEARCHES)}
    paths = glob.glob(os.path.join(APP, "*.conf"))
    paths += [
        path for path in fork_python_files()
        if path.startswith(("python/", "examples/behavioral_analytics/", "examples/clock_skew/"))
    ]
    (checked, wrong) = (0, [])

    for path in paths:
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            text = re.sub(r"\s*\n\s*#?\s*", " ", handle.read())

        said = [(word, counts[layer])
                for (word,
                     layer) in re.findall(r"\b[Tt]he ([a-z-]+) (?:\w+ )?layer ([1-7]) (?:rules|detections)\b", text)]
        said += [(word, shipped) for word in re.findall(r"\b([a-z-]+) shipped detections\b", text)]

        for (word, right) in said:
            if (_number(word) is not None):
                checked += 1
                wrong += [] if _number(word) in right else [(path, word, right)]

    assert checked >= 5
    assert wrong == []


def test_a_description_says_at_least_where_its_search_does():
    # R-B-L3-001's said "at least fifty", and its search asks for more than fifty.
    conf = splunk_conf.read(os.path.join(APP, "savedsearches.conf"))
    checked = 0

    with open(os.path.join(APP, "..", "lookups", "rule_thresholds.csv"), encoding="utf-8", newline="") as handle:
        thresholds = [row for row in csv.DictReader(handle) if row["operator"] in (">", ">=")]

    for name in SEARCHES:
        for (words, number) in re.findall(r"\b(at least|more than) ([\w-]+)", conf[name].get("description", "")):
            operators = {
                row["operator"]
                for row in thresholds
                if row["rule_id"] == name.partition(" ")[0] and float(row["value"]) == _number(number)
            }

            if (operators):
                checked += 1

                assert {"at least": ">=", "more than": ">"}[words] in operators, (name, words, number)

    assert checked >= 8
