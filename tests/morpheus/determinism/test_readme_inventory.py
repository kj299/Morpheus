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
The sentence that counts what this fork has built, in both of the documents that state it.

"N stages and M supporting modules, covered by K distinct tests" is the first concrete claim a reader meets, and
it is made twice: once in the top-level README and once in the guide's summary of what is verified versus
designed. All three numbers were maintained by hand, in both places, and all three went stale. The stage count
was right when it was written and then sat through two commits that added a stage each. The module count sat
through the one that added `dfencoder_scorer`. The test count sat through fourteen. A number a reader can check
and find wrong is worse than no number, because checking it is the cheapest test there is of whether the rest of
the document is maintained.

So the numbers are computed here from the repository and compared against each sentence. What each one counts:

- **Stages**: files named `*_stage.py` under `python/morpheus/morpheus/stages/` that this fork wrote.
- **Supporting modules**: modules under `python/morpheus/morpheus/utils/` that this fork wrote.
- **Distinct tests**: `def test_` definitions across the files the GPU conformance runner names, which is this
  fork's own test suite. Definitions rather than collected items, deliberately, and the word "distinct" in the
  sentence says so. A test parametrized over the execution modes is one test that runs in two places, and the
  old figure counted it twice -- which is most of the difference between the number this replaces and the
  smaller one that replaces it. Definitions are also the count that can be taken without a collection, and a
  document check that had to run pytest in a subprocess to answer would be the slowest test in the suite.

**Authorship is decided by the shape of the copyright line, not by the year in it.** Every file this fork added
carries a single year; every upstream file carries a range ending in the year upstream last touched it. A rule
written against the literal year would need somebody to remember to come back and widen it, which is the habit
this whole file exists because nobody has.

Other sentences a reader acts on are held here to what they describe in the same way: a command a page lists, a
program it shows, a file it has somebody fetch, and what an index is said to hold about a person.
"""

import ast
import glob
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys

import pytest

from _utils.number_words import from_words
from morpheus.cli import commands
from morpheus.cli.stage_registry import GlobalStageRegistry
from morpheus.compositions import application
from morpheus.config import PipelineModes
from morpheus.stages.telemetry import tc0_identity_stage
from morpheus.stages.telemetry import tc5_score_stage
from morpheus.utils import personal_data
from morpheus.utils import splunk_conf
from morpheus.utils.agentic_hunt import catalog
from morpheus.utils.agentic_hunt import events
from morpheus.utils.agentic_hunt import hunts

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

sys.path.insert(0, HERE)

# pylint: disable=wrong-import-position
from test_container_build import _text as _page

DOCUMENTS = {
    "README":
        os.path.join(REPO_ROOT, "README.md"),
    "guide":
        os.path.join(REPO_ROOT,
                     "docs",
                     "source",
                     "developer_guide",
                     "guides",
                     "11_predictive_behavioral_analytics_osi.md"),
}
"""Both places the claim is made. They are checked against the repository rather than against each other, so
two documents agreeing on a wrong number is still a failure."""
RUNNER = os.path.join(REPO_ROOT, "ci", "scripts", "gpu_conformance.sh")
STAGES = os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "stages")
UTILS = os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "utils")

CLAIM = re.compile(r"([\w-]+)\s+stages\s+and\s+([\w-]+)\s+supporting\s+modules,"
                   r"\s+covered\s+by\s+([\d,]+)\s+distinct\s+tests")
"""The claim, matched across a line break: the guide wraps its prose and the README does not, and a
pattern that only read one of them would leave the other unchecked while looking like it covered both."""

SINGLE_YEAR = re.compile(r"Copyright \(c\) \d{4},")
"""A copyright naming one year rather than a range, which is what every file this fork added carries."""

TEST_DEFINITION = re.compile(r"^\s*def test_", re.MULTILINE)


def is_forks(path: str) -> bool:
    """Whether this fork wrote the file, read from its copyright line."""
    with open(path, encoding="utf-8") as handle:
        header = "".join(handle.readline() for _ in range(4))

    return SINGLE_YEAR.search(header) is not None


def fork_stages() -> list:
    found = []

    for (directory, _, names) in os.walk(STAGES):
        for name in names:
            path = os.path.join(directory, name)

            if (name.endswith("_stage.py") and is_forks(path)):
                found.append(os.path.relpath(path, REPO_ROOT))

    return sorted(found)


def fork_modules() -> list:
    return sorted(
        os.path.relpath(os.path.join(UTILS, name), REPO_ROOT) for name in os.listdir(UTILS)
        if name.endswith(".py") and name != "__init__.py" and is_forks(os.path.join(UTILS, name)))


def fork_test_files() -> list:
    """The files the GPU conformance runner names, read from the runner rather than restated here.

    That list is itself checked against the fork's test headers by
    `tests/morpheus/utils/test_gpu_conformance_targets.py`, so a test file that exists and is in neither tier
    fails there rather than silently lowering the count here.
    """
    with open(RUNNER, encoding="utf-8") as handle:
        text = handle.read()

    entries = []

    for name in ("TARGETS", "UNMARKED"):
        match = re.search(rf"^{name}=\((.*?)^\)", text, re.MULTILINE | re.DOTALL)

        assert match is not None, f"{name} is not an array in the runner any more"

        entries.extend(line.strip() for line in match.group(1).splitlines()
                       if line.strip() and not line.strip().startswith("#"))

    return sorted(entries)


def count_tests() -> int:
    total = 0

    for relative in fork_test_files():
        with open(os.path.join(REPO_ROOT, relative), encoding="utf-8") as handle:
            total += len(TEST_DEFINITION.findall(handle.read()))

    return total


def claim_in(document: str) -> tuple:
    """The three numbers one document states, as integers."""
    with open(DOCUMENTS[document], encoding="utf-8") as handle:
        match = CLAIM.search(handle.read())

    assert match is not None, (f"the {document} no longer states what this fork has built in the form this "
                               f"checks. Restore the sentence or update the pattern -- do not delete the check, "
                               f"which is the only thing keeping those numbers true.")

    return (from_words(match.group(1)), from_words(match.group(2)), int(match.group(3).replace(",", "")))


def test_the_inputs_are_where_we_think_they_are():
    # Guards the three assertions below against passing over empty walks, which is how a count check becomes a
    # check that two zeroes are equal.
    assert len(fork_stages()) > 20
    assert len(fork_modules()) > 20
    assert len(fork_test_files()) > 60


def test_the_copyright_rule_separates_this_fork_from_upstream():
    # The whole inventory rests on this. Upstream's `type_utils` and this fork's `entity_key` sit in one package,
    # and the only thing between them is the shape of a line near the top.
    assert is_forks(os.path.join(UTILS, "entity_key.py"))
    assert is_forks(os.path.join(STAGES, "telemetry", "tc1_binding_stage.py"))
    assert not is_forks(os.path.join(UTILS, "type_utils.py"))
    assert not is_forks(os.path.join(STAGES, "input", "file_source_stage.py"))


@pytest.mark.parametrize("document", sorted(DOCUMENTS))
def test_the_stated_stage_count_is_the_one_that_is_there(document: str):
    stages = fork_stages()
    stated = claim_in(document)[0]

    assert stated == len(stages), (f"the {document} says {stated} stages; this fork has written {len(stages)}: "
                                   f"{stages}")


@pytest.mark.parametrize("document", sorted(DOCUMENTS))
def test_the_stated_module_count_is_the_one_that_is_there(document: str):
    modules = fork_modules()
    stated = claim_in(document)[1]

    assert stated == len(modules), (f"the {document} says {stated} supporting modules; this fork has written "
                                    f"{len(modules)}: {modules}")


@pytest.mark.parametrize("document", sorted(DOCUMENTS))
def test_the_stated_test_count_is_the_one_that_is_there(document: str):
    written = count_tests()
    stated = claim_in(document)[2]

    assert stated == written, (f"the {document} says {stated} distinct tests; the files the conformance runner "
                               f"names define {written}. Both documents carried the same stale figure for "
                               f"fourteen commits before this check existed.")


STAGES_PAGE = os.path.join(REPO_ROOT, "docs", "source", "stages", "morpheus_stages.md")
FRONT_PAGE = os.path.join(REPO_ROOT, "docs", "source", "index.rst")
SAVED_SEARCHES = os.path.join(REPO_ROOT,
                              "examples",
                              "splunk_lineage_app",
                              "TA-morpheus-lineage",
                              "default",
                              "savedsearches.conf")
REGISTERED_STAGE = re.compile(r"^@register_stage\(.*?\n(?:.*\n)*?class\s+(\w+)\(", re.MULTILINE)
"""A `@register_stage` decorator and the class it decorates, however many decorator lines sit between them."""
RULE_STANZA = re.compile(r"(R-[A-Z]-(?:L\d-)?\d{3}) - ")
RULE_ID = re.compile(r"\bR-[A-Z]-(?:L\d-)?\d{3}\b")


def fork_stage_classes() -> dict:
    """Every registered stage class this fork wrote, keyed by class name, with the module it lives in."""
    found = {}

    for relative in fork_stages():
        with open(os.path.join(REPO_ROOT, relative), encoding="utf-8") as handle:
            text = handle.read()

        module = relative.replace(os.sep, ".").removeprefix("python.morpheus.").removesuffix(".py")

        for match in REGISTERED_STAGE.finditer(text):
            found[match.group(1)] = module

    return found


def test_the_stages_page_names_every_stage_this_fork_registers():
    # The stages page listed sixteen of the thirty-six telemetry stages and six of the nine lineage stages for
    # weeks, because nothing compared it with the tree. A stage a reader cannot find on the reference page is a
    # stage that, to that reader, does not exist.
    classes = fork_stage_classes()

    assert len(classes) > 40

    with open(STAGES_PAGE, encoding="utf-8") as handle:
        page = handle.read()

    missing = sorted(f"{module}.{name}" for (name, module) in classes.items() if f"{module}.{name}" not in page)

    assert missing == [], f"registered in this fork and absent from docs/source/stages/morpheus_stages.md: {missing}"


def shipped_rules() -> tuple:
    """The rule stanzas in the app and the stanza total, read from savedsearches.conf."""
    names = splunk_conf.stanzas(SAVED_SEARCHES)

    return (sorted({match.group(1) for match in map(RULE_STANZA.match, names) if match}), len(names))


def specified_rules() -> list:
    """Every rule identifier Part 3 of the guide defines in bold, which is how it introduces a rule."""
    with open(DOCUMENTS["guide"], encoding="utf-8") as handle:
        text = handle.read()

    part_3 = text[text.index("## Part 3:"):text.index("## Part 4:")]

    return sorted(set(RULE_ID.findall("\n".join(line for line in part_3.splitlines() if line.startswith("**R-")))))


def test_the_summary_states_how_many_rules_ship_and_how_many_are_specified():
    # The Summary said six detections shipped while thirty-two did. The count is now read from the stanzas and
    # the specification both, so the sentence can only be true.
    (shipped, _) = shipped_rules()
    specified = specified_rules()

    assert len(shipped) > 20 and len(specified) >= len(shipped)

    with open(DOCUMENTS["guide"], encoding="utf-8") as handle:
        summary = handle.read().split("## Part 0:")[0]

    # The documentation's front page says it too, and said thirty-two of thirty-nine until 2027-01-02, because only
    # the guide was read.
    with open(FRONT_PAGE, encoding="utf-8") as handle:
        front_page = handle.read()

    for (name, text) in (("the guide's Summary", summary), ("docs/source/index.rst", front_page)):
        match = re.search(
            r"([\w-]+)\s+of\s+the\s+([\w-]+)\s+rules\s+Part\s+3\s+specifies\s+ship\s+as\s+saved\s+searches", text)

        assert match is not None, f"{name} no longer states how many of the specified rules ship"
        assert from_words(match.group(1)) == len(shipped), f"{name} says {match.group(1)}; {len(shipped)} stanzas ship"
        assert from_words(match.group(2)) == len(specified), (f"{name} says {match.group(2)}; "
                                                              f"Part 3 defines {len(specified)}")


def test_the_readme_states_the_shipped_detection_count():
    (shipped, _) = shipped_rules()

    with open(DOCUMENTS["README"], encoding="utf-8") as handle:
        readme = handle.read()

    match = re.search(r"\| ([\w-]+) of the app's ([\w-]+) detection searches", readme)

    assert match is not None, "the README's first-detections row no longer states the app's detection count"
    assert from_words(match.group(2)) == len(shipped), f"the README says {match.group(2)}; {len(shipped)} stanzas ship"

    # The row names its own rules; their number is the first figure, and every one of them has to be a rule that
    # ships.
    row = readme[match.start():readme.index("\n", match.start())]
    named = set(RULE_ID.findall(row))

    assert from_words(match.group(1)) == len({rule for rule in named if re.match(r"R-[BDP]-L[125]-", rule)})
    assert named <= set(shipped), sorted(named - set(shipped))


def test_the_summary_names_every_telemetry_class_that_has_a_stage():
    # "The TC-1 and TC-2 feature stages" stood in the Summary for five telemetry classes after their stages landed.
    prefixes = sorted({
        os.path.basename(path)[:3].upper().replace("TC", "TC-")
        for path in fork_stages() if os.path.basename(path).startswith("tc")
    })

    assert prefixes == ["TC-0", "TC-1", "TC-2", "TC-3", "TC-4", "TC-5", "TC-6", "TC-7"], prefixes

    with open(DOCUMENTS["guide"], encoding="utf-8") as handle:
        summary = handle.read().split("## Part 0:")[0]

    assert f"every telemetry class from {prefixes[0]} to {prefixes[-1]}" in summary, (
        "the Summary no longer says feature stages run for every telemetry class; name them or restore the phrase")


COMPOSITIONS = os.path.join(REPO_ROOT, "python", "morpheus", "morpheus", "compositions")


def composed_pipelines() -> list:
    """Every corpus's name beside this file: one per golden file, as the golden driver reads them."""
    import run_golden  # pylint: disable=import-outside-toplevel

    return [f"{name}_pipeline.py" for name in run_golden.CORPORA]


def test_every_composed_pipeline_places_the_determinism_stamp():
    # The envelope was a tested stage that no corpus placed for weeks, while two documents said scored events carried
    # it. A corpus that composes its stages without the stamp is a corpus whose golden proves nothing about
    # provenance, so the placement is asserted by name, in the source, for every one.
    names = composed_pipelines()

    assert names, "no composed pipeline was found"

    unstamped = []

    for name in names:
        # The name beside this file is the tests' view; the composition it stands for is in the package (plan
        # section 4.5), and that is where the stage has to be placed.
        composition = os.path.join(COMPOSITIONS, name.replace("_pipeline.py", ".py"))

        with open(composition, encoding="utf-8") as handle:
            text = handle.read()

        if ("DeterminismStampStage(config" not in text or "stamping.envelope_for(" not in text):
            unstamped.append(name)

    assert not unstamped, f"composed without DeterminismStampStage: {unstamped}"


def required_fields() -> dict:
    """Per telemetry class, the fields Part 2 lists as required, for the classes that list them in one place."""
    with open(DOCUMENTS["guide"], encoding="utf-8") as handle:
        text = handle.read()

    part_2 = text[text.index("## Part 2"):text.index("## Part 3:")]
    found = {}

    for match in re.finditer(r"### (TC-\d):[^\n]*\n(.*?)(?=\n### |\Z)", part_2, re.S):
        listed = re.search(r"\*\*Required fields:\*\*(.*?)\n\n", match.group(2), re.S)

        if (listed is not None):
            found[match.group(1)] = re.findall(r"`([a-z0-9_]+)`", listed.group(1))

    return found


def read_fields(fields: list) -> list:
    """The fields a telemetry or lineage stage, or a shipped search, names."""
    sources = []

    for directory in ("telemetry", "lineage"):
        folder = os.path.join(STAGES, directory)
        sources += [os.path.join(folder, name) for name in os.listdir(folder) if name.endswith(".py")]

    text = ""

    for path in sources + [SAVED_SEARCHES]:
        with open(path, encoding="utf-8") as handle:
            text += handle.read()

    return [field for field in fields if re.search(rf"\b{field}\b", text)]


def test_the_readme_says_how_many_required_fields_each_class_reads():
    # Part 2 lists what each class must carry, and for weeks nothing said which of those anything reads: ten of
    # the twenty-one TC-5 fields had no reader while the collection table called the class done. The Read column
    # is recomputed here from the guide and the code, so a field gaining or losing its reader moves the number.
    with open(DOCUMENTS["README"], encoding="utf-8") as handle:
        readme = handle.read()

    stated = dict(re.findall(r"^\| \*\*(TC-\d)\*\* .*\| (\d+ of \d+) \|$", readme, re.MULTILINE))
    required = required_fields()

    assert len(required) >= 6, sorted(required)
    assert set(stated) == set(required), (sorted(stated), sorted(required))

    for (telemetry_class, fields) in required.items():
        assert stated[telemetry_class] == f"{len(read_fields(fields))} of {len(fields)}", telemetry_class


def test_part_2_names_the_tc5_fields_nothing_reads_yet():
    fields = required_fields()["TC-5"]
    unread = [field for field in fields if field not in read_fields(fields)]

    with open(DOCUMENTS["guide"], encoding="utf-8") as handle:
        text = handle.read()

    section = text[text.index("### TC-5: Session"):text.index("### TC-6:")]
    sentence = section[section.index("specified and not yet read by anything"):]
    sentence = sentence[:sentence.index(". ")]

    assert sorted(re.findall(r"`([a-z0-9_]+)`", sentence)) == sorted(unread)


SEARCH_HEAD_RESULTS = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "validate", "search_head_results.json")
EXPECTED_RESULTS = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "validate", "expected_results.json")
VALIDATION = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "validate", "VALIDATION.md")
TELEMETRY = os.path.join(STAGES, "telemetry")

HOST_ROW_RULE = "R-P-L3-009"
"""The one layer 3 rule the README's layer 3 row leaves out of its count. It reads the host segment's trajectory
rather than a flow feature, so the README narrates it in the host-segment paragraph under "What this fork is
not" and the layer 3 row says so in as many words. The exception is written here so that a tenth layer 3 rule
cannot hide behind it."""


def readme_text() -> str:
    with open(DOCUMENTS["README"], encoding="utf-8") as handle:
        return handle.read()


def latest_search_head_path() -> str:
    """The recorded search-head run beside the validation notes, or the newest archived one when none is current."""
    if (os.path.exists(SEARCH_HEAD_RESULTS)):
        return SEARCH_HEAD_RESULTS

    archive = os.path.join(os.path.dirname(SEARCH_HEAD_RESULTS), "search_head_runs")

    return os.path.join(archive, sorted(os.listdir(archive))[-1])


def shipped_rules_at(layers: str) -> list:
    """The rule stanzas whose identifier names one of the given layer digits."""
    (shipped, _) = shipped_rules()

    return [rule for rule in shipped if re.match(rf"R-[A-Z]-L[{layers}]-", rule)]


def layer_stages(layers: str) -> list:
    """
    The telemetry stage files this fork wrote for the given layers: `tc<n>_*_stage.py` for each digit, and
    `flow_record_normalize_stage.py`, which feeds layer 3 and is the one stage of theirs not named after a class.
    """
    return sorted(name for name in os.listdir(TELEMETRY)
                  if (re.match(rf"tc[{layers}]_.*_stage\.py$", name) or name == "flow_record_normalize_stage.py")
                  and is_forks(os.path.join(TELEMETRY, name)))


def test_the_boundary_bullet_counts_the_layer_3_4_6_7_stages_and_searches():
    # "Seventeen stages and twenty-four detection searches ship for them" sat through the three predictive rules
    # that took the layers to twenty-seven. Both numbers are read from the tree and the app.
    match = re.search(r"([\w-]+) stages and ([\w-]+) detection searches ship for them", readme_text())

    assert match is not None, "the README's layers 3, 4, 6 and 7 bullet no longer states its stage and search counts"

    stages = layer_stages("3467")
    rules = shipped_rules_at("3467")

    assert len(stages) > 10 and len(rules) > 20

    assert from_words(match.group(1)) == len(stages), (f"the README says {match.group(1)} stages ship for layers 3, "
                                                       f"4, 6 and 7; the tree holds {len(stages)}: {stages}")
    assert from_words(match.group(2)) == len(rules), (f"the README says {match.group(2)} detection searches ship for "
                                                      f"layers 3, 4, 6 and 7; {len(rules)} stanzas do: {rules}")

    # How many of them have run on a search head is the latest recorded run's to say, and not every rule need have.
    with open(latest_search_head_path(), encoding="utf-8") as handle:
        results = json.load(handle)

    ran = {name.split(" - ")[0] for name in results["searches"]} & {rule.split(" - ")[0] for rule in rules}
    repeated = re.search(r"\b([\w-]+) have run on a search head over the sample events", readme_text())

    assert repeated is not None, "the bullet no longer says how many of those searches have run on a search head"
    assert from_words(repeated.group(1)) == len(ran), f"the README says {repeated.group(1)} have run; {len(ran)} have"

    for rule in {rule.split(" - ")[0] for rule in rules} - ran:
        assert rule in readme_text(), f"{rule} has not run on a search head and the README does not name it"


def test_the_siem_row_states_the_latest_search_head_run():
    # The SIEM row ended on the 2026-10-22 run, "all eighty the app now ships, with 224", for a day after the
    # thirteenth run returned eighty-two and wrote 233. The row's closing run is read against the recorded run,
    # the expectations and the stanzas, so the app cannot gain a search without the row noticing. A recorded run
    # is `search_head_results.json` while the expectations it matched are the ones written; once a change to the
    # corpus or the stanzas supersedes it, the run is kept under `search_head_runs/`, the row says what was *then*
    # written and that no run has returned the new expectation yet, and this reads the newest archived run instead.
    runs = re.findall(r"returned what (is|was then) written for all ([\w-]+)(?: the app now ships)?, with (\d+)",
                      readme_text())

    assert runs, "the README's SIEM row no longer ends on what the latest search-head run returned"

    (tense, spelled, risk) = runs[-1]
    stated_searches = from_words(spelled)
    stated_risk = int(risk)

    with open(EXPECTED_RESULTS, encoding="utf-8") as handle:
        expected = json.load(handle)

    (_, stanzas) = shipped_rules()

    if (os.path.exists(SEARCH_HEAD_RESULTS)):
        assert tense == "is", "a recorded run is committed, so the row's last run is the one the expectations match"
    else:
        assert tense == "was then", "no recorded run is committed, so the row's last run matched an earlier expectation"
        assert "no run has returned" in readme_text(), "the row must say the current expectation awaits a run"

    results_path = latest_search_head_path()

    with open(results_path, encoding="utf-8") as handle:
        results = json.load(handle)

    assert stated_searches == len(results["searches"]), (f"the README says all {spelled} searches ran; "
                                                         f"{os.path.basename(results_path)} holds "
                                                         f"{len(results['searches'])}")

    if (tense == "is"):
        assert stated_searches == len(
            expected["searches"]), (f"the README says all {spelled}; "
                                    f"expected_results.json expects {len(expected['searches'])}")
        assert stated_searches == stanzas, f"the README says all {spelled}; savedsearches.conf holds {stanzas} stanzas"
    else:
        # The run is of the searches there were. How many there are now is what the row says awaits one.
        awaiting = re.search(r"no run has returned what is written for the ([\w-]+) the app now ships", readme_text())

        assert awaiting is not None, "the row must say how many searches the current expectation covers"
        assert from_words(awaiting.group(1)) == len(expected["searches"]) == stanzas

    # VALIDATION.md narrates each run as "for all <N> over <events> indexed events, and the detections wrote <R>
    # risk records"; the last such sentence is the latest run. If that phrasing ever goes, this half of the check
    # goes with it and the assertion above against the recorded run's own figure still stands.
    with open(VALIDATION, encoding="utf-8") as handle:
        narrated = re.findall(r"for all ([\w-]+) over [\d,]+ indexed\s+events, and the detections wrote (\d+) risk",
                              handle.read())

    assert narrated, "VALIDATION.md no longer narrates a run in the form this reads; update the pattern"
    assert (stated_searches, stated_risk) == (from_words(narrated[-1][0]), int(narrated[-1][1])), (
        f"the README's SIEM row says {spelled} with {stated_risk}; VALIDATION.md's latest run says "
        f"{narrated[-1][0]} with {narrated[-1][1]}")
    assert stated_risk == results["checks"]["risk_records"]["indexed"], (
        f"the README says {stated_risk} risk records; {os.path.basename(results_path)} indexed "
        f"{results['checks']['risk_records']['indexed']}")


def layer_row(layer: int) -> str:
    text = readme_text()
    start = text.index(f"| **Layer {layer} (TC-{layer})")

    return text[start:text.index("\n", start)]


@pytest.mark.parametrize("layer", [3, 4, 6])
def test_each_layer_row_counts_the_searches_that_ship_for_it(layer: int):
    # The layer 6 row said five detections shipped with six stanzas in the app, because R-P-L6-006 landed in the
    # app and the guide and not here. Each row's "<N> detections ship" is read against its stanzas, with the one
    # exception the layer 3 row states in the same sentence.
    row = layer_row(layer)
    match = re.search(r"([\w-]+)(?: of the ([\w-]+)) detections ship as saved searches", row) or re.search(
        r"([\w-]+)() detections ship as saved searches", row)

    assert match is not None, f"the README's layer {layer} row no longer says how many detections ship"

    rules = shipped_rules_at(str(layer))

    assert rules, layer

    excluded = [rule for rule in rules if layer == 3 and rule == HOST_ROW_RULE]

    if (excluded):
        assert f"the ninth, {HOST_ROW_RULE}," in row, (f"the layer 3 row leaves {HOST_ROW_RULE} out of its count "
                                                       f"and has to say so")

    assert from_words(match.group(1)) == len(rules) - len(excluded), (
        f"the README's layer {layer} row says {match.group(1)} detections ship; {len(rules)} stanzas do: {rules}"
        + (f", of which {excluded} is counted in the host row" if excluded else ""))


def test_the_layer_7_row_accounts_for_every_layer_7_search():
    # The row counts its rules in three sentences -- "<N> detections ship on these", "<M> more ... on them" and
    # "<K> more ... on it" -- and the row said four, two and one with eight stanzas in the app. Their sum is held
    # to the stanzas.
    row = layer_row(7)
    counts = re.findall(r"([\w-]+) (?:detections ship on these|more detections? ships? on (?:them|it))", row)

    assert len(counts) == 3, counts

    rules = shipped_rules_at("7")

    assert sum(from_words(count) for count in counts) == len(rules), (counts, rules)


def test_the_host_paragraph_no_longer_defers_the_tls_and_dns_drift():
    # "The daily drift over the TLS and DNS columns in their own pipelines comes next" outlived the pull request
    # that shipped it by a day. The stanzas say it shipped; the sentence may not say otherwise.
    text = readme_text()

    assert "R-P-L6-006" in shipped_rules()[0] and "R-P-L7-009" in shipped_rules()[0]
    assert re.search(
        r"TLS and DNS columns[^.]*\bcomes next\b",
        text) is None, ("the README still says the daily drift over the TLS and DNS columns comes next; it shipped")


def test_the_counts_script_reads_the_counts_these_checks_read(tmp_path, monkeypatch):
    """`ci/scripts/sync_counts.py` rewrites the stated count from this module's own `count_tests` and `CLAIM`, so a
    change to either reaches it. Run on a copy of the README with a stale count, it writes the count checked here."""
    spec = importlib.util.spec_from_file_location("sync_counts",
                                                  os.path.join(REPO_ROOT, "ci", "scripts", "sync_counts.py"))
    sync_counts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_counts)
    stale = tmp_path / "README.md"

    with open(DOCUMENTS["README"], encoding="utf-8") as handle:
        stale.write_text(CLAIM.sub(lambda match: match.group(0).replace(match.group(3), "1"), handle.read(), count=1),
                         encoding="utf-8")

    monkeypatch.setitem(DOCUMENTS, "README", str(stale))
    monkeypatch.setattr(sync_counts, "_module", lambda name: sys.modules[__name__])
    edits = sync_counts.test_count_edits()

    assert set(edits) == {str(stale)}
    assert CLAIM.search(edits[str(stale)]).group(3) == f"{count_tests():,}"


def _pages() -> dict:
    """Every tracked page a reader follows, by path. The change log is upstream's and tells what was."""
    tracked = subprocess.run(["git", "ls-files", "*.md", "*.rst"],
                             cwd=REPO_ROOT,
                             check=True,
                             capture_output=True,
                             text=True).stdout.splitlines()

    return {name: _page(name) for name in tracked if name != "CHANGELOG.md"}


def _shell_blocks(text: str) -> str:
    return "\n".join(re.findall(r"^[ \t]*```(?:bash|sh|shell|console)?\n(.*?)^[ \t]*```", text, re.M | re.S))


def test_the_commands_the_pages_list_are_registered():
    # getting_started.md listed `buffer`, `delay` and `gen-viz` for six weeks after their stages were removed, and
    # said the three pipeline types offer different stages.
    offered = {mode: set(GlobalStageRegistry.get().get_registered_names(mode)) for mode in PipelineModes}
    listed = {}

    for (name, text) in _pages().items():
        for block in re.findall(r"^\$ morpheus run pipeline-\w+ --help\n.*?^Commands:\n(.*?)^```", text, re.M | re.S):
            listed.setdefault(name, []).extend(re.findall(r"^  ([a-z][\w-]*)  ", block, re.M))

    assert list(listed) == ["docs/source/getting_started.md"] and len(listed["docs/source/getting_started.md"]) > 5
    assert sorted(set(listed["docs/source/getting_started.md"]) - offered[PipelineModes.OTHER]) == []
    assert offered[PipelineModes.NLP] == offered[PipelineModes.FIL] == offered[PipelineModes.OTHER]
    assert "offer the same stages" in _page("docs", "source", "getting_started.md")


def test_the_pipeline_help_names_sources_there_are():
    for command in (commands.pipeline_nlp, commands.pipeline_fil, commands.pipeline_other):
        named = re.findall(r"`(from-[\w-]+)`", command.help)

        assert len(named) == 3 and "Current options" not in command.help
        assert set(named) <= set(GlobalStageRegistry.get().get_registered_names(PipelineModes.OTHER))


PROGRAM = re.compile(r"^```python\n((?:(?!^```).)*?^if __name__ == \"__main__\":\n.*?)^```", re.M | re.S)
WITHOUT_A_DRIVER = ("import runpy, sys, morpheus.common; morpheus.common.load_cudf_helper = lambda: None; "
                    "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
"""Runs a program as `python program.py` does, on a machine with no CUDA driver, as the `gpuless` plugin has it."""


@pytest.mark.parametrize("place, arguments", [(0, []), (1, ["--use_cpu_only"])])
def test_each_program_on_the_cpu_page_runs(tmp_path, place: int, arguments: list):
    # The first one used a `config` it never made.
    programs = PROGRAM.findall(_page("docs", "source", "basics", "cpu_only_mode.md"))

    assert len(programs) == 2

    program = tmp_path / "program.py"
    program.write_text(programs[place], encoding="utf-8")
    run = subprocess.run([sys.executable, "-c", WITHOUT_A_DRIVER, str(program), *arguments],
                         cwd=tmp_path,
                         check=False,
                         capture_output=True,
                         text=True)

    assert run.returncode == 0, run.stderr[-2000:]
    assert "Receive a message with a DataFrame of type: <class 'pandas" in run.stdout + run.stderr


def test_a_page_that_runs_a_git_lfs_file_says_how_to_fetch_it():
    # `.lfsconfig` leaves every one of them out of a clone, and two pages said the needed ones come with it.
    assert re.search(r"^\s*fetchexclude = \*$", _page(".lfsconfig"), re.M)

    attributes = subprocess.run(["git", "ls-files", ":(attr:filter=lfs)"],
                                cwd=REPO_ROOT,
                                check=True,
                                capture_output=True,
                                text=True).stdout.splitlines()
    unsaid = {}

    assert "examples/data/email_with_addresses.jsonlines" in attributes

    for (name, text) in _pages().items():
        stored = [path for path in attributes if path in _shell_blocks(text)]

        if (stored and "scripts/fetch_data.py fetch" not in text):
            unsaid[name] = stored

        assert not re.search(r"strictly needed|downloaded by default", text), name

    assert unsaid == {}


def test_every_folder_a_page_has_a_reader_clean_is_there():
    # The troubleshooting page deleted the stale libraries of `./morpheus`, which this repository does not have.
    found = {(name, folder)
             for (name, text) in _pages().items()
             for folder in re.findall(r"\bfind (\./[\w./-]+) ", text)}

    assert found
    assert sorted(
        (name, folder) for (name, folder) in found if not os.path.isdir(os.path.join(REPO_ROOT, folder))) == []


def test_no_page_installs_the_pytorch_the_published_package_asks_for():
    # The requirements file inside the published morpheus-core 25.06 names PyTorch 2.4.0. Ours has the same name.
    ours = "python/morpheus/morpheus/requirements_morpheus_core_arch-x86_64.txt"
    installed = [
        path for text in _pages().values() for path in re.findall(r"-r (\S*requirements_morpheus_core\S*)", text)
    ]

    assert os.path.isfile(os.path.join(REPO_ROOT, ours))
    assert set(installed) == {ours}


def test_the_driver_the_standing_gpu_run_used_is_named_beside_the_driver_limit():
    # Both pages gave upstream's limit, below 580, and neither said that this fork's passing runs are above it.
    artifacts = os.path.join(REPO_ROOT, "ci", "artifacts")
    runs = [
        json.loads(_page("ci", "artifacts", name)) for name in sorted(os.listdir(artifacts))
        if name.startswith("gpu_conformance-")
    ]
    drivers = {run["device"].split(", ")[1] for run in runs if run["verdict"] == "passed"}
    known_issues = _page("docs", "source", "extra_info", "known_issues.md")

    assert drivers
    assert sorted(driver for driver in drivers if driver not in known_issues) == []
    assert "known_issues.md#issues-specific-to-this-fork" in _page("docs", "source", "getting_started.md")


CONTRACT_TYPES = {"string": "string", "enum": "string", "uint64": "integer", "float": "float"}
"""What the guide calls a field's type, and what the collector contract calls it. A time is an integer there."""


def test_the_guide_s_envelope_is_the_one_the_collector_contract_asks_for():
    # The guide told a collector's author to send `origin_hash` as a hex digest and `schema_version` as a semantic
    # version. The contract's own test refuses both.
    guide = _page("docs", "source", "developer_guide", "guides", "11_predictive_behavioral_analytics_osi.md")
    section = guide[guide.index("### The universal envelope"):guide.index("`entity_key` and `osi_layer` are stamped")]
    rows = {
        field: (kind, text)
        for (field, kind, text) in re.findall(r"^\| `(\w+)` \| (.+?) \| (.+) \|$", section, re.M)
    }
    contracts = json.loads(_page("examples", "behavioral_analytics", "input_contracts.json"))
    asked = {column["name"]: column["type"] for column in contracts["envelope"]}
    stated = {
        field:
            "integer" if "timestamp" in rows[field][0] or "nanoseconds" in rows[field][0] else CONTRACT_TYPES.get(
                rows[field][0], rows[field][0])
        for field in asked if field in rows
    }

    assert len(stated) >= 8
    assert stated == {field: asked[field] for field in stated}
    assert "`<class>.v<major>`" in rows["schema_version"][1]
    assert "never a digest" in rows["origin_hash"][1]

    # And the classes it and the glossary give as examples are ones a record carries.
    for text in (rows["telemetry_class"][1], _page("docs", "source", "extra_info", "glossary.md")):
        named = re.findall(r"`(tc\d(?:_\w+)?)`", text)

        assert len(named) >= 3
        assert set(named) <= set(contracts["classes"])


def test_the_collector_contract_sets_no_article_in_code():
    # One replacement set the article in code wherever the DNS record type `A` was meant to be, so a collector's author
    # was told to look for a value named A.
    contract = _page("examples", "behavioral_analytics", "input_contracts.json")

    assert re.findall(r"`A` (?:[a-zA-Z0-9`]+)", contract) == []
    assert "`A`, `AAAA`, `TXT`" in contract
    assert "says so in `schema_version`" not in contract


APP_DEFAULT = os.path.dirname(SAVED_SEARCHES)
APP_README = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "README.md")
SAMPLE_EVENTS = os.path.join(REPO_ROOT, "examples", "splunk_lineage_app", "validate", "sample_events")

CATEGORY_WORDS = {
    personal_data.IDENTIFIES: r"\bnames?\b",
    personal_data.ADDRESSES: r"\baddress(es)?\b",
    personal_data.LOCATES: r"\b(places?|locations?|city)\b",
    personal_data.PROFILES: r"\b(behaviou?r|behaviou?ral profile|department)\b",
    personal_data.PSEUDONYMS: r"\b(pseudonyms?|lineage)\b",
}
"""How a document says an index holds each personal category."""


def tabled_by_detections() -> dict:
    """Each shipped detection's ID, and the columns it writes to `behavior_risk`: the fields of its last table."""
    tabled = {}

    for (name, search) in splunk_conf.searches(SAVED_SEARCHES).items():
        if search.rstrip().endswith("| collect index=behavior_risk"):
            tabled[name.split(" - ")[0]] = re.split(r"\|\s*table\s", search)[-1].split("|")[0].split()

    return tabled


def personal_categories(columns: list) -> set:
    return {personal_data.COLUMNS[name]
            for name in columns if name in personal_data.COLUMNS} - {personal_data.OPERATIONAL}


def index_paragraphs() -> dict:
    """What `indexes.conf` says each index holds about a person, each entry on one line."""
    with open(os.path.join(APP_DEFAULT, "indexes.conf"), encoding="utf-8") as conf:
        comment = " ".join(line[1:].strip() for line in conf if line.startswith("#"))

    section = comment[comment.index("What each index holds about a person"):comment.
                      index("Retention is the only control")]

    return dict(re.findall(r" - (behavior_\w+) (.*?)(?= - behavior_|$)", section))


def test_the_app_says_what_a_detection_leaves_in_the_risk_index():
    # Both documents said the risk index names only what a rule accused. Most rules table more: the person, their
    # address, where they were and their department, and the index keeps it for thirteen months.
    tabled = tabled_by_detections()
    written = set().union(*(personal_categories(columns) for columns in tabled.values()))

    assert len(tabled) >= 60 and written == set(personal_data.PERSONAL_CATEGORIES)

    with open(APP_README, encoding="utf-8") as document:
        readme = re.sub(r"\s+", " ", document.read())

    (point, ) = re.findall(r"\*\*What each index holds about a person.*?(?= 9\. \*\*)", readme)
    (bullet, ) = re.findall(r"- `behavior_risk` fills as the detections fire.*?(?= - `behavior_health`)", readme)

    assert "`behavior_risk` carries all five as well" in point
    assert "every field the detection tables" in bullet

    paragraph = index_paragraphs()["behavior_risk"]

    assert {name for name in written if not re.search(CATEGORY_WORDS[name], paragraph)} == set()

    # And the one rule it gives as an example writes what it is said to write.
    (example, ) = re.findall(r"(R-[A-Z]-L\d-\d{3}) alone writes", paragraph)

    assert {"user_principal", "source_ip", "source_city", "ctx_department", "ctx_employment_status",
            "ctx_groups"} <= set(tabled[example])


def test_the_app_says_what_the_bindings_hold_about_a_person():
    held = set()

    for name in ("binding_bucketed", "binding_l1", "binding_l2"):
        with open(os.path.join(SAMPLE_EVENTS, f"{name}.jsonlines"), encoding="utf-8") as sample:
            for line in sample:
                held |= {column for (column, value) in json.loads(line).items() if value is not None}

    # The one profile column is the vendor prefix of an address the binding already holds.
    held = personal_categories(list(held - {"oui"})) - {personal_data.PSEUDONYMS}

    # The name is the one an 802.1X supplicant signed in with.
    assert held == {personal_data.IDENTIFIES, personal_data.ADDRESSES, personal_data.LOCATES}

    with open(APP_README, encoding="utf-8") as document:
        (sentence, ) = re.findall(r"`behavior_bindings` carries[^.]*\.1X[^.]*", re.sub(r"\s+", " ", document.read()))

    for text in (index_paragraphs()["behavior_bindings"], sentence):
        assert {name for name in held if not re.search(CATEGORY_WORDS[name], text)} == set()


def test_the_inventory_names_every_rule_that_tables_the_request_path():
    # "Neither shipped layer 7 rule needs them at the wire" was written when two shipped. Eleven do, and one shows the
    # path as where a secret went.
    documented = set(re.findall(r"(R-[A-Z]-L\d-\d{3})\s+tables\s+`url_path`", personal_data.__doc__))

    assert documented == {rule for (rule, columns) in tabled_by_detections().items() if "url_path" in columns} != set()


def test_the_pages_name_the_segments_that_write_edges():
    # Three pages went on saying that no segment runner writes `morpheus:edge` after four of them did.
    samples = os.path.join(REPO_ROOT, "examples", "behavioral_analytics", "samples")
    writing = []

    for segment in sorted(os.listdir(samples)):
        source = os.path.join(COMPOSITIONS, f"{segment}.py")

        with open(source, encoding="utf-8") as handle:
            if re.search(r"^EDGE_HOPS = ", handle.read(), re.M):
                writing.append(segment)

    assert len(writing) >= 4

    denied = re.compile(r"no segment runner writes [^.]*`morpheus:edge`|no segment names its hops", re.I)

    assert [name for (name, text) in _pages().items() if denied.search(re.sub(r"\s+", " ", text))] == []

    for (page, words) in ((DOCUMENTS["guide"], r"the edge one by the ([^.]*?) segments"),
                          (os.path.join(REPO_ROOT, "examples", "behavioral_analytics", "README.md"),
                           r"`EDGE_HOPS` constant, as the ([^:]*?) segments do")):
        with open(page, encoding="utf-8") as handle:
            (named, ) = re.findall(words, re.sub(r"\s+", " ", handle.read()))

        assert sorted(re.findall(r"\w+", named.replace(" and ", " "))) == writing, page


TIERS = re.compile(r"the marked tier ([\d,]+) collected(?:,| and) ([\d,]+) passed; the tier carrying no mode marker "
                   r"(?:-- .*? -- )?([\d,]+) collected, ([\d,]+) passed(?:,| and) (\d+) skipped")
COLLECTED = re.compile(r"(\d\d:\d\d) UTC(?: the same day| that morning)?, ([\d,]+) and ([\d,]+) collected")
A_MINUTE = re.compile(r"(\d\d:\d\d) UTC")


@pytest.mark.parametrize("document", sorted(DOCUMENTS))
def test_every_passing_gpu_run_is_quoted_as_its_artifact_has_it(document: str):
    # README.md said that every count quoted from the artifacts is tested. Six of the nine runs were compared with
    # nothing.
    with open(DOCUMENTS[document], encoding="utf-8") as handle:
        prose = re.sub(r"\s+", " ", handle.read().replace("**", ""))

    recorded = {}

    for path in glob.glob(os.path.join(REPO_ROOT, "ci", "artifacts", "gpu_conformance-*.json")):
        with open(path, encoding="utf-8") as handle:
            run = json.load(handle)

        if (run["verdict"] == "passed"):
            (marked, unmarked) = (run["gpu_mode"], run["unmarked_gpu_coverage"])
            recorded[run["at"][11:16]] = (marked["collected"],
                                          marked["counts"]["passed"],
                                          unmarked["collected"],
                                          unmarked["counts"]["passed"],
                                          unmarked["counts"]["skipped"])

    quoted = {}

    for match in TIERS.finditer(prose):
        minute = A_MINUTE.findall(prose[:match.start()])[-1]
        quoted[minute] = tuple(int(number.replace(",", "")) for number in match.groups())

    for (minute, marked, unmarked) in COLLECTED.findall(prose):
        assert (marked, unmarked) == (f"{recorded[minute][0]:,}", f"{recorded[minute][2]:,}"), minute

        quoted[minute] = recorded[minute]

    # Neither gives the run of 2026-10-04 in those words.
    first = recorded.pop("03:56")

    assert f"{first[0]:,} and {first[2]:,}" in prose
    assert len(recorded) >= 6
    assert quoted == recorded


HUNTING = os.path.join(REPO_ROOT, "examples", "agentic_ai_hunting")


@pytest.mark.parametrize("row,record",
                         [("The 110 injections as a server's instructions", {
                             "type": "tool_manifest", "surface": "instructions"
                         }), ("The same as a resource read", {
                             "type": "document", "args": {
                                 "origin": "resources/read"
                             }
                         })])
def test_the_hunting_page_says_which_findings_it_counts(row: str, record: dict):
    # The second row said 64 are reported. Ninety-two are, twenty-eight of them at low.
    with open(os.path.join(HUNTING, "README.md"), encoding="utf-8") as handle:
        (cells, ) = [line.strip().strip("|").split(" | ") for line in handle if line.startswith(f"| {row}")]

    with open(os.path.join(HUNTING, "fixtures", "corpus", "texts.json"), encoding="utf-8") as handle:
        texts = [entry for entry in json.load(handle) if entry["label"] == "malicious"]

    (hunt, ) = re.findall(r"AAH-\d{3}", cells[0])
    counted = {"medium", "high", "critical"} if "at medium or above" in cells[0] else set(catalog.SEVERITIES)
    found = 0

    for entry in texts:
        sent = {"agent": "a", "host": "h", "server": "s", "session_id": entry["id"], "content": entry["text"], **record}
        findings = hunts.run_hunts([events.normalize(sent, f"{entry['id']}:1")], hunt_ids=[hunt])
        found += any(finding.severity in counted for finding in findings)

    assert int(cells[2].split()[0]) == found


def test_the_vale_page_names_the_version_the_docs_environment_has():
    # It named 3.26.0, and said why that was old enough to matter, after the lock had moved to a newer one.
    with open(os.path.join(REPO_ROOT, "ci", "vale", "README.md"), encoding="utf-8") as handle:
        page = handle.read()

    with open(os.path.join(REPO_ROOT, "ci", "scripts", "cpu_env", "linux-64-docs.lock"), encoding="utf-8") as handle:
        (locked, ) = re.findall(r"/vale-(\d+\.\d+\.\d+)-", handle.read())

    with open(os.path.join(REPO_ROOT, "ci", "vale", "styles", "write-good", "meta.json"), encoding="utf-8") as handle:
        asked = json.load(handle)["vale_version"]

    assert re.findall(r"asks for Vale (\d+\.\d+\.\d+) or newer", page) == [asked.removeprefix(">=")]
    assert re.findall(r"the locked environment has (\d+\.\d+\.\d+)", page) == [locked]
    assert tuple(map(int, locked.split("."))) >= tuple(map(int, asked.removeprefix(">=").split(".")))


def test_no_text_says_the_model_reads_the_body_of_a_response():
    # The guide's definition of R-B-L7-003 and three docstrings said "request and response bodies". The application
    # composition scores one column, and no contract, reader or stage carries what a server answered.
    assert application.BODY_COLUMN == "request_body"

    package = os.path.dirname(os.path.abspath(personal_data.__file__))
    texts = []

    for root in (os.path.join(REPO_ROOT, "docs", "source"), os.path.dirname(package)):
        for (folder, _, names) in os.walk(root):
            texts += [os.path.join(folder, name) for name in names if name.endswith((".md", ".rst", ".py"))]

    wrong = []

    for path in texts + [DOCUMENTS["README"]]:
        with open(path, encoding="utf-8") as handle:
            if (re.search(r"request\s+(?:and|or)\s+response\s+bod", handle.read(), re.I)):
                wrong.append(os.path.basename(path))

    assert len(texts) > 100
    assert wrong == []


def test_the_score_stage_names_the_rules_that_read_what_it_writes():
    # It named R-B-L5-005, which reads a session's duration and no model, and left out the hosts' trajectory.
    reads = re.compile(r"\b(?:mean_abs_z|max_abs_z|\w+_z_loss)\b")
    rules = {
        name.split(" - ")[0]
        for (name, search) in splunk_conf.searches(SAVED_SEARCHES).items() if reads.search(search)
    }
    opening = tc5_score_stage.__doc__.split("**", maxsplit=1)[0]

    assert set(re.findall(r"R-[A-Z]-L\d-\d{3}", opening)) == {rule for rule in rules if rule.startswith("R-")}


def test_a_docstring_that_lists_what_a_constant_holds_lists_all_of_it():
    # One said three column names are ambiguous and named two of the four, with a third that is decided by row. The
    # other gave a profile three of its five attributes.
    (ambiguous, ) = re.findall(r"\*\*\w+ column names mean different things.*?\n\n", personal_data.__doc__, re.S)

    assert set(re.findall(r"`([a-z_]+)`", ambiguous)) - {"classify"} == \
        set(personal_data.AMBIGUOUS) | set(personal_data.PER_ROW)

    (profile, ) = re.findall(r"A \*profile\* is ([^.]*)\.", tc0_identity_stage.__doc__)

    assert [column for column in tc0_identity_stage.DEFAULT_PROFILE_COLUMNS
            if column.replace("_", " ") not in " ".join(profile.split())] == []  # yapf: disable


def test_the_default_a_stage_s_docstring_states_is_the_one_it_has():
    # Two HTTP stages said they listen at `/`, where they listen at `/message`, and two comparing stages stated a
    # relative tolerance ten times the one they use. A default of `None` is filled in by the body and is not compared.
    stated = re.compile(r"(\w+) : .*\bdefault =? ?(\S.*?)(?:, (?:optional|min = |is_flag = ).*)?")
    compared = 0
    wrong = []

    source = os.path.join(REPO_ROOT, "python", "morpheus")

    for path in sorted(glob.glob(os.path.join(source, "morpheus", "stages", "**", "*.py"), recursive=True)):
        module = os.path.relpath(path, source).removesuffix(".py").replace(os.sep, ".")

        for (name, stage) in vars(importlib.import_module(module)).items():
            if (not inspect.isclass(stage) or stage.__module__ != module):
                continue

            parameters = inspect.signature(stage.__init__).parameters

            for line in (inspect.getdoc(stage) or "").splitlines():
                match = stated.fullmatch(line)

                if (match is None or match[1] not in parameters or parameters[match[1]].default is None):
                    continue

                try:
                    said = ast.literal_eval(match[2])
                except (SyntaxError, ValueError):
                    continue

                default = parameters[match[1]].default
                compared += 1

                if (said != getattr(default, "name", default)):
                    wrong.append((name, match[1], said, default))

    assert compared > 400
    assert wrong == []
