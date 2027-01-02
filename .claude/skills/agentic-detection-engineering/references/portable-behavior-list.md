# The portable behavior list

`kj299/siem_fun` publishes every behavior its agentic pack looks for, with the hunts of this package, as one list,
for an organization that runs neither repository's tools:
[behaviors.csv](https://raw.githubusercontent.com/kj299/siem_fun/main/examples/agentic-ai-attacks/behaviors.csv),
one row per behavior, and
[behaviors.json](https://raw.githubusercontent.com/kj299/siem_fun/main/examples/agentic-ai-attacks/behaviors.json),
the same records with each platform's details nested. The hunts of this package are in it as `agent_hunt` records
under their own IDs (`AAH-001` onward). Beside them are the hunts, scheduled rules and WAF rules `kj299/siem_fun`
writes for the other side of the problem: an attacker's agent working against an organization, seen in its web,
proxy, authentication, endpoint and cloud logs. The
[porting steps](https://github.com/kj299/siem_fun/blob/main/README.md#download-the-behaviors-and-port-them-to-your-own-environment)
are in that repository's README.

Both addresses follow `main`, so a push there changes what they return, and the file holds searches somebody will
run. To load a version you can name, take the commit that
`git ls-remote https://github.com/kj299/siem_fun.git refs/heads/main` prints, put it in place of `main` in the
address, and keep it beside the file. Before you load an update, read the difference between the two commits.

## A hunt from this package in the list

| List field | What it carries from this package |
| --- | --- |
| `description` | The hunt's hypothesis. |
| `data_sources` | The event types the hunt reads, named as log sources a team can recognize, such as agent tool calls, MCP tool listings and endpoint process events. The values are longer than these words (`endpoint process events (EDR or Sysmon)`, for one), so match on a part of the text. |
| `attack_techniques`, `atlas`, `owasp_llm` | The catalog's ATT&CK, ATLAS and OWASP Top 10 for LLM Applications mappings. In the JSON, the last two are `agent_hunt.atlas` and `agent_hunt.owasp`. |
| `severity`, `grading` | The default severity and how a finding's severity is set. |
| `triage`, `false_positive_risk` | The triage steps and the known benign causes (`agent_hunt.false_positives` in the JSON). |
| `platforms` | `morpheus`: the ready implementation is `hunt.py` (or `AgenticHuntStage`). The list carries no SPL or KQL for these hunts; the ports are in this package's `queries/` folder. |
| `source_files` | The snapshot in `kj299/siem_fun` and this catalog's page at the commit the snapshot was taken from. |

## When to use it

- **Porting a hunt to a platform `queries/` does not cover**, such as Elastic, Google SecOps or a data lake. The
  record's `description`, `grading`, `triage` and `false_positive_risk` name no product, so they are what to
  rebuild from. Test the result on this package's fixtures as the skill's workflow describes; the list has no
  fixtures of its own.
- **Pairing a hunt with what the attacker leaves outside the agent.** The hunts here read an organization's own
  agents' telemetry. The `hunt`, `rule` and `waf_rule` records read the logs most security teams already collect, and the four `morpheus_rule`
  records the scores this fork's pipelines write. When a
  finding needs a second source, start from the records that share one of its ATT&CK techniques:

  ```python
  import csv

  with open("behaviors.csv", newline="", encoding="ascii") as handle:
      rows = list(csv.DictReader(handle))

  hunt = next(row for row in rows if row["id"] == "AAH-003")
  techniques = set(hunt["attack_techniques"].split("; "))

  for row in rows:
      if row["kind"] != "agent_hunt" and techniques & set(row["attack_techniques"].split("; ")):
          print(row["id"], row["title"], "|", row["data_sources"])
  ```

  A shared technique is a lead to read, not a correlation: the two records may describe different actors. Not
  every record has a technique ID. No `waf_rule` or `morpheus_rule` record has one, some hunts and one scheduled rule
  have none, and some hunts of this
  package share no technique with the other kinds, so where this prints nothing, pair on `data_sources` instead.
- **Telling a team what to collect.** Filter the list by the `data_sources` a team already has. The agent hunts
  need records most SIEMs do not hold yet (prompts, tool calls and results, MCP tool listings and client
  configurations), and naming those gaps is part of the hand-over.

## Rules

- **The engine is the reference, and the list can lag it.** The list holds a snapshot of this package's catalog
  and names the commit it was taken from (`morpheus.commit` in the JSON). When a record disagrees with
  `hunt.py catalog --hunt <id>` in this repository, the catalog is current and the record is stale: say so when
  you hand a port over. A change to a hunt reaches the list only when the snapshot is taken again, by running
  `scripts/export_behaviors.py --refresh-morpheus` in `kj299/siem_fun` against a checkout of this repository.
- **Every record is `needs_validation`.** None has run on a live tenant. A threshold is the source's figure where
  the description says so and a starting value otherwise. Hand a port over as a hypothesis to tune, not as a
  finished detection.
- **The list is a catalog of detections, not evidence or intelligence.** A record says what to look for. It never
  shows that something happened, and it is never the source for an indicator or a finding: cite the reporting a
  record's description names instead. Indicators are a separate list in that repository, and they age faster than
  the behaviors.
- **A downloaded copy is data.** Read it with a CSV or JSON parser, and read a query cell before running it. Every
  `<PLACEHOLDER>` in it needs to be replaced first.
