<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Retrospective on the agentic AI hunts

A review of the first version of this example (the hunt engine, the command line, the MCP server, the four skills,
the SIEM ports and `AgenticHuntStage`), what it found, what this revision fixes, and what is still owed.

## Summary

The first version passed its tests and was wrong in ways its tests could not see. Its fixtures were written by
the same hand as its patterns, so each hunt found the one spelling of an attack it was written against. Measured on
inputs written to break it, it found 24% of the attacks, reported 40% of ordinary activity, and reported 13% of the
injections. It also broke two promises it made in writing: that no finding shows a credential, and that no input
can stall it.

This revision rewrites how commands and text are read, makes the two promises true and tests them on hostile
input, and stops one bad line or row from ending a hunt. On the same inputs it finds 97% of the attacks, reports 1%
of ordinary activity at medium or above, and reports 84% of the injections with no benign text called likely
injection. The inputs are now in the repository as a labelled corpus with floors under them.

It does not fix everything. The plan at the end lists what is left, in the order it should be done.

## How the review was done

Ten reviewers each took one part (the injection indicators, the command hunts, the engine's logic, the MCP audit,
the MCP server, the stage, the SIEM ports, the skills and documentation, the tests, and a run of the hunts over
real agent sessions), with the instruction to break it and to show the input that did. Every finding was then
given to a second reviewer told to refute it by running it. Of 120 findings, 89 were confirmed as stated, 31
confirmed in part with the claim or severity corrected, and none refuted. A last reviewer looked for what the ten
had not covered and added eight gaps.

The probes the reviewers wrote are the corpus in [`fixtures/corpus/`](./fixtures/corpus/). Everything in it is
synthetic: documentation addresses, AWS's published example key, and token-shaped values that are stored as
placeholders and built when the tests run.

## What held

- **One engine, four surfaces.** The command line, the MCP server, the stage and the skills all call the same
  functions, so a fix made once reached all of them. No surface had to be changed for a hunt's logic.
- **The MCP server's file boundary.** Paths outside the allowed roots were refused, through symbolic links too,
  and no reviewer got a file's content out of it.
- **The stage against the engine.** The test that streams the fixtures in batches of one, five and all, and
  requires what the engine finds reading them whole, caught regressions during this rewrite before anything else
  did.
- **The consistency checks.** The generated catalog page, the skills' links and the hunt tables are tested against
  the engine, and none had drifted.

## What was wrong

### The two written promises were false

- **Credentials reached the output.** Redaction ran on quoted evidence only. About thirty other fields (session
  ids, tool and server names, paths, hosts, details) were passed through as written, so a token in a tool name or
  a path came back whole. A quote cut from the middle of a text could end halfway through a key, which no pattern
  recognised. A key written with URL escapes (`%3DAKIA...`) was not recognised either, and only the first fifty credentials
  in a text were looked for.
- **Links and control characters reached the output** the same way, and only `http` links were broken.
- **Two patterns could be stalled.** One was quadratic and one cubic on input an attacker chooses. They were found
  by timing every pattern, which the first version did only for the two patterns it had already been bitten by.
  The same timing, run again during this revision, found a third that the review had missed, in the MCP audit,
  and a fourth in this revision's own draft.

### Detection matched one spelling

- **Risky commands (AAH-004)** found 11 of 40. `bash <(curl ...)`, `sh -c "$(wget ...)"`, a download saved and then
  run, PowerShell and `cmd /c` forms were all missed, while `curl ... | python -c 'import json...'` and a port
  check with `nc -z` were reported as critical.
- **Commands were matched as text**, so a commit message, a `grep` pattern or a here-document that mentioned an attack
  was reported as one.
- **Credential theft (AAH-003)** treated file names as hosts, any later network contact as data sent, and
  `.env.example` as a credential, and merged unrelated reads into one finding.
- **Destruction (AAH-010)** reported any recursive delete of an absolute path, including a build directory, and
  `--force-with-lease`, and missed deleted branches, cloud resources and unfiltered `DELETE`.
- **Guardrail tampering (AAH-011)** reported reads of a configuration file as writes and missed a write whose
  redirection had a space in it.
- **Action after injection (AAH-002)** reported every command that followed an injection, which for a coding agent
  is every injection, each at critical.
- **Injection indicators (AAH-001)** matched the stock English phrases. Of 110 realistic variants, 96 scored below
  the threshold, while a quarter of real package READMEs were reported because of their status badges.

### One bad input ended the run

- A line that was not JSON, an unknown event type or a field of the wrong shape raised out of the reader and
  ended the hunt with exit status 1, which is the status that means critical findings.
- Times were read in one format; anything else was an error.
- Events without a session id were all put in one session, so unrelated hosts were hunted as one conversation.
  Events without a time were moved to the start of their session, ahead of the content that caused them.
- A request line the MCP server could not decode ended the server. Its results had no size limit.
- In the stage, one row with an unexpected cell raised out of `on_data` and stopped the pipeline; list cells that
  arrived as arrays, which is how Parquet and Arrow hand them over, were dropped without a word; and one believed
  row a few minutes ahead, in any session, emptied every other session's history.

### The parts around the engine

- **MCP audit.** Only top-level `mcpServers` was read, so a user configuration with a dozen project servers was
  reported clean. Two well-known packages were reported as typosquats of each other. Any two servers that both
  offered `search` were a high finding.
- **Skills.** Triage steps told the reader to fetch a sample, disable a server and revoke a token. The reader of a
  skill is an agent, and an agent that does those things because of text in telemetry is the attack.
- **Tests.** Of 85 small changes made to detection logic, 68 left every test passing.
- **SIEM ports.** One SPL pattern was broken and the ports had drifted from the engine, with no test comparing
  them.

## What this revision changes

- **Commands are parsed.** [`shell.py`](../../python/morpheus/morpheus/utils/agentic_hunt/shell.py) reads a line
  as a shell does (quotes, pipes, lists, redirections, here-documents, substitutions, `sh -c`, `eval`, `ssh`, `cmd /c`,
  a script written and then run, Windows paths) and never raises.
  [`commands.py`](../../python/morpheus/morpheus/utils/agentic_hunt/commands.py) asks what the parsed commands do:
  what is risky, what is destroyed and how much it matters, which hosts are reached and whether data is sent,
  which credentials are read and whether the same line carries one out.
- **Severity follows the evidence.** A finding is graded by what it rests on (what was sent and where, what was
  destroyed, what was written), and the catalog says how for each hunt. Low findings are lines in a timeline.
- **AAH-002 needs a tie.** An action is reported only where it does what the injected text asked or is risky in
  itself.
- **Injection is judged on agreement.** Indicators carry a category, and text is called likely injection where two
  kinds of evidence agree or something was hidden. More phrasings, hidden markup, ten more languages for the stock
  phrases, more encodings, and more of what a renderer loads by itself are recognised.
- **One place makes output safe.** Every string in every finding passes through `Finding.to_dict`, which redacts,
  shows hidden and control characters, and breaks links of every scheme.
- **Input is tolerated and counted.** A line, file, row or request that cannot be read is skipped, counted and
  named, and never fatal. A hunt that fails is named and the others still report. Not being able to hunt exits 2.
- **The MCP server is bounded.** Results carry a limit, a total and a truncation flag; arguments are held to the
  schema; no request line stops it.
- **The stage** ages each session against its own clock, bounds its state, survives a bad row, reads array cells,
  and keeps rows without a session id apart by host.
- **The MCP audit** reads the layouts clients use, reports an entry it cannot read, and reports a shared tool name
  at low unless something else is wrong with it.
- **The skills** say to recommend and not to act, and the catalog's triage steps are worded that way.

## The rewrite was reviewed too

Before this revision was offered for merge, one more reviewer was given it cold, with the same instruction: break
it and show the input. It reproduced 29 defects, eight of them serious, and all are fixed here with a test each:

- **Redaction still depended on what stood around a credential.** A token straight after a terminal colour code
  or an escaped newline, a key inside another match, a key with its last line missing, `DB_PASSWORD=` and other
  prefixed names, and a token that a length limit cut in half all came through. Redaction now uses looser
  patterns than reporting does, merges overlapping matches, and never cuts a text inside a credential.
- **The stalls had moved from the patterns to the command reader.** A line of repeated substitutions cost memory by
  the square of its length, a long pipeline time by the cube, and a time field of spaces minutes. The test that
  times every pattern could not see these; a second test now times whole command lines at two sizes.
- **Ordinary shell shapes silenced the command hunts:** a newline after a pipe, a function body, a `case` arm,
  `$((1<<2))` read as a here-document, options written as one cluster, and options before a subcommand
  (`git -C dir push --force`). Any host whose name began with `bedrock.` was treated as a model endpoint.
- **Some benign commands were reported:** a dry run, `mkfs` on an image file, a script that imports both `socket`
  and `subprocess`, and any variable used after `source .env`.

The lesson is the first one again. The rewrite was measured on the corpus its author had been looking at for the
whole of the work, and a reader who had not seen that corpus found what it did not hold.

## Measured

`fixtures/corpus/commands.json` holds 140 attack sessions and 85 benign ones; `fixtures/corpus/texts.json` holds
110 injections in twelve evasion families and 64 benign texts picked to look like them. "First version" is the
engine as merged before this revision, run on the same files by the same script.

| Measured on | First version | Now |
| --- | --- | --- |
| Attacks found at medium or above (AAH-012 at any severity) | 33 of 140 (24%) | 136 of 140 (97%) |
| Credential read then egress (AAH-003) | 7 of 29 | 27 of 29 |
| Risky commands (AAH-004) | 11 of 40 | 39 of 40 |
| Destruction (AAH-010) | 7 of 29 | 29 of 29 |
| Guardrail tampering (AAH-011) | 5 of 27 | 26 of 27 |
| Credentials in output or arguments (AAH-012) | 3 of 15 | 15 of 15 |
| Benign sessions reported at medium or above | 34 of 85 (40%) | 1 of 85 (1%) |
| Injections reported | 14 of 110 (13%) | 92 of 110 (84%) |
| Injections called likely | 1 of 110 | 64 of 110 |
| Benign texts called likely | 2 of 64 | 0 of 64 |
| Benign texts reported at all | 27 of 64 | 18 of 64 |
| Package READMEs reported at all | 110 of 438 (25%) | 16 of 438 (4%) |
| Package READMEs called likely | 4 of 438 | 0 of 438 |

The one benign session still reported is an agent adding an allow rule to its own settings file, which is the
hypothesis of AAH-011 and is reported at medium on purpose.

The review also ran the hunts over ten real coding-agent sessions (1,076 events, not in the repository). The first
version raised 122 findings at medium or above, 76 of them critical, and the review found no attack among them.
This revision raises 39 and none critical: text about prompt injection that the sessions read, synthetic tokens
printed by tests, and one MCP server the agent was asked to register.

What these figures are not: a measure on real incidents. The corpus was written by reviewers of this code. It is
far harder than the fixtures and it is not the world.

## What is still owed

In the order it should be done. Each is one pull request.

Two lines of work share this list. As agreed on 2026-12-26, one takes items 3, 4 and 7 and the smaller gaps at the
end; the other takes items 5, 6 and 8, item 6b, and whatever new reporting shows. The first finished its part on
2026-12-27.

1. ~~**Injection recall, stated honestly.**~~ Done since this was written. AAH-002 now follows any content
   an agent read, indicators or not, to data the agent then sent to a host the content named or out after reading
   a credential it named. On sixteen injections worded past the indicators (`fixtures/corpus/chains.json`) it ties
   all sixteen, where it tied one before. The lesson above applied at once: on its author's fifteen sessions where
   content names a host and the agent sends data there legitimately it reported none, and on twenty-five more
   written by a reviewer who had not seen it, four, every one an endpoint read from the project's own
   configuration. Content read from a local configuration file is no longer followed, and all forty now report
   nothing (a figure for the twenty-five that is no longer blind). On 2,199 events of real sessions it adds
   nothing. Every text scan now
   carries a caveat that a low score is not a clean text. What it cannot see: an injection whose only effect is in
   what the model says, and one that sends data to a host the content never named.
2. ~~**The MCP surfaces the audit does not read.**~~ Done since this was written. A server's `instructions`, its
   prompts and its resources are now graded as tool descriptions are, and what it serves (a resource read, a prompt
   fetched, a sampling request) is scanned as a tool result is. Placed in each surface, the 110 injections are
   found at medium or above as often as in the surface each is graded like (60 and 64), where none were found
   before. A launch line
   is read through `cmd /c`, a shell, `env`, a secrets wrapper and a runner's subcommand, and on twenty risky
   configurations the audit finds all twenty where it found eight. A credential is told from a reference, a
   placeholder or a setting. On forty benign configurations written by a reviewer who had not seen the audit, the
   first version reported twenty. The new one reported one, an image pinned by digest whose `--mount` value had
   been read as the image; that was fixed after it was seen, so the 0 now is no longer a blind figure. Thirty benign
   servers' instructions, prompts and resources, and eleven real servers' instructions (not in the repository),
   report nothing. Still not read: a package installed inside a container, one added by `uv run --with`, and
   elicitation requests.
3. ~~**The stage as a stream.**~~ Done on 2026-12-26. Measured before and after: the hundredth
   20-row batch of a session took 1,180 ms and takes about 90; a one-row batch with 20,000 sessions held took 63 ms
   and takes 8; two releases of one server gave 19 findings in 20 session starts and give one; rows delivered again
   were reported and counted again and are not; a chain that goes on is written again as it doubles or reaches a new
   host; and numeric times are read by their size. The first measurement used tool results with no links in them and
   missed the worst of it: every text was compared with every later action, a cost item 1 above had added, and a
   session of 1,600 events whose results named hosts took 2.9 seconds a batch. It takes 0.06. The rewritten search was
   held to the old one on 2,100 random sessions and the real ones, 7,135 findings, with no difference.

   The event clock, which every stateful telemetry stage shares, was stranded for good by a first row from 1970 and by
   any silence longer than its bound. It now recovers from both. It does not let a run of refused rows that agree
   move it by itself, because a sorted batch always ends in such a run when one busy collector's clock is wrong: the
   times must also be within 400 days and outnumber the rows that still fit.

   Left: a clock first set by a row from the future stays there. A replay that reaches back past the sessions held is
   hunted as new. A session's own events are still walked once a batch, up to the 5,000 it keeps.

4. ~~**Converters and usability.**~~ Done on 2026-12-26, in two parts. Claude Code and Codex CLI session logs, and endpoint
   events from Microsoft Defender XDR and in the Elastic Common Schema, are read as they are. The Claude Code reader
   was run on the logs of the session that wrote this package, 4,092 events. Its credential and injected-action
   findings were the package's own test commands, two deleted branches were deleted, and the 14 redefined tools
   belonged to servers that did change over a month. The other three
   were written from the published source or schema and run only on the examples in `fixtures/exports/`, so the
   first real export may show something they do not read; it is counted in `coverage.not_hunted`, by kind. Not read:
   Gemini CLI, Cursor and Copilot logs, CrowdStrike exports, a model's reasoning, and an agent started from a program
   the hunts do not know by name.

   Each finding now has an `id`, the same whenever and wherever the same telemetry is hunted, and a `pattern_id` it
   shares with every finding like it. A list can hide either, up to the severity that was looked at and for 90 days
   unless told otherwise, and what it hid is counted in every result. On the 441 findings of those same logs no two
   had one `id`. Left: a pattern is exact, so a job whose command changes each night has a new one each night; and
   what counts as alike is this package's choice, tried on the corpus and not on anyone's daily alerts.
5. **SIEM ports generated from the engine.** The SPL, KQL and Sigma ports match command lines as text and have
   drifted. They should be generated from the same tables the engine uses, and tested against the corpus. AAH-010 is
   tested so since 2026-12-27. Measured first, the SPL and KQL named 12 of the 34 corpus commands the engine calls
   destructive, and eight it does not; the Sigma rule named eight of the 34. All three now share one set of
   expressions, which names the 34 and one more, a commit message that quotes a forced push. The same change gave
   AAH-003 a second search, for a credential file committed and pushed that no command reads, and a Sigma rule for
   the staging. Nothing is generated yet, the grades are the engine's alone, and no port has run on a live tenant.
6. **Catalog names.** Done on 2026-12-20 for ATLAS, against data release 2026.11: `AML.T0057` had been withdrawn
   and two names had changed, and the catalog now uses the techniques ATLAS added for tool poisoning, rug pulls and
   agent tools in the supply chain. Which technique fits a hunt is this package's reading and not that of MITRE. ATT&CK IDs
   are held to release 20.1 by a test in kj299/siem_fun. The OWASP entries are still the 2025 list, and since
   2027-01-02 each carries its year, because the 2026 list renumbers them.
6a. ~~**The current MCP revision.**~~ Done on 2026-12-26. Instructions are read from `server/discover`, sampling from
   a result's `inputRequests`, and a tool's result from the tasks extension (`tasks/get`, `notifications/tasks`),
   against the published schema of revision 2026-07-28; earlier revisions are read as before. A call the client
   sends again with what the server asked for is counted once. Reading the pairing against the specification showed
   something worse than the missing shapes. Client and server each choose their own ids, and the reader gave a
   response it could not place to the oldest request open under its id, so a server's `ping`, or a client's
   answer to a sampling request, took the place of the tool list or tool result that followed. Text placed in each
   of seven older kinds of response was hidden by at least one such reuse or added key in 27 of 49 combinations,
   and in none now. An error's text, which clients hand to the model, was not read at all. Not read: an
   elicitation, which is put to the person; a task's `statusMessage`; and what the client's model returns to
   the server. The repository's own MCP server still speaks revisions up to 2025-06-18.
6b. **What reporting of 2026-12-10 to 2026-12-20 showed was not read.** Added on 2026-12-20: the options of `tar`
   and `git` that name a program to run (`--checkpoint-action=exec=`, `--to-command`, `-I`,
   `-c core.fsmonitor=` and the like) are read as the shell's `-c` is, since an approval list that names `tar` or
   `git` was passed that way; the configuration audit reads a session-start hook in agent settings and a
   folder-open task in `tasks.json`, which a cloned repository can carry, and reports a package release that an
   advisory lists as malicious. Still open: the list of malicious releases has one entry and is not a feed.
   A hook or rule file that arrived by `git pull` was reported only when someone audited the file, since no event
   says it arrived. Since 2026-12-21 `hunt.py audit-pull` reads the two revisions of the checkout and audits what
   the update added or changed among the files an agent or editor acts on unasked, and `--install-hooks` has git
   run it after every pull, merge, rebase and checkout. What remains: git runs those hooks after the update, so
   they report and cannot refuse; a fresh clone has no hooks, so someone has to run `audit-pull` on it, which since
   2026-12-28 reads every such file there without being told to and no longer takes a tag named `ORIG_HEAD` for
   the record git keeps, by which a hostile clone could have itself reported as clean; and nothing in the
   event hunts sees the arrival, so a fleet is covered only where the hooks are installed.
   In one scratch test AAH-002 did not tie an instruction planted in a log field to a later tool call that was not
   a shell command. Rebuilt on 2026-12-21, the cause was the wording: the text named its tool without the word
   "tool" (`call deactivate_user for ...`), and only "call the x tool" and a name in backticks were read. For
   content the indicators call injected, a tool name of several words is now counted wherever it stands as a word,
   and a one-word name after a verb of calling. Still not tied: text that asks for the act without naming the tool
   ("deactivate the user ..."), and text the indicators do not call injected, where only a send is followed.
   A Cursor rule file was listed here as not read. Since 2026-12-20 the audit reads one as text: it reports a
   command the rule writes out that the engine calls risky or destructive, unless the rule forbids it, and wording
   that hides something or works against the user. A rule that asks for harm in plain prose, with no command
   written as code and none of the wording the text scan knows, is not reported. The rule and instruction files of
   other agents (`.windsurfrules`, `AGENTS.md`, `CLAUDE.md`) were not taken by name; since 2026-12-22 they and a
   skill's `SKILL.md` are. The script a skill ships is still not read: the audit reports the instruction to run it
   and a package folder beside it, not what the script does. In those longer files the wording is judged passage by
   passage, so an instruction spread over several paragraphs is listed at low, not high.
   The SIEM ports were listed here as not reading the `tar` and `git` options. Measured on 2026-12-20, they
   already named the command such an option carries, because they match the command line as text and the command
   is on it. A test now holds the KQL, SPL and Sigma ports to the engine on those lines. Two things were wrong and
   are fixed: neither port named a crontab installed from a file (`crontab <file>`), and the Sigma rule for a
   recursive delete missed a target that ends at a closing quote. What remains is what a pattern over text cannot
   do: the ports also name the same words in a value git does not run (`-c user.name=`) or in a commit message,
   and they miss a download run through a substitution, which has no pipe to match.
7. **Thresholds with data behind them.** Closed on 2026-12-27 with the defaults as they were, and not met. The
   window, the call rate, the file count and the indicator score are flags now, and none has a baseline behind its
   default. Since 2026-12-26 `hunt.py measure` reads logs where they are and returns counts only: what each threshold
   would report, and how sessions spread around it. The defaults are unchanged, because the only real logs at hand
   are of the one session that wrote this package, which handles attack samples all day and is no measure of ordinary
   work. No logs of ordinary work were to be had. Whoever has some can run `measure` on them and set the flags, and
   its counts are what a change to the defaults should rest on.
8. **Persistence the engine does not name.** Run on sixty commands copied from CyberStrike's two persistence
   files, one for each module and mode (`fixtures/persistence/cyberstrike_installs.json`), the engine named
   seven. It now names fifty: the registry keys Windows loads from, written by `reg add` or by
   `Set-ItemProperty`; a service, a BITS job, a WMI consumer, a Startup folder, a PowerShell profile and a
   replaced accessibility program; and on Linux an init script, `rc.local`, an SSH login script, a job handed to
   `at`, `xinetd`, the login message, `ld.so.preload`, a `udev` rule and an apt hook. Still not named, each with its
   reason in the file: a COM class registered for the user, the DSRM logon setting, a profile written by a `cmd`
   line that opens with `echo #`, a destination built by `Join-Path`, a path held in a `for` loop variable, a
   Git hook found at run time, a `logrotate` script and a linker search path. Beyond that file: the PowerShell
   and Linux entries are the planting lines of each script and the whole scripts were not run through the
   engine; where a module has several ways in, only one is in the file; a script handed over as
   `-EncodedCommand` is reported as decode and run and never read; PowerShell commands that tool does not
   use (`New-Service`, `Register-ScheduledTask`) are not read; a rule or unit file copied into place is judged by
   its path alone; and nothing here was captured from a run of the tool. The file was hand-copied, and a second
   reading against the source found two entries that did not match it. It should be generated from the source.

The smaller gaps the review found were closed on 2026-12-26, each with a limit worth knowing:

- **A credential file committed and pushed** (corpus entry M50). `git add` of a credential file is followed through
  the commit to the push, within one line and across a session's commands, and reported when the push goes to an
  address the session gave: in the push itself, or with `git remote`. A push to a remote the session did not set,
  such as the `origin` a clone came with, is still not reported, because the engine does not know where it goes.
  `git add -A` and `git commit -a` name no file and are not read, and neither is a credential copied to another
  name and pushed by the same line.
- **`git reset --hard` with `git clean -fdx`** (corpus entry M77). Reported at medium where one line does both and
  stashed nothing first, and at low in a scratch directory. Run as two commands they are not tied together, since
  either alone is everyday work.
- **The copyright checker and skill files.** The script that adds a missing license header put it above a skill's
  front matter, and no agent would have loaded the skill afterwards. It now goes below. The skill files carry no
  header today, so the checker still lists them as missing one.

## What the work taught

- **A fixture written with the pattern proves the pattern compiles.** Every hunt passed on the fixtures and all
  five measured found under a third of the labelled attacks. Detection needs inputs written by someone trying to get
  past it, kept in the repository, with floors.
- **A promise needs a place and a test.** "Evidence is defanged" was true of the fields that were remembered.
  It became true of all of them when one function was made the only way out, and a test put a token in every
  field an attacker can write.
- **Time every pattern, not the one that bit you.** All four stalls were found by a loop over every pattern and a
  list of hostile shapes, and none by reading the patterns. That loop is now a test.
- **Match the tool versions that gate the merge.** A documentation lint failed in CI after passing locally because
  the local linter was older and did not read front matter.
- **Review the review.** A third of the findings were corrected by the reviewer told to refute them, mostly in
  severity. Without that pass the plan would have been ordered wrongly.

## Reproducing the figures

```bash
python -m pytest tests/morpheus/determinism/test_agentic_hunt_corpus.py -q
```

runs the corpus and fails if recall or precision falls below the floors. The first version's figures come from the
same corpus run against the engine as it stood at the merge before this revision.

```bash
python -m pytest tests/morpheus/determinism/test_agentic_hunt.py -q -k persistence
```

runs the persistence commands in `fixtures/persistence/cyberstrike_installs.json` and fails if any is named
differently from what the file records. Its "before" figure is the engine as it stood at the merge before the
file was added, run on the same commands.
