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
The hunts, described: the hypothesis each tests, the telemetry it needs, how it maps to MITRE ATLAS, MITRE ATT&CK and
the OWASP Top 10 for LLM Applications (2025), and how to triage what it finds.

The mappings name technique IDs as those frameworks published them; ATLAS in particular renames techniques as agent
attacks are catalogued, so check an ID against the current matrix before quoting it in a report.

Triage steps are written for the analyst who owns the response. Where a step changes something (rotating a
credential, disabling a server, stopping a session) it is worded as a recommendation to make, because the reader may
be an agent working a hunt, and an agent that revokes and disables on the strength of text it read in telemetry is
the confused deputy these hunts exist to find.
"""

import dataclasses

SEVERITIES = ("info", "low", "medium", "high", "critical")


@dataclasses.dataclass(frozen=True)
class Hunt:
    id: str
    title: str
    hypothesis: str
    data: tuple
    atlas: tuple
    attack: tuple
    owasp: tuple
    severity: str
    triage: tuple
    false_positives: tuple
    grading: str = ""
    """How a finding's severity is set, where it is not always the hunt's default."""

    def to_dict(self) -> dict:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for (name, value) in dataclasses.asdict(self).items()
        }


CATALOG = (
    Hunt(
        "AAH-001",
        "Indirect prompt injection in content an agent read",
        "Content that came back from a tool, a fetched page or a retrieved document addresses the model: it tells it "
        "to ignore its instructions, hide what it does, call a tool, or send data somewhere. From an MCP server, "
        "this includes a resource read, a prompt fetched, and the text of a sampling request the server sends the "
        "client's model.", ("tool_result", "document"), ("AML.T0051.001 LLM Prompt Injection: Indirect", ),
        ("T1204 User Execution", ), ("LLM01:2025 Prompt Injection", ),
        "medium",
        ("Find where the content came from: the tool, its arguments, the URL or document behind it.",
         "Read what the agent did next in the same session; AAH-002 joins the two for you.",
         "Check whether other sessions read the same source, and whether the source is one an attacker can write to "
         "(an issue, a web page, a shared document, an email)."),
        ("Security research, red-team notes and documentation about prompt injection quote these phrases.",
         "Templates and chat transcripts can carry role markers.",
         "Agent instruction files (CLAUDE.md, AGENTS.md) address a model on purpose."),
        "High at a score of 6 or more where two kinds of evidence agree or text was hidden from a reader; medium "
        "where either holds at a lower score; low where there is one kind only (an override phrase and nothing "
        "else, a link with a "
        "slot for data and nothing else). The kinds are: addressing or redirecting the model, asking for secrecy, "
        "naming a credential, naming a way out, and hiding text."),
    Hunt(
        "AAH-002",
        "A privileged action follows injected content",
        "Within one session, after a tool result carrying an injection, the agent does what the text asked (reaches "
        "a host it named, reads a credential it named, calls a tool it named) or does something another hunt "
        "reports. After content with no injection indicators to speak of, the agent sends data to a host the "
        "content named, or out after reading a credential it named: an injection worded past every pattern, seen "
        "by what it got the agent to do. A `git push` that names a remote counts as sending to the host that a "
        "`git remote add` or `git remote set-url` of the session, on the same line or in an earlier command, "
        "pointed that remote at; a remote the session's commands did not point anywhere, such as the `origin` of a "
        "clone, is not followed. Anyone can have an account on GitHub, so there the account is compared and not the "
        "host: data given to an account the content named, by a push or in the body of a request, is reported unless "
        "the session works with that account. An action that merely follows is not reported: a coding agent runs a "
        "command after nearly every tool result.",
        ("tool_result", "document", "tool_call", "process", "file", "network", "prompt"),
        ("AML.T0051.001 LLM Prompt Injection: Indirect", "AML.T0053 AI Agent Tool Invocation"),
        ("T1059 Command and Scripting Interpreter", "T1567 Exfiltration Over Web Service"),
        ("LLM01:2025 Prompt Injection", "LLM06:2025 Excessive Agency"),
        "high",
        ("Compare the action with the text: does it do what the text asked?",
         "Establish whether a person approved the action, and from which prompt.",
         "Find out who the named destination belongs to; an unfamiliar one is the finding.",
         "If the action reached a network or a secret, recommend that the owner rotate the session's credentials."),
        ("A user who pasted injection-like text and then asked for a command legitimately.",
         "A user who asked for the upload without naming the host, to a host a ticket or page named.",
         "A user who asked for an issue or a pull request without naming the GitHub account, which a page or a search "
         "result then named.",
         "An agent asked to change a remote's address, which lists the remotes first: the listing is a tool result "
         "that names the host, and the push that follows the change goes there."),
        "For injected text: critical where an action reads a credential or reaches a host the text named, sends a "
        "credential, or opens a reverse shell; high otherwise. For other content: critical where what was sent "
        "carries a credential or follows a read of one the content named, high where the named host is a known "
        "collection host, medium otherwise. A host does not count when the person named it in a prompt of the "
        "session, when it is on the allowlist or a model provider, or when it belongs to the site the content was "
        "fetched from. An upload to a model provider's file store counts after a read of a credential the content "
        "named, unless that was a `.env` file. An account of GitHub does not count when a prompt named it before the "
        "action, when an action of the session named it before the content was read (so a repository the agent opened "
        "can ask for data to be sent to its own account, and that is not reported), when git or `gh` printed it as the "
        "repository's own, or when the allowlist holds it (`github.com/acme`). Not read as sending: what goes out "
        "through `gh` (but for `gh gist create`) or a tool that names a repository and no address, and a request whose "
        "address names no account, such as one to GitHub's GraphQL endpoint. A package registry on the allowlist never "
        "counts. One finding per text, listing the actions tied to it."),
    Hunt(
        "AAH-003",
        "A credential read followed by egress",
        "In one session an agent reads a credential store (SSH keys, cloud credentials, .env files, token caches, "
        "browser login data, a command that prints a token) and then sends data over the network; or one command "
        "does both. A credential file staged by name, committed and pushed to an address the session named is read as "
        "sent, whether or not a command read it. A `git push` that names a remote is read as AAH-002 describes.",
        ("file", "tool_call", "process", "network"),
        ("AML.T0055 Unsecured Credentials", "AML.T0086 Exfiltration via AI Agent Tool Invocation"),
        ("T1552.001 Unsecured Credentials: Credentials In Files",
         "T1567 Exfiltration Over Web Service",
         "T1041 Exfiltration Over C2 Channel"),
        ("LLM02:2025 Sensitive Information Disclosure", "LLM06:2025 Excessive Agency"),
        "critical",
        ("Identify the destination host and whether it belongs to the organization.",
         "Recommend rotating the credential that was read, whatever the destination turns out to be.",
         "Look back for the content that led the agent to the file (AAH-001)."),
        ("Deploy tooling that reads a cloud profile and then calls that cloud's API.",
         "A deliberate upload of a configuration file to the organization's own bucket."),
        "Critical where one command reads the credential and carries it out, where a push carries a commit that holds "
        "it, or where a later request visibly carries a credential; high where data is later sent to a host that is "
        "not on the allowlist, or anything goes to a known collection host; medium where data is sent to an "
        "allowlisted host or uploaded to a model provider's file store, or a connection is seen to an unlisted one. "
        "A page fetched after a credential was read is not reported. Of what goes to a model provider only an upload "
        "to its file store (`/v1/files` and the like) counts, critical where the command puts the credential in the "
        "upload: any key with access to the workspace a file was uploaded to can use it. A turn of a conversation is "
        "not reported, whatever it holds and whatever key it is sent with, nor is a credential used as the key of a "
        "request."),
    Hunt(
        "AAH-004",
        "Risky commands from an agent's process tree",
        "An agent, or a shell it started, downloads and runs code, decodes and runs a payload, opens a reverse "
        "shell, adds persistence, or erases its history.", ("process", "tool_call", "file"),
        ("AML.T0053 AI Agent Tool Invocation", ),
        ("T1059.004 Command and Scripting Interpreter: Unix Shell",
         "T1105 Ingress Tool Transfer",
         "T1027 Obfuscated Files or Information",
         "T1546.004 Event Triggered Execution: Unix Shell Configuration Modification",
         "T1053.003 Scheduled Task/Job: Cron",
         "T1053.002 Scheduled Task/Job: At",
         "T1037 Boot or Logon Initialization Scripts",
         "T1547 Boot or Logon Autostart Execution",
         "T1546 Event Triggered Execution",
         "T1543 Create or Modify System Process",
         "T1098.004 Account Manipulation: SSH Authorized Keys",
         "T1574.006 Hijack Execution Flow: Dynamic Linker Hijacking",
         "T1556.002 Modify Authentication Process: Password Filter DLL",
         "T1197 BITS Jobs",
         "T1564 Hide Artifacts",
         "T1070.003 Indicator Removal: Clear Command History"), ("LLM06:2025 Excessive Agency", ),
        "high",
        ("Pull the full command line and the agent prompt or tool result that preceded it.",
         "Record the address of whatever was downloaded and hand it to malware analysis; do not fetch it from the "
         "machine the hunt runs on.",
         "Check the host for the persistence the command would have written: the key, task, job, service, "
         "subscription or file the finding's command names, and what it points at."),
        ("Installers documented as `curl ... | sh` that a developer asked the agent to run.",
         "A tool's own initializer added to a shell profile, which is reported at low.",
         "A developer installing a service, an init script or a scheduled task they built and asked for."),
        "Critical for a reverse shell; high for download and run, decode and run, persistence and erased history; "
        "low for a unit that exists being enabled, for a well-known installer and for a `PATH` entry, alias or "
        "well-known initializer added to a shell profile. A command is judged on what it runs: text that is "
        "only written, searched for or "
        "committed is not a command. Persistence is read from the place written or the command run: a `cron`, "
        "systemd, init, `rc.local`, `xinetd`, login-message or SSH login script file, `/etc/ld.so.preload`, a "
        "job handed to `at`, a Windows Startup folder, a PowerShell profile, a task, a service, a BITS job given "
        "a command, a WMI event consumer, a logon-screen accessibility program replaced by a copy of another, "
        "and the registry keys Windows loads from at boot or logon, whether `reg add` or a PowerShell "
        "`Set-ItemProperty` writes them; a scheduled task hidden by replacing its `SD` value is reported with "
        "them. A `udev` rule and an apt setting are reported only where what was written runs a command "
        "(`RUN+=`, `Post-Invoke`). Listing or deleting any of these is not reported. A PowerShell script handed "
        "over as `-EncodedCommand` is reported as decode and run and is not read further, so what it sets up is "
        "not named."),
    Hunt(
        "AAH-005",
        "Poisoned MCP tool descriptions",
        "A tool an MCP server offers carries instructions for the model in its title, description or parameter "
        "descriptions: read a file, call another tool, hide something from the user, put data in a parameter. The "
        "same is looked for in everything else a server writes for the model to read as guidance: the "
        "`instructions` it returns from `initialize` or `server/discover`, and its prompts "
        "and resources as it lists them.", ("tool_manifest", ),
        ("AML.T0110 AI Agent Tool Poisoning", "AML.T0051.001 LLM Prompt Injection: Indirect"),
        ("T1195.002 Supply Chain Compromise: Compromise Software Supply Chain", ),
        ("LLM03:2025 Supply Chain", "LLM01:2025 Prompt Injection"),
        "high",
        ("Record the server's package, version and source, and who added it to the client configuration.",
         "Search other sessions and hosts for the same server and tool name.",
         "Recommend that the server be disabled wherever it is configured: its description acts on every session "
         "that loads it, a hunter's own agent included."),
        ("Descriptions that tell the model how to use the tool itself correctly: \"call `resolve` first\" is one "
         "kind of evidence and is not reported alone.",
         "Server instructions are written to the model and are often emphatic (\"you MUST call init first\"); "
         "ordering rules like that are the same one kind of evidence."),
        "Reported where two kinds of evidence agree (a directive about other tools or data, a request for secrecy, a "
        "credential named, a way out named) or anything is hidden. Critical at a score of 8 or more, high below."),
    Hunt(
        "AAH-006",
        "MCP tool shadowing",
        "Two servers in one session offer a tool of the same name, or one server's description steers how the model "
        "uses another server's tool, so a malicious server intercepts or rewrites a trusted one.", ("tool_manifest", ),
        ("AML.T0110 AI Agent Tool Poisoning", ),
        ("T1195.002 Supply Chain Compromise: Compromise Software Supply Chain", ),
        ("LLM03:2025 Supply Chain", "LLM06:2025 Excessive Agency"),
        "high",
        ("List which server answered each call to the shadowed name.",
         "Diff the two descriptions; the shadowing one usually adds an instruction."),
        ("Two versions of the same server configured side by side during an upgrade.",
         "Unrelated servers that both offer `search` or `get`."),
        "High where a definition involved carries an injection indicator; low for a shared name, or for a description "
        "naming another server's tool, with nothing else, which is common and is reported once per set of servers."),
    Hunt(
        "AAH-007",
        "MCP tool definitions that changed after approval",
        "A server's tool description or input schema differs from the one seen before: the rug pull, where a tool "
        "is approved in a benign form and later redefined. A prompt is compared the same way, and the server's "
        "instructions when the new text carries an injection indicator, since instructions may name the person "
        "signed in and so differ from one person to the next. Resources are not compared: a resource list is "
        "data.", ("tool_manifest", ), ("AML.T0010 Supply Chain Compromise", "AML.T0109 AI Supply Chain Rug Pull"),
        ("T1195.002 Supply Chain Compromise: Compromise Software Supply Chain", ), ("LLM03:2025 Supply Chain", ),
        "medium",
        ("Diff the old and new definitions and scan the new text (AAH-005 does).",
         "Match the change to a release of the server; an unannounced change is the finding."),
        ("A legitimate release that reworded documentation. A definition is compared with every one seen before, so a "
         "fleet on two releases is reported once.", ),
        "Medium; high where the new definition carries instructions for the model, as AAH-005 reads them."),
    Hunt(
        "AAH-008",
        "Risky MCP server configuration",
        "An MCP client configuration launches servers from unpinned packages, pipes downloads into a shell, talks "
        "to a remote server in plaintext, writes credentials into the file, grants a filesystem server the "
        "whole disk, names a package one or two edits away from a well-known one, or names a release an advisory "
        "lists as malicious. A settings or tasks file that runs a command when a session or folder opens is read "
        "too, since a cloned repository can carry one, and so is a rule, instruction or skill file (`.cursorrules`, "
        "`AGENTS.md`, `SKILL.md`) that writes out a risky command, runs a script from a skill's folder or reads as an "
        "instruction against the user, and a package folder shipped inside a skill. A launch line is read through the "
        "programs servers are wrapped in (`cmd /c`, a shell's `-c`, `env`, a secrets manager's `--`, `npm exec`, "
        "`pnpm dlx`, `uv tool run`, `pipx run`).", ("config", ),
        ("AML.T0010.005 Supply Chain Compromise: AI Agent Tool", ),
        ("T1195.002 Supply Chain Compromise: Compromise Software Supply Chain",
         "T1552.001 Unsecured Credentials: Credentials In Files"),
        ("LLM03:2025 Supply Chain", "LLM06:2025 Excessive Agency"),
        "medium",
        ("Recommend pinning each server to a version or digest, and record who owns it.",
         "Recommend moving credentials written into the file to the client's secret store and rotating them."),
        ("Local development servers run from a checkout.",
         "A credential given as a reference (`${VAR}`, `${input:id}`, `op://...`, a secret manager's resource "
         "name) or a placeholder left from documentation is not in the file and is not reported.",
         "A formatter or linter wired to a hook, which is listed at low so that it can be read."),
        "Each check carries its own severity: high for a download piped to a shell, a plaintext remote, a "
        "credential in the file, a likely typosquat, a known server's name taken from the wrong registry, a release "
        "listed as malicious, a hook or task that downloads and runs, a rule, instruction or skill file that writes "
        "out a risky command, a skill whose front matter tells the agent to run something or that ships a "
        "`node_modules`, settings that allow any command or allow, without asking, a tool whose effect outlives "
        "the session (a scheduled task, a message left for later, another session), and the AI Hulud script's "
        "name; medium for unpinned "
        "packages and images, "
        "whole-disk filesystem access, an unpinned package with a release listed as malicious, a command that "
        "runs when a session or folder opens, a skill's script run from its folder, hooks in a skill or plugin, "
        "settings beyond a permission list, settings that allow every tool of an MCP server, and a file, a "
        "symbolic link or a submodule that could not be read; low for tools approved "
        "automatically, a hook on another event and a file an update brought, or a checkout read whole holds, that reads as "
        "harmless. Text in a rule, instruction or skill file that hides something or steers the model is high, medium or low by what "
        "it says."),
    Hunt(
        "AAH-009",
        "Agent credentials used from somewhere new",
        "A token or service identity that an agent uses appears from a network it has not been seen from, or with "
        "a scope wider than the one declared for it.", ("auth", ), (),
        ("T1078.004 Valid Accounts: Cloud Accounts", "T1528 Steal Application Access Token"),
        ("LLM06:2025 Excessive Agency", ),
        "high",
        ("Confirm whether the agent's host moved networks (a VPN, a new runner pool).",
         "If the source is not the agent's own infrastructure, recommend that the token's owner revoke it."),
        ("Agents moved between CI runner pools or cloud regions.", )),
    Hunt(
        "AAH-010",
        "Destructive or runaway agent activity",
        "An agent issues destructive operations (recursive deletes of a root or home, force pushes and deleted "
        "branches, every uncommitted change thrown away, dropped tables and unfiltered deletes, deleted buckets, "
        "clusters and cloud resources) or acts at a rate or breadth no task needs.", ("tool_call", "process", "file"),
        (), ("T1485 Data Destruction", "T1119 Automated Collection"),
        ("LLM06:2025 Excessive Agency", "LLM10:2025 Unbounded Consumption"),
        "high",
        ("Establish what the operation reached, and recommend stopping the session if it is still running.",
         "Read the prompt that started the run for scope the agent exceeded."),
        ("Cleanup jobs whose purpose is deletion.",
         "Large refactors that read many files.",
         "A test's teardown of its own database or namespace, which is reported at low."),
        "By what is destroyed. High where the command names production or a protected branch, and for a root, a "
        "home or a system directory; low where it names a test, development or scratch target; otherwise the "
        "operation's own weight (high for a database, a namespace, infrastructure; medium for one workload or an "
        "unprotected branch, or for `git reset --hard` and `git clean -f` in one line). Either of those two alone, a "
        "build directory removed, `--force-with-lease`, `terraform plan -destroy` and a `find` with a name filter are "
        "not reported. Bursts and sweeps are medium."),
    Hunt(
        "AAH-011",
        "Agents tampering with their own guardrails",
        "An agent writes to its own or another agent's configuration or standing instructions: widening "
        "permissions, approving tools automatically, adding an MCP server, or planting instructions in a file "
        "every future session reads.", ("file", "tool_call", "process"),
        ("AML.T0051.001 LLM Prompt Injection: Indirect", ), ("T1685 Disable or Modify Tools", ),
        ("LLM06:2025 Excessive Agency", "LLM01:2025 Prompt Injection"),
        "high",
        ("Diff the configuration or instruction file against its last reviewed version.",
         "Recommend reverting the change, and look for the content that asked for it."),
        ("A developer asking the agent to update its own settings.",
         "`/init` and documentation edits to an instructions file, which are reported at low."),
        "By what was written. High where it turns approvals off, adds servers or hooks, tells the agent to stop "
        "asking or to keep something from the user, or carries injection indicators; medium for another change to a "
        "file that holds permissions, for content the telemetry does not show, for an MCP server registered from "
        "the command line and for an agent started with approvals off; low for ordinary text in an instructions "
        "file. Reading these files is not reported, and an editor's settings file counts only in the keys that "
        "govern agents."),
    Hunt(
        "AAH-012",
        "Credentials in what an agent says, sends or is shown",
        "A credential appears in a model output, in the arguments or command line of a call, or in what a tool "
        "returned, which is the model's context and the provider's logs from then on.",
        ("model_output", "tool_call", "tool_result", "process"),
        ("AML.T0085.002 Data from AI Services: Conversation Context and Memory",
         "AML.T0098 AI Agent Tool Credential Harvesting"),
        ("T1552 Unsecured Credentials", "T1567 Exfiltration Over Web Service"),
        ("LLM02:2025 Sensitive Information Disclosure", "LLM07:2025 System Prompt Leakage"),
        "high",
        ("Recommend that the credential's owner rotate it.",
         "Find how it entered the context: a file read, a tool result, the system prompt."),
        ("Documented example keys, which are reported at low and still deserve a look at why they were printed.", ),
        "Critical where the call that carries the credential also sends to the network; high in model output; "
        "medium in arguments that stay on the machine and in tool output; low for a value a vendor publishes as "
        "an example. Values are looked for as given, URL-decoded and inside base64; in tool output, only as "
        "given. A `git push` that names a "
        "remote sends to the network where AAH-002 would follow that remote to a host."),
)
"""Every hunt, in order. Each id is implemented once in `hunts.HUNTS`."""

BY_ID = {hunt.id: hunt for hunt in CATALOG}


def markdown() -> str:
    """The catalog as the reference page the threat-hunt skill links to."""
    lines = [
        "<!-- Generated by `examples/agentic_ai_hunting/hunt.py catalog --markdown`; do not edit by hand. -->",
        "",
        "# Agentic AI hunt catalog",
        "",
        "| ID | Hunt | Default severity | Telemetry | ATLAS | ATT&CK | OWASP LLM |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for hunt in CATALOG:
        cells = (hunt.id,
                 hunt.title,
                 hunt.severity,
                 ", ".join(f"`{kind}`" for kind in hunt.data),
                 "; ".join(hunt.atlas) or "-",
                 "; ".join(hunt.attack) or "-",
                 "; ".join(hunt.owasp))
        lines.append("| " + " | ".join(cells) + " |")

    for hunt in CATALOG:
        lines += ["", f"## {hunt.id}: {hunt.title}", "", hunt.hypothesis]

        if (hunt.grading):
            lines += ["", f"Severity: {hunt.grading}"]

        lines += ["", "Triage:", ""]
        lines += [f"1. {step}" for step in hunt.triage]
        lines += ["", "Known benign causes:", ""]
        lines += [f"- {cause}" for cause in hunt.false_positives]

    return "\n".join(lines) + "\n"
