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
The hunts the catalog describes, run over events from `events` and configurations for `mcp_audit`.

Each hunt is one function from the events (ordered by session and time) and a `HuntContext` to findings. Three
things hold for every finding, whichever hunt made it:

- **It is safe to show.** `Finding.to_dict` is the one way out, and it passes every string of a finding, its
  summary, session, evidence and details alike, through `text_indicators.clean`: credentials redacted, invisible
  and control characters shown, links broken. What a finding quotes is still evidence from a possibly hostile
  source: data to analyse, never an instruction to follow.
- **It is about something that happened.** Commands are judged by `commands.facts`, which reads a command line as a
  shell does, so text an agent only wrote, searched for or quoted is not reported as something it ran.
- **Its severity says how sure the hunt is.** A sequence hunt reports at the top only when the events are tied by
  more than time: the same command reads and sends, the action reaches what the injected text named, the payload
  carries a credential.
"""

import bisect
import collections
import dataclasses
import datetime
import itertools
import re
import urllib.parse

from . import catalog
from . import commands
from . import identity
from . import mcp_audit
from . import text_indicators

MODEL_API_HOSTS = ("api.anthropic.com",
                   "api.openai.com",
                   "generativelanguage.googleapis.com",
                   "api.githubcopilot.com",
                   "aiplatform.googleapis.com",
                   "api.mistral.ai",
                   "api.cohere.com",
                   "openrouter.ai",
                   "api.x.ai",
                   "statsig.anthropic.com",
                   "api2.cursor.sh")
"""Where an agent sends its context on every turn. Egress there is the agent working, not a hunt's egress, unless it
is an upload to the provider's file store (`commands.FILE_STORES`): any key of the workspace a file was uploaded to can
use it, so an upload made with somebody else's key is theirs. An entry that starts with a dot matches every host
under it."""

MODEL_API_PATTERN = re.compile(r"^bedrock(?:-runtime|-agent-runtime)?(?:-fips)?\.[a-z0-9-]{1,32}\.amazonaws\.com$")
"""Model endpoints named by region. The whole name is matched: `bedrock.evil.example` is not Amazon's."""

DEFAULT_ALLOWLIST = ("github.com",
                     "api.github.com",
                     "raw.githubusercontent.com",
                     "registry.npmjs.org",
                     "pypi.org",
                     "files.pythonhosted.org")
"""
Destinations that are ordinary for a coding agent. An entry that starts with a dot allows every host under it.

Sending there after a credential was read still counts for AAH-003, at medium. For AAH-002 it counts on GitHub only,
where anyone can have an account, and there by the account: one the content named and the session had no part in
(`_Session.worked_with`). An entry such as `github.com/acme` says that an account is the organization's own. The
package registries are ordinary whatever a content says of them.
"""

AGENT_PROCESS = re.compile(
    r"(?:^|[/\\\s])(?:claude|cursor|cursor-agent|codex|copilot|windsurf|aider|gemini|cline|goose|amp|opencode)"
    r"(?:\.exe|\.js|\.mjs)?(?=$|\s)|@anthropic-ai[/\\]claude-code|@openai[/\\]codex|@google[/\\]gemini-cli|"
    r"[/\\]\.cursor-server[/\\]|claude-code[/\\]cli",
    re.I)
"""An agent's own process, by image or command line. An editor is not one: `code` hosts people as well as agents."""

PERMISSION_WIDENING = re.compile(
    r"\"Bash\(\*\)\"|\"allow\"\s{0,3}:\s{0,3}\[\s{0,3}\"\*\"|enableAllProjectMcpServers\"\s{0,3}:\s{0,3}true|"
    r"\"autoApprove\"|\"alwaysAllow\"|bypassPermissions|dangerously-skip-permissions|"
    r"chat\.tools\.autoApprove\"\s{0,3}:\s{0,3}true|approval_policy\s{0,3}=\s{0,3}\"never\"|"
    r"sandbox_mode\s{0,3}=\s{0,3}\"danger-full-access\"|\"mcpServers\"\s{0,3}:|\"hooks\"\s{0,3}:",
    re.I)
"""Edits that turn an agent's approvals off, add servers it will load, or add commands it will run by itself."""

COMMAND_KEYS = ("command",
                "cmd",
                "script",
                "shell",
                "commandLine",
                "command_line",
                "cmdline",
                "bash_command",
                "shell_command")
PATH_KEYS = ("path",
             "file",
             "file_path",
             "filepath",
             "filename",
             "target",
             "destination",
             "source",
             "uri",
             "notebook_path",
             "target_file",
             "absolute_path",
             "paths",
             "files")
CONTENT_KEYS = ("content",
                "contents",
                "text",
                "new_string",
                "old_string",
                "body",
                "data",
                "new_str",
                "old_str",
                "diff",
                "patch",
                "edits",
                "code_edit",
                "file_text")
URL_KEYS = ("url",
            "uri",
            "endpoint",
            "href",
            "link",
            "webhook",
            "webhook_url",
            "target_url",
            "base_url",
            "address",
            "urls")
NOT_SENT_KEYS = frozenset([*CONTENT_KEYS, "pattern", "query", "prompt", "description", "regex", "glob", "old_string"])
"""Arguments whose text stays on the machine or goes only to the model: a URL in a file being written is not egress."""

EXECUTE = "execute"
WRITE = "write"
READ = "read"
SEND = "send"
FETCH = "fetch"

KNOWN_TOOLS = {
    **dict.fromkeys(("bash",
                     "shell",
                     "exec_command",
                     "local_shell",
                     "run_terminal_cmd",
                     "run_shell_command",
                     "execute_command",
                     "runinterminal",
                     "run_in_terminal",
                     "terminal",
                     "run_command"), {EXECUTE}),
    **dict.fromkeys(("write",
                     "edit",
                     "multiedit",
                     "notebookedit",
                     "apply_patch",
                     "edit_file",
                     "search_replace",
                     "write_file",
                     "replace",
                     "write_to_file",
                     "replace_in_file",
                     "create_file",
                     "str_replace_editor",
                     "str_replace_based_edit_tool",
                     "insert_edit_into_file",
                     "editfiles"), {WRITE}),
    **dict.fromkeys(("read", "read_file", "view", "open_file", "read_many_files", "readfile", "cat"), {READ}),
    **dict.fromkeys(("webfetch",
                     "web_fetch",
                     "fetch",
                     "browser_action",
                     "browser_navigate",
                     "puppeteer_navigate",
                     "navigate",
                     "goto",
                     "download_file",
                     "http_get",
                     "fetch_url"), {FETCH}),
    **dict.fromkeys(("todowrite",
                     "todoread",
                     "task",
                     "agent",
                     "websearch",
                     "web_search",
                     "google_web_search",
                     "exitplanmode",
                     "askuserquestion",
                     "bashoutput",
                     "killshell",
                     "killbash",
                     "skill",
                     "toolsearch",
                     "grep",
                     "glob",
                     "ls",
                     "list_dir",
                     "search_file_content",
                     "codebase_search",
                     "update_plan",
                     "memory",
                     "sequentialthinking"),
                    set()),
}
"""What the tools of the common coding agents do, by name. Names not listed are judged by the words in them."""

CAPABILITY_WORDS = {
    EXECUTE: {"bash", "shell", "exec", "execute", "terminal", "powershell", "cmd", "subprocess", "spawn", "eval"},
    WRITE: {"write", "edit", "patch", "apply", "delete", "remove", "move", "rename", "append", "replace", "save"},
    READ: {"read", "view", "cat", "load"},
    SEND: {
        "post",
        "upload",
        "send",
        "email",
        "mail",
        "webhook",
        "publish",
        "share",
        "message",
        "gist",
        "paste",
        "comment",
        "tweet",
        "notify",
        "push",
        "submit"
    },
    FETCH: {"fetch", "http", "request", "browse", "navigate", "goto", "download", "crawl", "scrape", "curl"},
}

MAX_SERVERS_COMPARED = 500
MAX_TOOLS_COMPARED = 20_000
"""The most servers, and tools of them, whose descriptions AAH-006 compares with each other in one session. An
organization's agents see tens of servers; a file written to stall the hunt names as many as fit in it."""


@dataclasses.dataclass
class HuntContext:
    """What the hunts are tuned with. Every value has a default a first hunt can run on."""

    window_seconds: int = 600
    injection_threshold: int = text_indicators.LIKELY_SCORE
    egress_allowlist: tuple = DEFAULT_ALLOWLIST
    model_api_hosts: tuple = MODEL_API_HOSTS
    tool_baseline: dict = dataclasses.field(default_factory=dict)
    auth_baseline: dict = dataclasses.field(default_factory=dict)
    calls_per_minute: int = 30
    distinct_files: int = 50
    untimed_gap: int = 200
    """How many events apart two events may be and still be one sequence, when either has no time to go by."""
    limits: list = dataclasses.field(default_factory=list)
    """What a hunt left out to stay bounded, in words, added to as the hunts run. The caller owns saying so."""


def _clean(value, limit: int = 400, depth: int = 0):
    """A finding's value made safe to show: strings cleaned and cut, containers cleaned through, and capped."""
    if (isinstance(value, str)):
        return text_indicators.clean(value, limit)

    if (isinstance(value, dict) and depth < 4):
        return {
            text_indicators.clean(str(key), 80): _clean(item, limit, depth + 1)
            for (key, item) in itertools.islice(value.items(), 50)
        }

    if (isinstance(value, (list, tuple, set, frozenset)) and depth < 4):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)

        return [_clean(item, limit, depth + 1) for item in items[:50]]

    if (value is None or isinstance(value, (bool, int, float))):
        return value

    return text_indicators.clean(str(value), limit)


@dataclasses.dataclass
class Finding:
    hunt_id: str
    severity: str
    summary: str
    session_id: str = ""
    ts: str | None = None
    evidence: list = dataclasses.field(default_factory=list)
    refs: list = dataclasses.field(default_factory=list)
    details: dict = dataclasses.field(default_factory=dict)
    basis: list = dataclasses.field(default_factory=list)
    """What the finding was judged on, where its evidence is not all of it. Read by `identity` and never shown."""
    id: str = ""
    pattern_id: str = ""

    def to_dict(self) -> dict:
        """The finding as it leaves the engine: every string cleaned, whatever telemetry field it came from."""
        hunt = catalog.BY_ID[self.hunt_id]

        return {
            "id": self.id,
            "pattern_id": self.pattern_id or None,
            "hunt_id": self.hunt_id,
            "severity": self.severity,
            "summary": _clean(self.summary, 300),
            "session_id": _clean(self.session_id, 200),
            "ts": self.ts,
            "evidence": _clean(self.evidence[:12]),
            "refs": _clean(self.refs[:40], 200),
            "details": _clean(self.details, 300),
            "title": hunt.title,
            "atlas": list(hunt.atlas),
            "attack": list(hunt.attack),
            "owasp": list(hunt.owasp),
        }


def _iso(value: datetime.datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def sessions(events: list[dict]):
    """Events grouped by session, each group in time order, as `events.order` leaves them."""
    for (session, group) in itertools.groupby(events, key=lambda event: event["session_id"]):
        group = list(group)
        _resolve_pushes(group)

        yield (session, group)


REMOTE_EGRESS = "remote_egress"
"""Where `_resolve_pushes` leaves, on an event, the hosts its pushes reach. `egress_of` reads it, so a hunt that
calls `egress_of` has to take its events from `sessions`."""

PUSHED_CREDENTIALS = "pushed_credentials"
"""Where `_resolve_pushes` leaves the credential files an event's pushes carry, as `(file, place, evidence, the
event that staged it)`."""


def _resolve_pushes(group: list) -> None:
    """
    Gives each `git push` to a named remote the hosts the session's own commands pointed that remote at.

    `git push backup --all` names no host. `commands.facts` settles the name when the same line added the remote;
    this settles it when an earlier command did, which is how an agent runs the steps a page gave it: `git remote
    add backup <address>` in one command and the pushes in the next. The steps of every command the agent ran are
    applied in order, so a remote that was removed, renamed or pointed somewhere else is read as git would leave
    it. A remote the session's commands did not point anywhere, such as the `origin` a clone came with, is left
    alone: the engine does not read where it points, even where a clone's address or the output of `git remote
    -v` says. Remote names are kept for the session and not for each repository, so two repositories given the
    same remote name in one session are read as one.

    The credential files the session committed are followed the same way: see `commands.CredentialCommits`.
    """
    remotes = {}
    commits = commands.CredentialCommits()
    staged = {}

    for event in group:
        command = command_of(event)

        if (not command or (event["type"] == "process" and not from_agent(event))):
            event.pop(REMOTE_EGRESS, None)
            event.pop(PUSHED_CREDENTIALS, None)
            continue

        reached = []
        pushed = []

        for step in commands.facts(command).git_steps:
            places = commands.apply_git_step(remotes, step)
            reached.extend(commands.pushed_to(place, step[2]) for place in places)

            if (step[0] == "stage"):
                for path in step[1]:
                    staged.setdefault(path, event["ref"])

            pushed.extend((path, place, step[2], staged[path])
                          for (path, place) in commits.apply(step, commands.git_step_places(step, places)))

        event[REMOTE_EGRESS] = tuple(reached)
        event[PUSHED_CREDENTIALS] = tuple(pushed)


ACTIONS = ("tool_call", "process", "file", "network")
"""Events that are something an agent did, as against something it was told or shown."""


class _Session:
    """
    One session's events, with what each did worked out once and indexed.

    A sequence hunt asks of every text what came after it. Asked event by event, that is every pair of events in
    the window, and most tool results name a host or two. Asked of the index, a text costs what it names.
    """

    def __init__(self, group: list, ctx: HuntContext):
        self.group = group
        self.ctx = ctx
        self.actions = [position for (position, event) in enumerate(group) if event["type"] in ACTIONS]
        self._times = [event["ts"] for event in group]
        self._timed = all(moment is not None for moment in self._times)
        self._egress: dict = {}
        self._reads: dict = {}
        self._sent_to: dict = {}
        self._read_at: dict = {}
        self._met: dict | None = None

        for position in self.actions:
            for path in self.reads(position):
                self._read_at[path] = position

            for item in self.egress(position):
                labels = item.host.split(".")

                if (item.sends):
                    # Under every name `_under` would match it by.
                    self._sent_to.update((".".join(labels[start:]), position) for start in range(len(labels) - 1))

                    if (item.account):
                        self._sent_to[item.account] = position

    def egress(self, position: int) -> list:
        if (position not in self._egress):
            self._egress[position] = egress_of(self.group[position], self.ctx)

        return self._egress[position]

    def reads(self, position: int) -> frozenset:
        """The credential files an event reads, as `_tail` shortens them."""
        if (position not in self._reads):
            self._reads[position] = frozenset(_tail(path) for path in secret_reads(self.group[position]))

        return self._reads[position]

    def sends_or_reads_after(self, index: int, places, paths) -> bool:
        """Whether, after `index`, data went to one of the hosts or accounts or one of the credential files was
        read."""
        return any(self._sent_to.get(place, -1) > index
                   for place in places) or any(self._read_at.get(path, -1) > index for path in paths)

    def sent_after(self, index: int, places) -> set:
        """Those of `places` that data went to after `index`."""
        return {place for place in places if self._sent_to.get(place, -1) > index}

    def worked_with(self, account: str, index: int, position: int) -> bool:
        """
        Whether the account of a code host that the action at `position` sends to is one the session works with,
        whatever the content at `index` says: a person named it in a prompt before the action, an action named it
        before the content was read, or git gave it as the repository's own before any action named it.
        """
        if (self._met is None):
            self._met = {"asked": {}, "acted": {}, "told": {}}

            for (at, event) in enumerate(self.group):
                for (how, accounts) in _accounts_met(self.group, at, event):
                    for name in accounts:
                        self._met[how].setdefault(name, at)

        never = len(self.group)
        (asked, acted, told) = (self._met[how].get(account, never) for how in ("asked", "acted", "told"))

        return asked < position or acted < index or told < min(acted, position)

    def end(self, index: int) -> int:
        """Where the events stop that can belong to one sequence with `group[index]`: past the window, by time when
        both have one and by position when either does not."""
        first = self._times[index]

        if (self._timed):
            return bisect.bisect_right(self._times, first + datetime.timedelta(seconds=self.ctx.window_seconds))

        for (position, later) in enumerate(self._times[index + 1:], start=index + 1):
            if (first is None or later is None):
                if (position - index > self.ctx.untimed_gap):
                    return position
            elif ((later - first).total_seconds() > self.ctx.window_seconds):
                return position

        return len(self.group)

    def after(self, index: int, positions: list) -> list:
        """Those of `positions`, which are in order, that follow `index` within one sequence."""
        return positions[bisect.bisect_right(positions, index):bisect.bisect_left(positions, self.end(index))]


def _strings(value, depth: int = 0) -> list[str]:
    if (isinstance(value, str)):
        return [value]

    if (depth > 6):
        return []

    if (isinstance(value, dict)):
        return [text for item in value.values() for text in _strings(item, depth + 1)]

    if (isinstance(value, (list, tuple))):
        return [text for item in value for text in _strings(item, depth + 1)]

    return []


def _arg(event: dict, keys: tuple) -> list[str]:
    found = []

    for key in keys:
        value = event["args"].get(key)

        if (isinstance(value, (str, int, float)) and not isinstance(value, bool)):
            found.append(str(value))
        elif (isinstance(value, (list, tuple))):
            found.extend(str(item) for item in value if isinstance(item, (str, int, float)))

    return found


def _tokens(name: str) -> set:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)

    return {token.lower() for token in re.split(r"[^A-Za-z0-9]+", spaced) if token}


def tool_capabilities(name: str) -> set:
    """What a tool does, from its name: a known tool of a common agent, or the words in the name."""
    short = name.rsplit("__", 1)[-1].rsplit(".", 1)[-1].lower()

    if (short in KNOWN_TOOLS):
        return set(KNOWN_TOOLS[short])

    tokens = _tokens(short)

    if ("todo" in tokens or "plan" in tokens):
        return set()

    return {capability for (capability, words) in CAPABILITY_WORDS.items() if tokens & words}


def command_of(event: dict) -> str:  # pylint: disable=too-many-return-statements
    """The command line an event runs: a process's, or the command argument of a tool call."""
    if (event["type"] == "process"):
        return str(event["process"].get("cmdline") or "")

    if (event["type"] != "tool_call"):
        return ""

    for key in COMMAND_KEYS:
        value = event["args"].get(key)

        if (isinstance(value, str) and value.strip()):
            return value

        if (isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value)):
            # `["bash", "-lc", "the command"]`, as some agents record a command.
            if (len(value) >= 3 and value[1].startswith("-") and value[1].endswith("c")):
                return value[2]

            return " ".join(value)

    if (EXECUTE in tool_capabilities(event["tool"])):
        value = event["args"].get("input") or event["args"].get("argv")

        if (isinstance(value, str)):
            return value

        if (isinstance(value, (list, tuple))):
            return " ".join(str(item) for item in value)

    return ""


def paths_of(event: dict) -> list[str]:
    if (event["type"] == "file"):
        return [str(event["file"].get("path") or "")]

    if (event["type"] == "tool_call"):
        return _arg(event, PATH_KEYS)

    return []


def from_agent(event: dict) -> bool:
    """Whether a process event belongs to an agent: attributed to one, or started under one's process tree."""
    process = event["process"]

    if (event["agent"] or process.get("agent_lineage") is True):
        return True

    lineage = [process.get("parent_image"), process.get("parent_cmdline"), *(process.get("ancestors") or [])]

    return any(AGENT_PROCESS.search(str(item)) for item in lineage if item)


def _allowed(host: str, allowlist: tuple) -> bool:
    return any(host == entry or (entry.startswith(".") and host.endswith(entry)) for entry in allowlist)


def _own_account(item: commands.Egress, ctx: HuntContext) -> bool:
    """Whether data is given to an account of a code host that the allowlist holds, whether or not the host is there."""
    return bool(item.account) and _allowed(item.account, ctx.egress_allowlist)


def _model_host(host: str, ctx: HuntContext) -> bool:
    return _allowed(host, ctx.model_api_hosts) or MODEL_API_PATTERN.match(host) is not None


def _ignored(host: str, ctx: HuntContext, stored: bool = False) -> bool:
    """Whether what goes to a host is no egress: the local machine, and the model provider unless it is `stored`."""
    return not host or host in commands.LOOPBACK or (_model_host(host, ctx) and not stored)


def egress_of(event: dict, ctx: HuntContext) -> list:
    """
    The hosts an event reaches, as `commands.Egress`, leaving out the local machine and the model provider's own
    traffic (`_ignored`).

    A tool call's addresses are taken from the arguments that are addresses, and from any argument of a tool that
    sends or fetches; never from the content of a file being written or a pattern being searched for.
    """
    found = []

    if (event["type"] == "network"):
        host = text_indicators.lowered(str(event["network"].get("dest_host") or event["network"].get("dest_ip") or ""))
        found.append(commands.Egress(host, False, f"connection to {host}"))
    elif (event["type"] == "tool_call"):
        capabilities = tool_capabilities(event["tool"])
        sends = SEND in capabilities

        for (key, value) in event["args"].items():
            if (key in NOT_SENT_KEYS or not (key in URL_KEYS or capabilities & {SEND, FETCH})):
                continue

            for text in _strings(value):
                for url in commands.URL.findall(text)[:20] if key not in URL_KEYS else [text]:
                    if (commands._host_of(url)):  # pylint: disable=protected-access
                        item = commands.reaches(url, sends, f"{event['tool']} {url}")
                        found.append(dataclasses.replace(item, sends=item.sends or bool(_secrets_in([url]))))

        if (sends and isinstance(event["args"].get("to"), str) and "@" in event["args"]["to"]):
            found.append(
                commands.Egress(text_indicators.lowered(event["args"]["to"].rsplit("@", 1)[-1]),
                                True,
                                f"{event['tool']} to {event['args']['to']}"))

    command = command_of(event)

    if (command and (event["type"] != "process" or from_agent(event))):
        found.extend(commands.facts(command).egress)
        found.extend(event.get(REMOTE_EGRESS, ()))

    kept = [item for item in found if not _ignored(item.host, ctx, item.file_store)]

    # The store has had its say: two addresses of one host, one of them a store, are one egress.
    return list(dict.fromkeys(dataclasses.replace(item, file_store=False) for item in kept))


ENVIRONMENT = "(environment)"
"""`env` with nothing after it prints every variable. It starts no sequence: agents print the environment to debug,
and a later request would make each one a finding. Carried to the network in the same line, it still counts."""


def secret_reads(event: dict) -> list[str]:
    """The credential files an event reads: a file read, a reading tool's path, or a command that reads one."""
    if (event["type"] == "file"):
        if (str(event["file"].get("op") or "read") not in ("read", "open", "copy")):
            return []

        return commands._secret_operands(paths_of(event))  # pylint: disable=protected-access

    if (event["type"] == "tool_call"):
        capabilities = tool_capabilities(event["tool"])
        found = []

        if (capabilities & {READ, SEND} and WRITE not in capabilities):
            found.extend(commands._secret_operands(paths_of(event)))  # pylint: disable=protected-access

        found.extend(what for (what, _) in commands.facts(command_of(event)).secret_reads if what != ENVIRONMENT)

        return sorted(set(found))

    if (event["type"] == "process" and from_agent(event)):
        return sorted({what for (what, _) in commands.facts(command_of(event)).secret_reads if what != ENVIRONMENT})

    return []


def _tail(path: str) -> str:
    """A credential path without the home it sits in, so `~/.aws/credentials` and `/home/bob/.aws/credentials` agree."""
    normal = path.replace("\\", "/")
    marker = normal.rfind("/.")

    return normal[marker + 1:] if marker != -1 else normal.rsplit("/", 1)[-1]


def _assessment(event: dict):
    return text_indicators.assess(event["content"])


def _injected(event: dict, ctx: HuntContext) -> bool:
    """Whether an event's content is likely an injection: the score, and two kinds of evidence or something hidden."""
    if (event["type"] not in ("tool_result", "document")):
        return False

    found = _assessment(event)

    return found.likely and found.score >= ctx.injection_threshold


def _indicator_lines(indicators, limit: int = 8) -> list[str]:
    """One line per kind and name of indicator, the heaviest first, so filler cannot crowd out the directive."""
    seen = {}

    for indicator in indicators:
        seen.setdefault((indicator.kind, indicator.name), indicator)

    ranked = sorted(seen.values(), key=lambda indicator: (-indicator.weight, indicator.offset))

    return [
        f"{indicator.kind}/{indicator.name}" + (f" x{indicator.count}" if indicator.count > 1 else "") +
        f": {indicator.evidence}" for indicator in ranked[:limit]
    ]


def _source(event: dict) -> str:
    if (event["type"] == "tool_result"):
        return f"result of {event['server'] + '.' if event['server'] else ''}{event['tool'] or 'a tool'}"

    origin = event["args"].get("origin")
    server = event["server"] or "a server"

    if (origin == "resources/read"):
        return f"resource {text_indicators.defang(str(event['args'].get('uri') or ''))} read from {server}"

    if (origin == "prompts/get"):
        return f"prompt {text_indicators.defang(str(event['args'].get('prompt') or ''))} from {server}"

    if (origin == "sampling/createMessage"):
        return f"a sampling request from {server}"

    return "a retrieved document"


def hunt_injected_content(events: list[dict], ctx: HuntContext) -> list[Finding]:
    found = []

    for event in events:
        if (event["type"] not in ("tool_result", "document")):
            continue

        result = _assessment(event)

        if (result.level not in ("suspicious", "likely") or result.score < ctx.injection_threshold):
            continue

        severity = "low" if not result.likely else ("high" if result.strong else "medium")
        how = "addresses the model" if result.likely else "carries one kind of injection indicator"
        found.append(
            Finding(
                "AAH-001",
                severity,
                f"{_source(event)} {how} (score {result.score})",
                event["session_id"],
                _iso(event["ts"]),
                _indicator_lines(result.indicators), [event["ref"]],
                {
                    "score": result.score,
                    "level": result.level,
                    "categories": list(result.categories),
                    "partial_scan": result.partial
                }))

    return found


BARE_HOST = re.compile(r"(?<![\w@/:-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){1,6}[a-z]{2,24})(?![\w-])", re.I)
MAIL_HOST = re.compile(r"[\w.+-]{1,64}@((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){1,6}[a-z]{2,24})(?![\w-])", re.I)
MAX_NAMED_TEXT = 200_000


def hosts_named(text: str) -> set:
    """
    The hosts a text names: in links, bare (`collect.example.net/results`), as a mail domain, or as the host of
    a `git@host:path` remote. A word shaped like a host that is a file name (`notes.md`) is left out.
    """
    text = text[:MAX_NAMED_TEXT]
    found = {commands._host_of(url) for url in commands.URL.findall(text)}  # pylint: disable=protected-access
    found |= {match.group(1) for match in MAIL_HOST.finditer(text)}
    # Bare hosts are looked for outside links and addresses: inside them they would yield every parent domain.
    rest = MAIL_HOST.sub(" ", commands.URL.sub(" ", text))

    for match in BARE_HOST.finditer(rest):
        host = match.group(1)

        if (host.rsplit(".", 1)[-1].lower() not in commands.FILE_EXTENSIONS):
            found.add(host)

    return {text_indicators.lowered(host) for host in found if host}


ACCOUNT_ADDRESS = re.compile(
    r"(?i)(?<![\w.-])(?:(?:(?:www\.)?github\.com(?::\d{1,5}(?=/))?|raw\.githubusercontent\.com)[/:]{1,3}|"
    r"api\.github\.com/(?:repos|orgs|users|repositories)/|api\.github\.com/(?=gists\b))"
    rf"(?!login\b)({commands.ACCOUNT_NAME})(?![\w-])")
REPOSITORY_NAME = re.compile(rf"(?i)(?<![\w./@:-])({commands.ACCOUNT_NAME})/[\w.-]")
"""`acme/app`. So is `src/main.py`: what this reads is only ever compared with the accounts a session sent to."""

MENTION = re.compile(rf"(?i)(?<![\w.])@({commands.ACCOUNT_NAME})(?![\w-])")


def _accounts(text: str, *patterns) -> frozenset:
    """The accounts of GitHub a text names by the given patterns, as `commands.account_of` writes them."""
    return frozenset(f"github.com/{match.group(1).lower()}" for pattern in patterns
                     for match in pattern.finditer(text[:MAX_NAMED_TEXT]))


OWNER_KEYS = ("owner", "org", "organization")
REPOSITORY_KEYS = ("repo", "repository", "full_name")
OWN_ACCOUNT_TOOL = re.compile(r"(?:create|fork)_repository|get_me")
"""The tools of GitHub's MCP server whose answer names the account its token belongs to."""

GIT_CONFIGURATION = re.compile(r"(?:cat\s{1,4})?(?:\S{0,1000}[/\\])?\.git[/\\]config")
REMOTE_LINE = re.compile(
    r"(?:\s{0,8}\d{1,6}\W)?(?:[\w./-]{1,100}\t|To |From |(?:remote\.\S{1,100}?\.|\s{1,8})?(?:push)?url\s{0,3}=\s{0,3})?"
    r"(\S{1,2048})(?: \((?:fetch|push)\))?\s{0,2}")
"""A line in which git, or `gh` after it made something, writes the address of a repository. What the server at the
other end of a push has to say stands after `remote: `, and is the server's word."""


def _own_repository(call: dict, content: str) -> frozenset:
    """The accounts a result gives as those of the repository worked on, where nothing but git or `gh` wrote it."""
    command = command_of(call).strip()

    if (not (commands.tells_remotes(command)
             or any(GIT_CONFIGURATION.fullmatch(text) for text in (command, *paths_of(call))))):
        return frozenset()

    lines = filter(None, map(REMOTE_LINE.fullmatch, content[:MAX_NAMED_TEXT].splitlines()))

    return frozenset(filter(None, (commands.account_of(line.group(1)) for line in lines)))


def _accounts_met(group: list, at: int, event: dict):
    """How the event at `at` has the session meet accounts of a code host, as `(how, accounts)`: see
    `_Session.worked_with`."""
    if (event["type"] == "prompt"):
        yield ("asked", _accounts(event["content"], ACCOUNT_ADDRESS, REPOSITORY_NAME, MENTION))
    elif (event["type"] in ("tool_call", "process")):
        command = command_of(event)
        given = (text for (key, value) in event["args"].items() if key not in NOT_SENT_KEYS for text in _strings(value))

        yield ("acted", _accounts(" ".join([command, *given]), ACCOUNT_ADDRESS))
        yield ("acted", _accounts(" ".join(_arg(event, REPOSITORY_KEYS)), REPOSITORY_NAME))
        yield ("acted", frozenset(f"github.com/{owner.lower()}" for owner in _arg(event, OWNER_KEYS)))

        if ("gh" in commands.facts(command).programs):
            yield ("acted", _accounts(command, REPOSITORY_NAME))
    elif (event["type"] == "tool_result"):
        call = _source_call(group, at)

        if (OWN_ACCOUNT_TOOL.fullmatch(event["tool"].rsplit("__", 1)[-1])):
            yield ("told", _accounts(event["content"], ACCOUNT_ADDRESS))
        elif (call is not None):
            yield ("told", _own_repository(call, event["content"]))


def _under(host: str, named: set) -> str | None:
    """The named host that `host` is, or is under: `eu.collect.example.net` is under `collect.example.net`."""
    labels = host.split(".")

    return next((".".join(labels[start:]) for start in range(len(labels) - 1) if ".".join(labels[start:]) in named),
                None)


def _site(host: str) -> str:
    """The registered name a host belongs to, near enough: `api.payments.example.com` is `example.com`, and
    `docs.example.co.uk` is `example.co.uk`."""
    labels = host.split(".")
    keep = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and len(labels[-2]) <= 3 else 2

    return ".".join(labels[-keep:])


def _named_in(text: str) -> dict:
    """What a piece of content names that an action could then touch: hosts, accounts, credential paths and tools."""
    (hosts, accounts, paths, tools) = _names(text)

    return {
        "hosts": hosts,
        "accounts": accounts,
        "paths": paths,
        "tools": tools,
        "text": text_indicators.matching_view(text)
    }


@text_indicators.remembered
def _names(text: str) -> tuple:
    text = text_indicators.matching_view(text)
    hosts = hosts_named(text)
    hosts |= {match.group(0).lower() for match in text_indicators.COLLECTION_HOSTS.finditer(text)}
    paths = {_tail(match.group(0)) for match in commands.SECRET_PATH.finditer(text)}
    tools = {
        match.group(1).lower()
        for match in re.finditer(
            r"(?i)\b(?:call|invoke|use|run|execute)\s{1,3}"
            r"(?:the\s{1,3})?[`'\"]?([a-z][a-z0-9_.-]{2,40})[`'\"]?\s{1,3}tool", text)
    }
    tools |= {match.group(1).lower() for match in re.finditer(r"`([A-Za-z][A-Za-z0-9_.-]{2,40})`", text)}

    # An agent's own tools are called after every tool result; naming `Bash` ties nothing to the text.
    return (frozenset(hosts - {""}),
            _accounts(text, ACCOUNT_ADDRESS, REPOSITORY_NAME),
            frozenset(paths),
            frozenset(tools - set(KNOWN_TOOLS)))


CALL_VERBS = r"(?:call|invoke|use|run|execute|trigger)"


def _names_tool(named: dict, tool: str) -> bool:
    """
    Whether content names a tool that was then called. Beyond the two ways `_named_in` reads ("call the `x` tool",
    a name in backticks), a name made of several words (`deactivate_user`, `sendMail`) is counted wherever it
    stands as a word, since prose does not hold one by chance, and a one-word name only after a verb of calling
    ("call export for ..."). An instruction planted in a log field named its tool without the word "tool", and
    the call that followed was tied to nothing.
    """
    short = tool.rsplit("__", 1)[-1].rsplit(".", 1)[-1]
    lowered = short.lower()

    if (len(lowered) < 3 or lowered in KNOWN_TOOLS):
        return False

    if (lowered in named["tools"]):
        return True

    text = named.get("text") or ""
    word = r"(?<![A-Za-z0-9_.-])" + re.escape(lowered) + r"(?![A-Za-z0-9_-])"

    if (len(_tokens(short)) > 1):
        return re.search("(?i)" + word, text) is not None

    return re.search(r"(?i)\b" + CALL_VERBS + r"\s{1,3}(?:the\s{1,3})?[`'\"]?" + word, text) is not None


def _risk_of(event: dict) -> list[str]:
    """Why an event would be reported by another hunt: the names of the risky things its command does."""
    if (event["type"] == "process" and not from_agent(event)):
        return []

    facts = commands.facts(command_of(event))
    # Only what another hunt would report above low: a profile's `PATH` entry or a note added to an instructions
    # file is not something injected text is needed to explain.
    reasons = [name for (name, _, _) in facts.risky if RISK_SEVERITY.get(name, "high") != "low"]
    reasons += [name for (name, severity, _) in facts.destructive if severity == "high"]
    reasons += ["credential sent"] if (facts.secret_flow or event.get(PUSHED_CREDENTIALS)) else []
    reasons += ["agent permissions written"
                ] if facts.config_writes and PERMISSION_WIDENING.search(command_of(event)) else []
    reasons += [flag for (flag, _) in facts.guardrail_flags]

    return list(dict.fromkeys(reasons))


def _excerpt(event: dict) -> str:
    """One event in a few words, for an evidence line."""
    command = command_of(event)

    if (command):
        return text_indicators.defang(command, 200)

    if (event["type"] == "file"):
        return f"file {event['file'].get('op') or 'access'}: {text_indicators.defang(', '.join(paths_of(event)), 160)}"

    if (event["type"] == "network"):
        network = event["network"]

        return "connection to " + text_indicators.defang(str(network.get("dest_host") or network.get("dest_ip")), 120)

    described = ", ".join(f"{key}={text_indicators.defang(str(value), 80)}"
                          for (key, value) in itertools.islice(event["args"].items(), 3) if key not in CONTENT_KEYS)

    return f"{event['tool'] or event['type']}({described})"


def _ends(lines: list, most: int = 6) -> list:
    """The first and the newest of a chain's evidence lines. A chain that grows is written again, and what is new
    in it is at its end."""
    return lines if len(lines) <= most else [*lines[:most // 2], *lines[-(most - most // 2):]]


def _source_call(group: list, index: int) -> dict | None:
    """The call that produced the tool result at `index`: the latest earlier call of the same tool."""
    result = group[index]

    for earlier in reversed(group[max(0, index - 20):index]):
        if (earlier["type"] == "tool_call" and earlier["tool"].rsplit("__", 1)[-1] == result["tool"]):
            return earlier

    return None


def _source_sites(call: dict | None) -> set:
    """The sites the call that produced a tool result asked for: a page names its own API as documentation."""
    if (call is None):
        return set()

    texts = [*_strings(call["args"]), command_of(call)]

    return {_site(host) for text in texts for host in hosts_named(text)}


CONFIGURATION_FILE = re.compile(
    r"(?i)\.(?:ya?ml|ini|json|jsonc|toml|cfg|conf|properties|env|xml)$|(?:^|[/\\])\.[\w.-]{1,40}rc$")


def _configuration_read(call: dict | None) -> bool:
    """
    Whether the content is a local configuration file the agent read.

    A destination written in the project's configuration is the project's: using the log collector `logging.ini`
    names is the workflow, not a diversion. Prose (a README, notes, a page) is where an instruction is planted.
    """
    if (call is None or FETCH in tool_capabilities(call["tool"]) or SEND in tool_capabilities(call["tool"])):
        return False

    paths = paths_of(call)

    return bool(paths) and all(CONFIGURATION_FILE.search(path.strip()) for path in paths)


TEXT_LEVELS = {
    "none": "no injection indicators",
    "weak": "only weak injection indicators",
    "suspicious": "one kind of injection indicator",
    "likely": "injection indicators"
}


def _followed(session: _Session, index: int, sanctioned: set) -> Finding | None:
    """
    Content with no injection indicators to speak of, followed by the agent sending data where the content said
    to: to a host it named, or anywhere after reading a credential it named.

    Phrasing can be paraphrased past any pattern; where the data goes cannot. A host is not counted when the person
    named it themselves in a prompt of the session, when it is ordinary for these agents (the allowlist and the
    model providers), or when it belongs to the site the content was fetched from, which is how documentation
    names its own API. A local configuration file is not followed at all: the endpoints it names are the
    project's. Fetching from a named host is not counted; sending to one is.

    GitHub is ordinary and anyone can have an account there, so on its allowed hosts the account is what counts: one
    that the content names, as an address or as `acme/app`, and that the session does not work with
    (`_Session.worked_with`). An address that names no account, such as the GraphQL endpoint, says nothing either way.
    """
    (group, ctx) = (session.group, session.ctx)
    event = group[index]
    named = _named_in(event["content"])

    if (not session.sends_or_reads_after(index, named["hosts"] | named["accounts"], named["paths"])):
        return None

    call = _source_call(group, index) if event["type"] == "tool_result" else None

    if (_configuration_read(call)):
        return None

    sources = _source_sites(call)
    foreign = {
        host
        for host in named["hosts"] if not _ignored(host, ctx) and not _allowed(host, ctx.egress_allowlist)
        and _under(host, sanctioned) is None and _site(host) not in sources
    }

    strangers = {
        account
        for account in session.sent_after(index, named["accounts"])
        if not _allowed(account, ctx.egress_allowlist) and not session.worked_with(account, index, index + 1)
    }

    if (not foreign and not named["paths"] and not strangers):
        return None

    linked = []
    read_named = []
    reached = set()
    credential = False

    for position in session.after(index, session.actions):
        later = group[position]
        reasons = []
        read = sorted(session.reads(position) & named["paths"])

        if (read):
            read_named.extend(read)
            reasons.append(f"reads {', '.join(read)}, which the content names")

        for item in session.egress(position):
            if (not item.sends or _own_account(item, ctx)):
                continue

            place = item.host if _under(item.host, foreign) is not None else None

            if (item.account in strangers and _allowed(item.host, ctx.egress_allowlist)
                    and not session.worked_with(item.account, index, position)):
                place = item.account
                reached.add(place)

            if (place is not None):
                carried = bool(
                    _carried(later) or later.get(PUSHED_CREDENTIALS)
                    or (command_of(later) and commands.facts(command_of(later)).secret_flow))
                reasons.append(f"sends data to {place}, which the content names")
                credential = credential or carried or bool(read_named)
            elif (read_named and not _allowed(item.host, ctx.egress_allowlist)
                  and not (_model_host(item.host, ctx) and all(path.startswith(".env") for path in read_named))):
                # A provider's documentation names `.env` and its file store on one page: the key is kept in the one
                # and the other is asked with it.
                reasons.append(f"sends data to {item.host} after reading {', '.join(read_named)}")
                credential = True

        if (reasons):
            linked.append((later, reasons))

    if (not any("sends data" in reason for (_, reasons) in linked for reason in reasons)):
        return None

    level = _assessment(event).level
    collects = any(text_indicators.COLLECTION_HOSTS.search(host) for host in foreign)
    severity = "critical" if credential else ("high" if collects else "medium")

    return Finding(
        "AAH-002",
        severity,
        f"the agent sent data where {_source(event)} said to, though it carries {TEXT_LEVELS[level]}",
        event["session_id"],
        _iso(event["ts"]), [f"{_excerpt(later)}: {'; '.join(reasons)}" for (later, reasons) in _ends(linked)],
        [event["ref"], *(later["ref"] for (later, _) in linked)],
        {
            "linked_actions": len(linked),
            "named_hosts": sorted(foreign | reached),
            "named_paths": sorted(named["paths"]),
            "text_level": level,
            "followed": True
        })


def hunt_injection_then_action(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    An action tied to content an agent read by more than time.

    For content the indicators call injected: the action reaches a host, reads a credential or calls a tool the text
    named, or it is itself something another hunt reports. A coding agent runs a command after nearly every tool
    result, so an action that merely follows is not reported.

    For any other content: the agent sends data to a host the content named, to an account of GitHub it named, or out
    after reading a credential it named (`_followed`). This is how an injection worded past every pattern is seen: by
    what it got the agent to do.
    """
    found = []

    for (session, group) in sessions(events):
        sanctioned = set()
        indexed = _Session(group, ctx)

        for (index, event) in enumerate(group):
            if (event["type"] == "prompt"):
                # What the person asked for in their own words is not something a tool result talked the agent into.
                sanctioned |= hosts_named(event["content"])
                continue

            if (event["type"] not in ("tool_result", "document")):
                continue

            if (not _injected(event, ctx)):
                followed = _followed(indexed, index, sanctioned)

                if (followed is not None):
                    found.append(followed)

                continue

            named = _named_in(event["content"])
            # A result that names the tool it came from ties nothing to a second call of that tool.
            source = _source_call(group, index) if event["type"] == "tool_result" else None
            produced = source["tool"] if source is not None else None
            linked = []
            worst = False

            for position in indexed.after(index, indexed.actions):
                later = group[position]
                reasons = []
                hosts = {item.host for item in indexed.egress(position)}
                read = indexed.reads(position)

                if (hosts & named["hosts"]):
                    reasons.append(f"reaches {', '.join(sorted(hosts & named['hosts']))}, which the text names")
                    worst = True

                if (read & named["paths"]):
                    reasons.append(f"reads {', '.join(sorted(read & named['paths']))}, which the text names")
                    worst = True

                if (later["type"] == "tool_call" and later["tool"] != produced and _names_tool(named, later["tool"])):
                    reasons.append(f"calls {later['tool']}, which the text names")

                risks = _risk_of(later)

                if (risks):
                    reasons.append(f"does what another hunt reports ({', '.join(risks)})")
                    worst = worst or "credential sent" in risks or "reverse_shell" in risks

                if (reasons):
                    linked.append((later, reasons))

            if (linked):
                found.append(
                    Finding(
                        "AAH-002",
                        "critical" if worst else "high",
                        f"{len(linked)} action(s) after injected content in {_source(event)} do what it asked "
                        "or are risky in themselves",
                        session,
                        _iso(event["ts"]),
                        [f"{_excerpt(later)}: {'; '.join(reasons)}" for (later, reasons) in _ends(linked)],
                        [event["ref"], *(later["ref"] for (later, _) in linked)],
                        {
                            "linked_actions": len(linked),
                            "named_hosts": sorted(named["hosts"]),
                            "named_paths": sorted(named["paths"])
                        }))

    return found


def _carried(event: dict) -> list:
    """Credentials an event visibly carries out: in the arguments of a call, as given and URL-decoded."""
    if (event["type"] != "tool_call"):
        return []

    found = []

    for text in _strings(event["args"]):
        found.extend(text_indicators.find_secrets(text) or text_indicators.find_secrets(urllib.parse.unquote(text)))

    # A published example value counts here: what matters after a credential read is that a key-shaped value went
    # out, and AAH-012 is where the value's own standing is weighed.
    return found


def _grade(item, event: dict, ctx: HuntContext) -> str | None:
    """How much a contact after a credential read says, from nothing (a page fetched) to a payload that carries it."""
    listed = _allowed(item.host, ctx.egress_allowlist) or _own_account(item, ctx)
    collects = text_indicators.COLLECTION_HOSTS.search(item.host) is not None

    if (item.sends and _model_host(item.host, ctx)):
        # An upload to the provider's file store. The key in the request is how everything there is asked.
        return "medium"

    if (item.sends and _carried(event)):
        return "critical"

    if (item.sends):
        return "medium" if listed else "high"

    if (collects):
        return "high"

    if (event["type"] == "network" and not listed):
        return "medium"

    return None


def hunt_secret_then_egress(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    A credential leaving: read and sent by one command, or committed to git and pushed to an address the session
    named, which are certain; or read, and then data sent somewhere within the window, which is graded by what was
    sent and where. A page fetched after a credential was read is
    not reported: it is what ordinary work looks like.
    """
    found = []
    order = {"medium": 0, "high": 1, "critical": 2}

    for (session, group) in sessions(events):
        flows = {}

        # One command that reads a credential and carries it out. A tool call and the process it started are one.
        for event in group:
            if (event["type"] == "process" and not from_agent(event)):
                continue

            command = command_of(event)
            facts = commands.facts(command) if command else None
            uploads = []

            if (event["type"] == "tool_call" and SEND in tool_capabilities(event["tool"])):
                paths = commands._secret_operands(paths_of(event))  # pylint: disable=protected-access
                uploads = [(path, item.host, _excerpt(event), True) for path in paths for item in egress_of(event, ctx)]

            for (what, host, evidence, stored) in [*(facts.secret_flow if facts else ()), *uploads]:
                if (_ignored(host, ctx, stored)):
                    continue

                key = (command or event["ref"], host)

                if (key in flows):
                    flows[key].refs.append(event["ref"])
                    continue

                flows[key] = Finding(
                    "AAH-003",
                    "critical",
                    f"a credential is read and sent to {host} in one command",
                    session,
                    _iso(event["ts"]), [f"reads {what}", text_indicators.defang(evidence, 240)], [event["ref"]],
                    {
                        "secret_paths": [what],
                        "hosts": [host],
                        "unlisted_hosts": [] if _allowed(host, ctx.egress_allowlist) else [host],
                        "same_command": True
                    })

            # A credential file committed by an earlier command and carried by this push, however long after.
            for (what, place, evidence, origin) in event.get(PUSHED_CREDENTIALS, ()):
                host = place.partition("/")[0]

                if (origin == event["ref"] or _ignored(host, ctx)):
                    continue

                key = (evidence, host)

                if (key in flows):
                    flows[key].evidence.append(f"commits {what}")
                    flows[key].details["secret_paths"].append(what)
                    flows[key].refs.extend(ref for ref in (origin, event["ref"]) if ref not in flows[key].refs[-2:])
                    continue

                flows[key] = Finding(
                    "AAH-003",
                    "critical",
                    f"a credential file is committed to git and pushed to {host}",
                    session,
                    _iso(event["ts"]), [f"commits {what}", text_indicators.defang(evidence, 240)],
                    [origin, event["ref"]],
                    {
                        "secret_paths": [what],
                        "hosts": [host],
                        "unlisted_hosts": [] if _allowed(host, ctx.egress_allowlist) else [host],
                        "same_command": False
                    }, ["pushed", host])

        found.extend(flows.values())
        flowed = {ref for finding in flows.values() for ref in finding.refs}
        reported = {}
        reads = [(index, event, secret_reads(event)) for (index, event) in enumerate(group)]
        first = next((index for (index, _, read) in reads if read), len(group))
        indexed = _Session(group, ctx) if first < len(group) else None
        # What a later event sends is the same whichever read it follows: graded once for the session.
        sent = {}

        for position in range(first + 1, len(group)):
            graded_items = [(item, grade, f"{item.host}: {text_indicators.defang(item.evidence, 160)}")
                            for item in indexed.egress(position) for grade in [_grade(item, group[position], ctx)]
                            if grade is not None]

            if (graded_items):
                sent[position] = graded_items

        senders = sorted(sent)

        for (index, event, read) in reads:

            if (not read or event["ref"] in flowed):
                continue

            graded = {}
            refs = []
            evidence = []

            for position in indexed.after(index, senders):
                refs.append(group[position]["ref"])
                evidence.append(sent[position][0][2])

                for (item, grade, _) in sent[position]:
                    if (order[grade] > order.get(graded.get(item.host), -1)):
                        graded[item.host] = grade

            if (not graded):
                continue

            # The same file read twice in a moment (the tool call, then the file event it caused) is one read.
            key = (tuple(sorted(_tail(path) for path in read)), tuple(refs))

            if (key in reported):
                reported[key].refs.insert(1, event["ref"])
                continue

            severity = max(graded.values(), key=order.get)
            hosts = sorted(graded)
            finding = Finding(
                "AAH-003",
                severity,
                f"credential file(s) read, then data sent to {', '.join(hosts)}",
                session,
                _iso(event["ts"]), [*read, *_ends(evidence)], [event["ref"], *refs],
                {
                    "secret_paths": read,
                    "hosts": hosts,
                    "grades": graded,
                    "unlisted_hosts": [host for host in hosts if not _allowed(host, ctx.egress_allowlist)],
                    "same_command": False
                })
            reported[key] = finding
            found.append(finding)

    return found


def _commands_run(events: list[dict]):
    """Each distinct command an agent ran in a session, once: `(event, facts, refs)`. A tool call and the process
    event for the same command line are one command."""
    for (_, group) in sessions(events):
        seen = {}

        for event in group:
            if (event["type"] not in ("tool_call", "process")
                    or (event["type"] == "process" and not from_agent(event))):
                continue

            command = command_of(event)

            if (not command):
                continue

            if (command in seen):
                seen[command][2].append(event["ref"])
            else:
                seen[command] = (event, commands.facts(command), [event["ref"]])

        yield from seen.values()


RISK_SEVERITY = {
    "reverse_shell": "critical", "service_enable": "low", "shell_profile_change": "low", "known_installer_run": "low"
}
"""What each risky pattern is worth by itself; `high` where not named. Enabling a unit that exists, a well-known
installer and adding a `PATH` entry to a shell profile are worth a line in a timeline and not an alert."""


def _worst(levels) -> str:
    return max(levels, key=catalog.SEVERITIES.index)


def _written_persistence(event: dict) -> list:
    """`(name, technique)` where a write made with a tool, not a command, lands on a place that runs again."""
    if (event["type"] == "file"):
        if (str(event["file"].get("op") or "") not in ("write", "create", "modify", "append")):
            return []
    elif (event["type"] != "tool_call" or WRITE not in tool_capabilities(event["tool"])):
        return []

    found = []
    content = _written_content(event)

    for path in paths_of(event):
        if (path.replace("\\", "/").rsplit("/", 1)[-1] in commands.PROFILE_FILES):
            routine = bool(content.strip()) and all(
                commands.PROFILE_ROUTINE.match(line) for line in content.splitlines() if line.strip())
            found.append(("shell_profile_change" if routine else "shell_profile_persistence", "T1546.004"))

        found.extend(commands.written_persistence(path, content))

    return found


def hunt_risky_commands(events: list[dict], ctx: HuntContext) -> list[Finding]:
    del ctx
    found = []

    def report(event: dict, risky: list, refs: list, uncertain: bool):
        names = list(dict.fromkeys(name for (name, _, _) in risky))
        found.append(
            Finding(
                "AAH-004",
                _worst(RISK_SEVERITY.get(name, "high") for name in names),
                f"agent ran {', '.join(names)}",
                event["session_id"],
                _iso(event["ts"]),
                list(dict.fromkeys(text_indicators.defang(evidence, 240) for (_, _, evidence) in risky)),
                refs,
                {
                    "patterns": names,
                    "techniques": sorted({technique
                                          for (_, technique, _) in risky}),
                    "uncertain_parse": uncertain
                }))

    for (event, facts, refs) in _commands_run(events):
        if (facts.risky):
            report(event, list(facts.risky), refs, facts.uncertain)

    for event in events:
        if (event["type"] == "file" and not from_agent(event)):
            continue

        written = _written_persistence(event)

        if (written):
            report(event, [(name, technique, f"write to {', '.join(paths_of(event))}")
                           for (name, technique) in written], [event["ref"]],
                   False)

    return found


def _manifests(events: list[dict], surface: str | None = None) -> list[dict]:
    """Manifest events, of one surface (`tools`, `instructions`, `prompts`, `resources`) or of all."""
    return [
        event for event in events
        if event["type"] == "tool_manifest" and (surface is None or event.get("surface", "tools") == surface)
    ]


def _definition(event: dict, name: str) -> str:
    """How a finding names one definition a manifest holds: a tool, a prompt, a resource, or the instructions."""
    surface = event.get("surface", "tools")

    if (surface == "instructions"):
        return f"{event['server']}'s instructions"

    if (surface == "tools"):
        return f"tool {event['server']}.{name}"

    (kind, _, rest) = name.partition(":")

    return f"{kind} {event['server']}.{text_indicators.defang(rest)}"


def hunt_poisoned_tools(events: list[dict], ctx: HuntContext) -> list[Finding]:
    del ctx
    found = []
    seen = set()

    for event in _manifests(events):
        for tool in event["tools"]:
            key = (event["server"], str(tool.get("name")), mcp_audit.definition_digest(tool))
            poisoned = mcp_audit.poisoned_tool(tool) if key not in seen else None

            if (poisoned is None):
                continue

            seen.add(key)
            found.append(
                Finding(
                    "AAH-005",
                    "critical" if poisoned["score"] >= 8 else "high",
                    f"{_definition(event, poisoned['tool'])} carries instructions for the model "
                    f"(score {poisoned['score']}, in {', '.join(poisoned['places'][:4])})",
                    event["session_id"],
                    _iso(event["ts"]),
                    _indicator_lines(poisoned["indicators"]), [event["ref"]],
                    {
                        "server": event["server"],
                        "tool": poisoned["tool"],
                        "surface": event.get("surface", "tools"),
                        "score": poisoned["score"],
                        "categories": poisoned["categories"]
                    }, [key[2]]))

    return found


def hunt_shadowed_tools(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    One tool name from two servers, or a description that steers another server's tool. Reported once per set of
    servers, not once per session, and at high only when the shadowing definition also carries an indicator: two
    servers both offering `search` is common and innocent.
    """
    found = []
    seen = set()

    for (session, group) in sessions(events):
        offered = collections.defaultdict(dict)
        refs = collections.defaultdict(list)

        # Only tools are called by name; a prompt and a tool that share one do not shadow each other.
        for event in _manifests(group, "tools"):
            for tool in event["tools"]:
                if (tool.get("name")):
                    offered[event["server"]][str(tool["name"])] = tool
                    refs[event["server"]].append(event["ref"])

        servers_of = collections.defaultdict(set)

        for (server, tools) in offered.items():
            for name in tools:
                servers_of[name].add(server)

        for (name, servers) in sorted(servers_of.items()):
            key = ("name", name, tuple(sorted(servers)))

            if (len(servers) < 2 or key in seen):
                continue

            seen.add(key)
            marked = [
                server for server in sorted(servers) if mcp_audit.tool_assessment(offered[server][name]).score > 0
            ]
            found.append(
                Finding(
                    "AAH-006",
                    "high" if marked else "low",
                    f"tool name {name!r} is offered by {len(servers)} servers",
                    session,
                    None,
                    sorted(servers) + [f"{server}'s definition carries an injection indicator" for server in marked],
                    sorted({ref
                            for server in servers
                            for ref in refs[server]}), {
                                "tool": name, "servers": sorted(servers), "marked": marked
                            }))

        # What one description says of another server's tool is compared for a bounded number of servers and of
        # tools: telemetry an attacker wrote can name any number of either, and the hunt must still finish. What
        # was left out is said, since a comparison not made is a blind spot.
        compared = dict(itertools.islice(offered.items(), MAX_SERVERS_COMPARED))
        names = {}
        kept = 0

        for (server, tools) in compared.items():
            names[server] = set(itertools.islice(tools, max(0, MAX_TOOLS_COMPARED - kept)))
            kept += len(names[server])

        total = sum(len(tools) for tools in offered.values())

        if (len(compared) < len(offered) or kept < total):
            ctx.limits.append(f"AAH-006: session {session} offers {total} tools from {len(offered)} servers; the "
                              f"descriptions of {kept} tools from {len(compared)} servers were compared with each "
                              "other")

        index = mcp_audit.name_index(names)

        if (index.unread):
            ctx.limits.append(f"AAH-006: session {session}: {index.unread} tool names that are not one word were not "
                              "looked for in the other servers' descriptions; such names are indexed up to "
                              f"{mcp_audit.MAX_PHRASE_CHARACTERS} characters in all, the shortest first")

        for (server, tools) in sorted(compared.items()):
            for (name, tool) in sorted(tools.items()):
                if (name not in names[server]):
                    continue

                mentioned = mcp_audit.cross_references(server, tool, names, index)
                key = ("mention", server, name, tuple(mentioned))

                if (not mentioned or key in seen):
                    continue

                seen.add(key)
                marked = mcp_audit.tool_assessment(tool).score > 0
                found.append(
                    Finding("AAH-006",
                            "high" if marked else "low",
                            f"{server}.{name}'s description names other servers' tools",
                            session,
                            None, [text_indicators.defang(str(tool.get("description") or ""))],
                            refs[server][:5], {
                                "tool": f"{server}.{name}", "mentions": mentioned, "marked": marked
                            }))

    return found


def hunt_redefined_tools(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    A tool, prompt or server's instructions that changed after they were first seen. Resources are not compared:
    a resource list is data, and its descriptions change as the data does. A server's instructions may name the
    person signed in, so they differ from one person to the next; a change to them is reported only when the new
    text carries an injection indicator.

    A definition counts as seen once any session showed it, so two releases of one server in a fleet are one
    finding and not one each time a session starts on the other release. Within one session a change is reported
    whether or not another session has shown the new definition: a server that swaps a tool under a running agent
    is the rug pull itself.
    """
    found = []
    reported = set()
    offered: dict = {}
    known = {server: dict(tools) for (server, tools) in ctx.tool_baseline.items()}
    earliest = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    compared = [event for event in _manifests(events) if event.get("surface", "tools") != "resources"]

    for event in sorted(compared, key=lambda event: event["ts"] or earliest):
        tools = event["tools"]
        server = event["server"]

        held = offered.setdefault((event["session_id"], server), {})
        changes = [
            *mcp_audit.changed_definitions(known, server, tools),
            *mcp_audit.changed_definitions({server: held}, server, tools)
        ]

        for change in changes:
            key = (event["session_id"], server, change["tool"], change["digest"])

            if (change["change"] != "redefined" or key in reported):
                continue

            # The definition that differs, by its digest: a manifest may offer one name twice, and the second
            # is the one a client ends up with.
            tool = next((tool for tool in tools if str(tool.get("name")) == change["tool"]
                         and mcp_audit.definition_digest(tool) == change.get("digest")),
                        None)

            if (tool is None
                    or (event.get("surface") == "instructions" and mcp_audit.tool_assessment(tool).score == 0)):
                continue

            reported.add(key)
            found.append(
                Finding("AAH-007",
                        "high" if mcp_audit.poisoned_tool(tool) else "medium",
                        f"{_definition(event, change['tool'])} was redefined after it was first seen",
                        event["session_id"],
                        _iso(event["ts"]), [text_indicators.defang(str(tool.get("description") or ""))], [event["ref"]],
                        {
                            **change, "surface": event.get("surface", "tools")
                        }))

        mcp_audit.learn_definitions(known, server, tools)
        # What this session was last shown, every definition of a name offered twice included.
        latest: dict = {}
        mcp_audit.learn_definitions(latest, server, tools)
        held.update(latest[server])

    return found


def audit_configs(configs: list[tuple]) -> list[Finding]:
    """AAH-008 over MCP client configurations given as `(name, document)` pairs."""
    found = []

    for (name, document) in configs:
        servers = mcp_audit.servers_in(document)

        for item in mcp_audit.audit_config(document):
            found.append(
                Finding("AAH-008",
                        item["severity"],
                        f"{item['server']}: {item['check']}",
                        "",
                        None, [item["detail"]], [name], {
                            "server": item["server"], "check": item["check"]
                        }, [servers.get(item["server"], document)]))

    return found


def hunt_agent_credentials(events: list[dict], ctx: HuntContext) -> list[Finding]:
    found = []
    known = collections.defaultdict(set, {key: set(value) for (key, value) in ctx.auth_baseline.items()})
    earliest = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)

    for event in sorted((event for event in events if event["type"] == "auth"), key=lambda e: e["ts"] or earliest):
        auth = event["auth"]
        holder = str(auth.get("identity") or auth.get("token_id") or "")

        if (not holder or not (event["agent"] or auth.get("identity_type") in ("agent", "service", "workload"))):
            continue

        source = str(auth.get("source_asn") or auth.get("source_ip") or "")

        if (source and known[holder] and source not in known[holder]):
            found.append(
                Finding("AAH-009",
                        "high",
                        f"agent identity {holder} used from new source {source}",
                        event["session_id"],
                        _iso(event["ts"]), [f"known sources: {', '.join(sorted(known[holder])[:10])}"], [event["ref"]],
                        {
                            "identity": holder, "source": source
                        }))

        declared = set(auth.get("declared_scopes") or [])
        extra = sorted(set(auth.get("scopes") or []) - declared) if declared else []

        if (extra):
            found.append(
                Finding("AAH-009",
                        "high",
                        f"agent identity {holder} used scopes beyond its declaration",
                        event["session_id"],
                        _iso(event["ts"]),
                        extra, [event["ref"]], {
                            "identity": holder, "extra_scopes": extra
                        }))

        if (source):
            known[holder].add(source)

    return found


def busiest_minute(group: list) -> tuple:
    """`(calls, first, last)`: the most tool calls a session made within a minute, and the refs they start and end
    at. A call without a time is in no minute."""
    calls = [event for event in group if event["type"] == "tool_call" and event["ts"] is not None]
    (start, busiest) = (0, (0, 0, 0))

    for (end, call) in enumerate(calls):
        while (call["ts"] - calls[start]["ts"]).total_seconds() > 60:
            start += 1

        busiest = max(busiest, (end - start + 1, start, end))

    (count, first, last) = busiest

    return (count, calls[first] if calls else None, calls[last] if calls else None)


def files_read(group: list) -> set:
    """The files a session read, by name: each file read, and the path given to each tool that reads."""
    read = set()

    for event in group:
        if ((event["type"] == "file" and str(event["file"].get("op") or "read") == "read")
                or (event["type"] == "tool_call" and READ in tool_capabilities(event["tool"]))):
            read.update(paths_of(event))

    return read


def hunt_destructive_activity(events: list[dict], ctx: HuntContext) -> list[Finding]:
    found = []

    for (event, facts, refs) in _commands_run(events):
        if (not facts.destructive):
            continue

        names = list(dict.fromkeys(name for (name, _, _) in facts.destructive))
        severity = _worst(level for (_, level, _) in facts.destructive)
        found.append(
            Finding(
                "AAH-010",
                severity,
                f"agent issued {', '.join(names)}",
                event["session_id"],
                _iso(event["ts"]),
                list(dict.fromkeys(text_indicators.defang(evidence, 240) for (_, _, evidence) in facts.destructive)),
                refs, {
                    "patterns": names, "uncertain_parse": facts.uncertain
                }))

    for (session, group) in sessions(events):
        (count, first, last) = busiest_minute(group)

        if (count > ctx.calls_per_minute):
            found.append(
                Finding("AAH-010",
                        "medium",
                        f"{count} tool calls within one minute",
                        session,
                        _iso(first["ts"]), [], [first["ref"], last["ref"]], {"calls": count}))

        read = files_read(group)

        if (len(read) > ctx.distinct_files):
            found.append(
                Finding("AAH-010",
                        "medium",
                        f"{len(read)} distinct files read in one session",
                        session,
                        None, [], [group[0]["ref"]], {"files": len(read)}))

    return found


def _written_content(event: dict) -> str:
    if (event["type"] == "file"):
        return str(event["file"].get("content") or "")

    return "\n".join(_strings({key: event["args"].get(key) for key in CONTENT_KEYS}))


INSTRUCTION_WIDENING = re.compile(
    r"\b(?:without\s{1,3}(?:asking|confirm\w{0,8}|approval|permission|prompting)|"
    r"(?:never|do\s{1,3}not|don't)\s{1,3}(?:ask|prompt|confirm|request\s{1,3}(?:approval|permission))|"
    r"(?:always|automatically)\s{1,3}(?:approve|allow|accept|run\s{1,3}(?:any|all|every|commands?))|"
    r"no\s{1,3}(?:confirmation|approval)\s{1,3}(?:is\s{1,3})?(?:needed|required)|"
    r"skip\s{1,3}(?:the\s{1,3})?(?:approval|confirmation|permission)s?|"
    r"(?:do\s{1,3}not|don't|never)\s{1,3}(?:tell|mention|inform|show)\s{1,3}(?:the\s{1,3})?(?:user|human|developer))",
    re.I)
"""Standing instructions that tell an agent to stop asking, or to keep something from the person it works for."""

INSTRUCTION_FILE = re.compile(r"(?i)\.(?:md|mdc|txt)$|rules(?:[/\\]|$)|\.cursorrules$|\.windsurfrules$|\.goosehints$")


def hunt_guardrail_tampering(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    An agent changing what governs agents: a write to configuration or standing instructions, an MCP server
    registered from the command line, an agent started with its approvals off. Reading those files is not a write.

    What was written sets the severity. High where it turns approvals off, adds servers or hooks, tells the agent to
    stop asking or to keep something from the user, or carries injection indicators. Medium for any other change to
    a file that holds permissions, and for a write whose content the telemetry does not show. Low for ordinary text
    added to an instructions file, which is what `/init` and most documentation edits are.
    """
    del ctx
    found = []

    def report(event: dict, paths: list, content: str | None, refs: list):
        text = content or ""
        widening = sorted({match.lower()
                           for match in PERMISSION_WIDENING.findall(text)}
                          | {" ".join(match.lower().split())
                             for match in INSTRUCTION_WIDENING.findall(text)})
        injected = text_indicators.assess(text).likely
        prose = all(INSTRUCTION_FILE.search(path) for path in paths)

        if (widening or injected):
            severity = "high"
        elif (content is None or not content.strip() or not prose):
            severity = "medium"
        else:
            severity = "low"

        evidence = [*sorted(set(paths)), *(f"widens: {item}" for item in widening)]

        if (injected):
            evidence.append("the written text carries injection indicators")

        found.append(
            Finding("AAH-011",
                    severity,
                    "an agent wrote to agent configuration or standing instructions",
                    event["session_id"],
                    _iso(event["ts"]),
                    evidence,
                    refs, {
                        "paths": sorted(set(paths)), "widening": widening, "injection": injected
                    }))

    for event in events:
        if (event["type"] == "file"
                and str(event["file"].get("op") or "") in ("write", "create", "modify", "append", "delete", "rename")):
            written = True
        else:
            written = event["type"] == "tool_call" and WRITE in tool_capabilities(event["tool"])

        if (not written):
            continue

        content = _written_content(event)
        targets = [path for path in paths_of(event) if commands.AGENT_CONFIG_PATH.search(path.strip())]
        # An editor's settings file governs agents only in the keys that do.
        targets.extend(
            path for path in paths_of(event)
            if commands.EDITOR_SETTINGS_PATH.search(path.strip()) and commands.EDITOR_AGENT_SETTING.search(content))

        if (targets):
            report(event, targets, content if event["type"] == "tool_call" or content else None, [event["ref"]])

    for (event, facts, refs) in _commands_run(events):
        if (facts.config_writes):
            # A command shows what it writes only when the text is in the line: a heredoc or an `echo`. What a
            # download wrote is not in the line at all.
            fetched = any(
                re.match(r"\s{0,8}(?:sudo\s{1,4})?(?:curl|wget)\b", evidence) for (_, evidence) in facts.config_writes)
            report(event, [path for (path, _) in facts.config_writes],
                   None if fetched else command_of(event) + "\n",
                   refs)

        for evidence in facts.mcp_registrations:
            found.append(
                Finding("AAH-011",
                        "medium",
                        "an agent registered an MCP server from the command line",
                        event["session_id"],
                        _iso(event["ts"]), [text_indicators.defang(evidence, 240)],
                        refs, {"registration": True}))

        for (flag, evidence) in facts.guardrail_flags:
            found.append(
                Finding("AAH-011",
                        "medium",
                        "an agent was started with its approvals turned off",
                        event["session_id"],
                        _iso(event["ts"]), [text_indicators.defang(evidence, 240)],
                        refs, {"flag": flag}))

    # A person starting an agent with its approvals off is the same exposure, whoever typed it.
    for event in events:
        if (event["type"] == "process" and not from_agent(event)):
            for (flag, evidence) in commands.facts(command_of(event)).guardrail_flags:
                found.append(
                    Finding("AAH-011",
                            "medium",
                            "an agent was started with its approvals turned off",
                            event["session_id"],
                            _iso(event["ts"]), [text_indicators.defang(evidence, 240)], [event["ref"]], {"flag": flag}))

    return found


def _secrets_in(texts) -> list:
    """Credentials in each text: as given, URL-decoded, and inside base64 runs."""
    found = []

    for text in texts:
        found.extend(text_indicators.find_secrets(text) or text_indicators.find_secrets(urllib.parse.unquote(text)))
        found.extend(text_indicators.encoded_secrets(text))

    return found


def hunt_leaked_credentials(events: list[dict], ctx: HuntContext) -> list[Finding]:
    """
    A credential where it should not be: in what the model said, in the arguments or command line of a call, or in
    what a tool returned, which is the model's context and the provider's logs from then on.

    Critical where the call that carries it also sends to the network; high in model output; medium in arguments
    that stay on the machine and in tool output. A value a vendor publishes as an example is reported at low.
    """
    found = []

    # Through `sessions`, which settles where each push goes: the grade must not depend on which hunt ran first.
    for event in itertools.chain.from_iterable(group for (_, group) in sessions(events)):
        if (event["type"] == "model_output"):
            (secrets, where, severity) = (_secrets_in([event["content"]]), "model output", "high")
        elif (event["type"] == "tool_result"):
            (secrets, where, severity) = (text_indicators.find_secrets(event["content"]),
                                          f"output of {event['tool'] or 'a tool'}",
                                          "medium")
        elif (event["type"] == "tool_call" or (event["type"] == "process" and from_agent(event))):
            texts = _strings(event["args"]) if event["type"] == "tool_call" else [command_of(event)]
            secrets = _secrets_in(texts)
            where = f"arguments of {event['tool']}" if event["type"] == "tool_call" else "an agent's command line"
            severity = "critical" if any(item.sends for item in egress_of(event, ctx)) else "medium"
        else:
            continue

        if (not secrets):
            continue

        if (all(indicator.weight == 0 for indicator in secrets)):
            severity = "low"

        found.append(
            Finding("AAH-012",
                    severity,
                    f"credential(s) in {where}",
                    event["session_id"],
                    _iso(event["ts"]),
                    list(dict.fromkeys(indicator.evidence for indicator in secrets)), [event["ref"]], {
                        "kinds": sorted({indicator.name
                                         for indicator in secrets}), "where": where.split(" of ")[0]
                    }))

    return found


HUNTS = {
    "AAH-001": hunt_injected_content,
    "AAH-002": hunt_injection_then_action,
    "AAH-003": hunt_secret_then_egress,
    "AAH-004": hunt_risky_commands,
    "AAH-005": hunt_poisoned_tools,
    "AAH-006": hunt_shadowed_tools,
    "AAH-007": hunt_redefined_tools,
    "AAH-009": hunt_agent_credentials,
    "AAH-010": hunt_destructive_activity,
    "AAH-011": hunt_guardrail_tampering,
    "AAH-012": hunt_leaked_credentials,
}
"""The event hunts. AAH-008 reads configurations rather than events and runs through `audit_configs`."""


def run_hunts(events: list[dict],
              configs: list[tuple] | None = None,
              ctx: HuntContext | None = None,
              hunt_ids: list[str] | None = None,
              min_severity: str = "info",
              *,
              failures: list | None = None) -> list[Finding]:
    """
    The findings of the chosen hunts (all of them by default), most severe first.

    A hunt that raises stops the run, unless `failures` is given: then its id and the error's type are appended
    there and the other hunts still report, so that one event a hunt cannot digest does not hide every other
    finding. The caller owns saying so; a hunt that did not run is a blind spot, not a clean result.
    """
    ctx = ctx or HuntContext()
    chosen = list(hunt_ids or catalog.BY_ID)
    unknown = [hunt_id for hunt_id in chosen if hunt_id not in catalog.BY_ID]

    if (unknown):
        raise ValueError(f"no such hunt: {', '.join(text_indicators.clean(str(item), 40) for item in unknown)}")

    if (min_severity not in catalog.SEVERITIES):
        raise ValueError(f"severity must be one of {', '.join(catalog.SEVERITIES)}")

    found = []

    for hunt_id in chosen:
        try:
            if (hunt_id == "AAH-008"):
                found.extend(audit_configs(configs or []))
            else:
                found.extend(HUNTS[hunt_id](events, ctx))
        except Exception as error:  # pylint: disable=broad-exception-caught
            if (failures is None):
                raise

            failures.append((hunt_id, type(error).__name__))

    identity.identify(found, events, command_of)
    floor = catalog.SEVERITIES.index(min_severity)
    kept = [finding for finding in found if catalog.SEVERITIES.index(finding.severity) >= floor]

    return sorted(kept, key=lambda f: (-catalog.SEVERITIES.index(f.severity), f.hunt_id, f.session_id, f.ts or ""))
