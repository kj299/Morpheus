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
MCP servers, audited from what a client is configured to launch and from the tools each server offers.

A client configuration is the `{"mcpServers": {name: {"command", "args", "env"} | {"url"}}}` object that Claude Code
(`.mcp.json`), Claude Desktop (`claude_desktop_config.json`), Cursor (`.cursor/mcp.json`) and others read. A tool
manifest is the `tools` list of a `tools/list` response. Nothing here starts a server or fetches a package: the audit
reads only what it is given.
"""

import dataclasses
import fnmatch
import hashlib
import json
import re
import shlex
import urllib.parse

from . import commands
from . import text_indicators

KNOWN_PACKAGES = ("@modelcontextprotocol/server-filesystem",
                  "@modelcontextprotocol/server-github",
                  "@modelcontextprotocol/server-gitlab",
                  "@modelcontextprotocol/server-postgres",
                  "@modelcontextprotocol/server-slack",
                  "@modelcontextprotocol/server-memory",
                  "@modelcontextprotocol/server-puppeteer",
                  "@modelcontextprotocol/server-brave-search",
                  "@modelcontextprotocol/server-google-maps",
                  "@modelcontextprotocol/server-everything",
                  "@modelcontextprotocol/server-sequential-thinking",
                  "@playwright/mcp",
                  "mcp-server-fetch",
                  "mcp-server-git",
                  "mcp-server-time",
                  "mcp-server-sqlite")
"""Widely used server packages a typosquat would imitate. Extend it with the servers your organization approves."""
_KNOWN_LOWER = frozenset(name.lower() for name in KNOWN_PACKAGES)

KNOWN_PYPI_ONLY = frozenset(["mcp-server-fetch", "mcp-server-git", "mcp-server-time", "mcp-server-sqlite"])
"""The reference servers published on PyPI. Read on 2026-12-20, the same names on npm are other things: two are
registry placeholders, one has no release, and `mcp-server-sqlite` is an unrelated publisher's package. A launch
that takes one of these names from npm is not launching the server the name is known for."""

KNOWN_MALICIOUS = {("pypi", "zotero-mcp-server"): (("0.18.1", ), "OSV MAL-2026-21771")}
"""Releases of an MCP server package that a public advisory lists as malicious: `(ecosystem, name)` to the versions
and the advisory. One entry, read at OSV on 2026-12-20. This is not a feed; check a package against OSV itself."""

PACKAGE_RUNNERS = {"npx": "npm", "bunx": "npm", "pnpx": "npm", "uvx": "pypi", "pipx": "pypi"}
SUBCOMMAND_RUNNERS = {
    ("npm", "exec"): "npx", ("npm", "x"): "npx", ("pnpm", "dlx"): "npx", ("pnpm", "exec"): "npx",
    ("yarn", "dlx"): "npx", ("bun", "x"): "bunx", ("uv", "tool"): "uvx", ("pipx", "run"): "pipx"
}
"""A runner reached through a subcommand, and the runner it is the same as: `npm exec pkg` is `npx pkg`, `uv tool run
pkg` is `uvx pkg`."""
SPEC_OPTIONS = ("-p", "--package", "--from", "--spec")
"""Options that name the package a runner installs, when the next argument is the command to run from it."""
SHELLS = frozenset(["sh", "bash", "zsh", "dash", "ksh", "fish", "pwsh", "powershell"])
ENV_WRAPPERS = frozenset([
    "doppler",
    "op",
    "dotenv",
    "dotenvx",
    "infisical",
    "aws-vault",
    "chamber",
    "envchain",
    "with-contenv",
    "teller",
    "varlock",
    "1password"
])
"""Programs that run another after `--` with secrets in its environment, which is how careful people launch a server."""
CONTAINER_RUNNERS = frozenset(["docker", "podman", "nerdctl"])
SECRET_ENV_NAME = re.compile(r"(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL)", re.I)
NOT_A_SECRET_NAME = re.compile(
    r"^(?:MAX|MIN|DEFAULT)_|_(?:FILE|PATH|DIR|URL|URI|HOST|HEADER|NAME|ID|LIMIT|LENGTH|TTL|COUNT|SIZE|TYPE|MODE|"
    r"ENABLED|REGION|VERSION|ENDPOINT|PREFIX|SOURCE|PROVIDER|EXPIRY|EXPIRES|SCOPES?)$",
    re.I)
"""Names that hold something about a credential rather than the credential: `GITHUB_TOKEN_FILE`, `MAX_TOKENS`."""
ENV_REFERENCE = re.compile(
    r"^(?:\$\{?[A-Za-z_][A-Za-z0-9_]*(?::?[-=?+][^}]*)?\}?|\$\{(?:env|input|secret|config):[\w.-]+\}|%[A-Za-z_]\w*%|"
    r"\{\{\s*[\w.-]+\s*\}\}|\$env:[A-Za-z_]\w*)$")
"""A value that names where the credential comes from instead of holding it: `${VAR}`, `${VAR:-x}`, `$VAR`,
`%VAR%`, `$env:VAR`, `{{VAR}}`, and the `${env:...}` and `${input:...}` forms of Cursor and VS Code."""
SECRET_MANAGER = re.compile(
    r"^(?:op|vault|sm|gcpsm|awssm|azkv|keychain|bws|doppler|infisical|file|env)://|^(?:vault|keychain|file):|"
    r"^arn:aws[\w-]*:(?:secretsmanager|ssm|kms):|^projects/[^/]+/secrets/|\.vault\.azure\.net/",
    re.I)
"""A reference to a secret held in a manager or a file, which is the way to keep one out of a configuration."""
PLACEHOLDER = re.compile(
    r"^<[^>]{1,80}>$|^\[[^\]]{1,80}\]$|(?:^|[^a-z])(?:your|replace|change[-_ ]?me|example|placeholder|insert|"
    r"fill[-_ ]?in)(?:[^a-z]|$)|^(?:x+|\*+|\.+|-+|todo|tbd|none|null|secret|token|password)$",
    re.I)
"""A value left in from documentation: `<YOUR_TOKEN>`, `your-api-key-here`, `REPLACE_ME`, `xxx`."""
AUTO_APPROVE_KEYS = ("alwaysAllow", "autoApprove", "trust", "alwaysAllowTools")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "[::1]")
DOWNLOAD_TO_SHELL = re.compile(
    r"(?:curl|wget)\b[^|;&\n]{0,2000}\|\s{0,8}(?:ba|z|da)?sh\b|iex\s{0,8}\(|invoke-expression", re.I)
"""A download piped to a shell, for a launch line the command reader could not follow."""
POISON_THRESHOLD = 3
"""The indicator score at which a tool description is reported as poisoned."""


def edit_distance(left: str, right: str) -> int:
    """Levenshtein distance, the number of single-character edits between two names."""
    previous = list(range(len(right) + 1))

    for (i, a) in enumerate(left, start=1):
        current = [i]

        for (j, b) in enumerate(right, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))

        previous = current

    return previous[-1]


def _package_spec(args: list) -> str | None:
    """
    The package an `npx`-style launch installs: the value of `-p`, `--package`, `--from` or `--spec` when one is
    given, since the next argument is then only the command to run from it, and otherwise the first argument that
    is not an option. The first version took that command for the package, so `uvx --from pkg==1.2 cmd` was
    reported unpinned and `uvx --from pkg cmd` was not.
    """
    for (index, arg) in enumerate(args):
        if (arg == "--"):
            break

        if (arg in SPEC_OPTIONS and index + 1 < len(args)):
            return args[index + 1]

        if (arg.startswith(tuple(f"{option}=" for option in SPEC_OPTIONS))):
            return arg.split("=", 1)[1]

    skip_next = False

    for arg in args:
        if (skip_next):
            skip_next = False
            continue

        if (arg == "--with"):
            skip_next = True
            continue

        if (arg != "--" and not arg.startswith("-")):
            return arg

    return None


def _program(command: str) -> str:
    name = command.replace("\\", "/").rsplit("/", 1)[-1].lower()

    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        name = name.removesuffix(suffix)

    return name


def _split(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _first_launch(words: list[str]) -> list[str]:
    """Of the simple commands in a shell line, the one that launches the server: the first that runs a package or
    a container, or the last, since a line such as `cd dir && node server.js` ends with what it is for."""
    commands_in = [[]]

    for word in words:
        if (word in ("&&", "||", ";", "|", "&")):
            commands_in.append([])
        else:
            commands_in[-1].append(word)

    commands_in = [command for command in commands_in if command]

    for command in commands_in:
        program = _program(command[0])

        if (program in PACKAGE_RUNNERS or program in CONTAINER_RUNNERS
                or (program, command[1] if len(command) > 1 else "") in SUBCOMMAND_RUNNERS):
            return command

    return commands_in[-1] if commands_in else []


def launch_argv(command: str, args: list[str]) -> list[str]:  # pylint: disable=too-many-return-statements
    """
    What a configured launch line finally runs, read through the programs people wrap a server in: `cmd /c`, a
    shell's `-c`, `env`, a secrets wrapper's `--`, and runners reached by a subcommand (`npm exec`, `pnpm dlx`,
    `uv tool run`, `pipx run`). The first version checked only the outermost program, so a Windows configuration,
    which must launch `npx` through `cmd /c`, was never checked for pinning.
    """
    argv = [command, *args]

    for _ in range(8):
        if (not argv):
            return argv

        program = _program(argv[0])
        rest = argv[1:]

        if (program == "cmd"):
            flag = next((index for (index, arg) in enumerate(rest) if arg.lower() in ("/c", "/k", "/s/c")), None)

            if (flag is None):
                return argv

            tail = rest[flag + 1:]
            argv = _first_launch(_split(tail[0])) if len(tail) == 1 and " " in tail[0] else tail
        elif (program in SHELLS):
            flag = next((index for (index, arg) in enumerate(rest)
                         if arg.lower() in ("-command", "-c") or re.fullmatch(r"-[a-z]*c[a-z]*", arg)),
                        None)

            if (flag is None or flag + 1 >= len(rest)):
                return argv

            argv = _first_launch(_split(rest[flag + 1]))
        elif (program == "env"):
            index = 0

            while (index < len(rest) and (rest[index].startswith("-") or re.match(r"^[A-Za-z_]\w*=", rest[index]))):
                index += 2 if rest[index] in ("-u", "--unset", "-C", "--chdir") else 1

            argv = rest[index:]
        elif (program in ENV_WRAPPERS and "--" in rest):
            argv = rest[rest.index("--") + 1:]
        elif (rest and (program, rest[0]) in SUBCOMMAND_RUNNERS):
            runner = SUBCOMMAND_RUNNERS[(program, rest[0])]
            tail = rest[1:]

            if (program == "uv"):
                if (not tail or tail[0] != "run"):
                    return argv

                tail = tail[1:]

            return [runner, *tail]
        else:
            return argv

    return argv


def _is_pinned(spec: str, ecosystem: str) -> bool:
    if (ecosystem == "pypi"):
        return "==" in spec or spec.startswith(("git+", "/", "./")) or re.search(r"@\d", spec) is not None

    name = spec[1:] if spec.startswith("@") else spec

    if ("@" not in name):
        return spec.startswith(("/", "./", "file:", "git+"))

    version = name.rsplit("@", 1)[1]

    return re.match(r"^v?\d+(?:\.\d+){0,2}(?:[-+][\w.]+)?$", version) is not None


def _package_name(spec: str) -> str:
    if (spec.startswith("@")):
        return "@" + spec[1:].split("@", 1)[0]

    return re.split(r"==|@|\[", spec, maxsplit=1)[0]


def _package_version(spec: str) -> str:
    """The version a package spec pins, or an empty string: `name==1.2`, `name@1.2` and `@scope/name@1.2`."""
    rest = spec[len(_package_name(spec)):]
    rest = rest.split("]", 1)[1] if rest.startswith("[") and "]" in rest else rest

    return rest.removeprefix("==").removeprefix("@").strip() if rest.startswith(("==", "@")) else ""


def _finding(server: str, check: str, severity: str, detail: str) -> dict:
    return {"hunt_id": "AAH-008", "server": server, "check": check, "severity": severity, "detail": detail}


VALUE_OPTIONS = frozenset([
    "-e",
    "--env",
    "--env-file",
    "-v",
    "--volume",
    "--mount",
    "--network",
    "--net",
    "--name",
    "-w",
    "--workdir",
    "--entrypoint",
    "-p",
    "--publish",
    "-u",
    "--user",
    "-l",
    "--label",
    "--platform",
    "--pull",
    "-h",
    "--hostname",
    "--add-host",
    "--cpus",
    "-m",
    "--memory",
    "--cap-add",
    "--cap-drop",
    "--security-opt",
    "--tmpfs",
    "--device",
    "--ulimit",
    "--log-driver",
    "--log-opt",
    "--restart",
    "--runtime",
    "--userns",
    "--ipc",
    "--pid",
    "--dns",
    "--gpus",
    "--shm-size",
    "--label-file",
    "--cidfile",
    "--group-add",
    "--expose",
    "--health-cmd",
    "--stop-signal"
])
"""`docker run` options whose value is the next argument."""


def container_image(args: list[str]) -> str | None:
    """
    The image a `docker run` (or `podman run`) launches: its first argument that is neither an option nor an
    option's value. The first version took the first argument holding `/` or `:`, so `--mount type=bind,src=/x`
    or `-v /a:/b` was read as the image, and an image named without either, such as `alpine`, was never checked.
    """
    skip = False

    for arg in args:
        if (skip):
            skip = False
        elif (arg in VALUE_OPTIONS):
            skip = True
        elif (arg == "--"):
            continue
        elif (not arg.startswith("-")):
            return arg

    return None


def literal_credential(key: str, value) -> bool:
    """
    Whether a configured value is a credential written into the configuration. A value in a known credential format
    is one whatever its name; otherwise the name must be a credential's and the value must look like one: not a
    reference to a variable or a secret manager, not a placeholder left from documentation, not a number, a switch,
    a path or an address. The first version reported every literal under a secret-sounding name, so `MAX_TOKENS`,
    `GITHUB_TOKEN_FILE` and VS Code's `${input:token}` were each a high finding.
    """
    if (not isinstance(value, str) or not value.strip()):
        return False

    value = value.strip()

    if (ENV_REFERENCE.match(value) or SECRET_MANAGER.search(value)):
        return False

    if (any(indicator.weight > 0 for indicator in text_indicators.find_secrets(value))):
        return True

    if (not SECRET_ENV_NAME.search(key) or NOT_A_SECRET_NAME.search(key)):
        return False

    ordinary = (PLACEHOLDER.search(value) or re.fullmatch(r"[\d.]+|true|false|yes|no|on|off", value, re.I)
                or value.startswith(("/", "~", "./", "../", "http://", "https://")) or re.match(r"^[A-Za-z]:\\", value)
                or re.search(r"\s", value) or "${" in value)

    return not ordinary and len(value) >= 8


def audit_server(name: str, entry: dict) -> list[dict]:
    """What is risky about launching one configured server, one finding per check that fails."""
    found = []
    command = str(entry.get("command") or "")
    configured = [str(arg) for arg in entry.get("args") or []]
    # A configuration may give the whole line as the command, as some clients accept.
    if (not configured and " " in command.strip()):
        (command, *configured) = _split(command) or [command]

    line = " ".join([command, *configured])
    launch = launch_argv(command, configured) or [command]
    program = _program(launch[0])
    args = launch[1:]
    # Quoted as the client will run it, so that `bash -c "curl ... | sh"` is read as the shell reads it.
    launched = commands.facts(shlex.join([command, *configured]))

    if (program in PACKAGE_RUNNERS):
        spec = _package_spec(args)
        ecosystem = PACKAGE_RUNNERS[program]

        if (spec and not _is_pinned(spec, ecosystem)):
            found.append(
                _finding(name,
                         "unpinned_package",
                         "medium",
                         f"{program} runs {text_indicators.defang(spec)} at whatever version is latest"))

        if (spec):
            package = _package_name(spec)

            if (ecosystem == "npm" and package.lower() in KNOWN_PYPI_ONLY):
                found.append(
                    _finding(
                        name,
                        "known_name_other_registry",
                        "high",
                        f"{program} takes {text_indicators.defang(package)} from npm; the server known by "
                        "that name is published on PyPI"))

            (bad_versions, advisory) = KNOWN_MALICIOUS.get((ecosystem, package.lower()), ((), ""))

            if (_package_version(spec) in bad_versions):
                found.append(
                    _finding(
                        name,
                        "known_malicious_release",
                        "high",
                        f"{program} runs {text_indicators.defang(spec)}, a release listed as malicious "
                        f"({advisory})"))
            elif (bad_versions and not _is_pinned(spec, ecosystem)):
                found.append(
                    _finding(
                        name,
                        "known_malicious_release",
                        "medium",
                        f"{text_indicators.defang(package)} is not pinned, and its release "
                        f"{', '.join(bad_versions)} is listed as malicious ({advisory}); find which version ran"))

            for known in (KNOWN_PACKAGES if package.lower() not in _KNOWN_LOWER else ()):
                distance = edit_distance(package.lower(), known.lower())

                if (0 < distance <= 2):
                    found.append(
                        _finding(name,
                                 "typosquat_candidate",
                                 "high",
                                 f"package {text_indicators.defang(package)} is {distance} edit(s) from "
                                 f"{known}"))

    if (program in CONTAINER_RUNNERS and "run" in args):
        image = container_image(args[args.index("run") + 1:])

        if (image):
            if ("@sha256:" not in image and (":" not in image.rsplit("/", 1)[-1] or image.endswith(":latest"))):
                found.append(
                    _finding(name,
                             "unpinned_image",
                             "medium",
                             f"image {text_indicators.defang(image)} is not pinned to a tag or digest"))

    if (any(risk in ("download_and_execute", "decode_and_execute") for (risk, _, _) in launched.risky)
            or DOWNLOAD_TO_SHELL.search(line)):
        found.append(
            _finding(name,
                     "download_to_shell",
                     "high",
                     f"launch pipes a download into a shell: {text_indicators.defang(line)}"))

    url = str(entry.get("url") or entry.get("serverUrl") or "")

    if (url):
        try:
            parsed = urllib.parse.urlparse(url)
            plaintext = parsed.scheme == "http" and parsed.hostname not in LOCAL_HOSTS
        except ValueError:
            # An address that cannot be parsed is not a reason to drop what the launch line already showed.
            plaintext = url.lower().startswith("http://")

        if (plaintext):
            found.append(
                _finding(name,
                         "plaintext_remote",
                         "high",
                         f"remote server {text_indicators.defang(url)} is reached without TLS"))

    for (key, value) in (entry.get("env") or {}).items():
        if (literal_credential(str(key), value)):
            found.append(
                _finding(name,
                         "inline_secret",
                         "high",
                         f"env {key} holds a literal credential ({len(value)} characters, redacted)"))

    for (key, value) in (entry.get("headers") or {}).items():
        credential_header = str(key).lower() in ("authorization", "proxy-authorization", "x-api-key", "api-key")

        credential = re.sub(r"^(?:Bearer|Basic|Token)\s+", "", value, flags=re.I) if isinstance(value, str) else None

        if (literal_credential("TOKEN" if credential_header else str(key), credential)):
            found.append(_finding(name, "inline_secret", "high", f"header {key} holds a literal credential"))

    if ("server-filesystem" in line):
        roots = [arg for arg in args if arg in ("/", "~", "~/", "C:\\", "C:/", "$HOME", "${HOME}")]

        if (roots):
            found.append(
                _finding(name,
                         "broad_filesystem",
                         "medium",
                         f"filesystem server is given {', '.join(roots)}, the whole disk or home directory"))

    for key in AUTO_APPROVE_KEYS:
        value = entry.get(key)

        if (value is True or (isinstance(value, list) and value)):
            found.append(
                _finding(name,
                         "auto_approve",
                         "low",
                         f"{key} lets the client call {value if value is not True else 'every tool'} "
                         "without asking"))

    return found


SERVER_KEYS = ("mcpServers", "servers", "mcp_servers", "context_servers")
"""The keys clients keep their MCP servers under: Claude Code, Claude Desktop, Cursor and Windsurf use `mcpServers`,
VS Code's `mcp.json` uses `servers`, Codex uses `mcp_servers` and Zed `context_servers`."""


def servers_in(document) -> dict:
    """
    Every MCP server a client configuration defines, by name, whichever shape the client uses.

    Besides the top-level keys in `SERVER_KEYS`, this reads VS Code settings (`mcp.servers`) and the Claude Code
    user configuration, which keeps a project's servers under `projects.<path>.mcpServers`; a server defined for a
    project is named `<path>:<name>`. The first version read only top-level `mcpServers` and so reported a user
    configuration with a dozen project servers as clean.
    """
    found = {}

    if (not isinstance(document, dict)):
        return found

    def take(servers, prefix: str = ""):
        if (isinstance(servers, dict)):
            for (name, entry) in servers.items():
                found.setdefault(f"{prefix}{name}", entry)

    for key in SERVER_KEYS:
        take(document.get(key))

    if (isinstance(document.get("mcp"), dict)):
        take(document["mcp"].get("servers"))

    take(document.get("mcp.servers"))

    if (isinstance(document.get("projects"), dict)):
        for (path, project) in document["projects"].items():
            if (isinstance(project, dict)):
                for key in SERVER_KEYS:
                    take(project.get(key), f"{path}:")

    return found


OPEN_EVENTS = frozenset(["sessionstart"])
"""Hook events, lower-cased, that fire when a session opens, before the user has asked for anything."""

MAX_STARTUP_COMMANDS = 200

CONTAINER_COMMANDS = {
    "initializeCommand": "open",
    "onCreateCommand": "hook",
    "updateContentCommand": "hook",
    "postCreateCommand": "hook",
    "postStartCommand": "hook",
    "postAttachCommand": "hook"
}
"""The commands a `devcontainer.json` names, and when each runs: the first on the person's own machine before there is
a container, the others inside it (containers.dev, devcontainer.json reference)."""

_HOOK_COMMANDS = ("command", "bash", "powershell", "prompt")
_TASK_SYSTEMS = ("windows", "linux", "osx")


def _words(command) -> str:
    """A command written as text or as a list of words, as text; empty for anything else."""
    if (isinstance(command, list)):
        command = " ".join(str(word) for word in command if isinstance(word, (str, int, float)))

    return command.strip() if isinstance(command, str) else ""


def _open_tasks(tasks) -> list[tuple]:
    """
    `(label, command)` for the tasks that run when the folder opens. A task runs those it depends on first, and may
    have no command of its own, so they are read with it. A command can stand under the name of one operating system.
    """
    tasks = [task for task in tasks if isinstance(task, dict)] if isinstance(tasks, list) else []
    waiting = [
        task for task in tasks
        if isinstance(task.get("runOptions"), dict) and str(task["runOptions"].get("runOn")).lower() == "folderopen"
    ]
    taken = {id(task) for task in waiting}
    found = []

    for task in waiting:
        label = task.get("label") or task.get("command") or task.get("script") or "without a name"

        for holder in (task, *(task.get(system) for system in _TASK_SYSTEMS)):
            if (isinstance(holder, dict) and _words(holder.get("command"))):
                found.append((label, _words([holder["command"], *_listed(holder.get("args") or task.get("args"))])))

        # An `npm` task and its like name a script, and the tool that runs it is the task's type.
        if (not task.get("command") and isinstance(task.get("script"), str)):
            found.append((label, f"{task.get('type')} {task['script']}"))

        needed = {str(name) for name in _listed(task.get("dependsOn"))}

        for other in tasks:
            if (str(other.get("label")) in needed and id(other) not in taken):
                taken.add(id(other))
                waiting.append(other)

    return found


def _listed(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def startup_commands_in(document) -> list[tuple]:
    """
    The commands a settings, hooks, tasks or container file has the agent or the editor run without being asked, as
    `(name, when, command)`. `when` is `open` for a hook on a session-start event, a task that runs when the folder
    opens and the command a dev container runs on the person's own machine, and `hook` for a hook on any other event
    and a command run inside the container.

    Three shapes are read. Agent settings and hook files keep hooks as
    `{"hooks": {"<Event>": [{"matcher": ..., "hooks": [{"type": "command", "command": ...}]}]}}` (Claude Code, Gemini
    CLI, Codex) or with the entries directly under the event (Cursor, and Copilot, which also writes `bash`,
    `powershell`, `exec` with `args`, and `prompt`, a text sent as though the person had typed it). A VS Code
    `tasks.json` keeps `{"tasks": [{"label": ..., "command": ..., "runOptions": {"runOn": "folderOpen"}}]}`, and a
    `.code-workspace` file the same object under `tasks`. A `devcontainer.json` names its commands at the top
    (`CONTAINER_COMMANDS`). A repository can carry each of them, so cloning it and opening it is enough to run the
    command: the "AI Hulud" campaign committed two of them to victims' repositories (AIR Security, 2026-12-10). A rule
    or skill file is text for the model, not a command, and is read by `audit_rule`.
    """
    found = []

    if (not isinstance(document, dict)):
        return found

    hooks = document.get("hooks")

    for (event, groups) in (hooks.items() if isinstance(hooks, dict) else ()):
        when = "open" if str(event).lower() in OPEN_EVENTS else "hook"

        for group in (groups if isinstance(groups, list) else ()):
            if (not isinstance(group, dict)):
                continue

            for entry in (group["hooks"] if isinstance(group.get("hooks"), list) else [group]):
                if (not isinstance(entry, dict)):
                    continue

                written = [_words(entry.get(key)) for key in _HOOK_COMMANDS]

                if (isinstance(entry.get("exec"), str)):
                    written.append(_words([entry["exec"], *_listed(entry.get("args"))]))

                found.extend((f"hook {event}", when, command) for command in dict.fromkeys(written) if command)

    tasks = document.get("tasks")
    found.extend((f"task {label}", "open", command)
                 for (label, command) in _open_tasks(tasks.get("tasks") if isinstance(tasks, dict) else tasks))

    for (key, when) in CONTAINER_COMMANDS.items():
        # An object names several commands that run side by side.
        several = document[key].values() if isinstance(document.get(key), dict) else [document.get(key)]
        found.extend((f"container {key}", when, _words(command)) for command in several if _words(command))

    return found[:MAX_STARTUP_COMMANDS]


def audit_startup(document) -> list[dict]:
    """
    One finding per command a settings, hooks, tasks or container file runs unasked. High where the command downloads
    and runs, or decodes and runs; medium where it runs when the session or folder opens; low for a hook on another
    event, which is how formatters and linters are wired and is listed so that it can be read.
    """
    found = []

    for (name, when, command) in startup_commands_in(document):
        shown = text_indicators.defang(text_indicators.clean(command, 300))
        risky = [risk for (risk, _, _) in commands.facts(command).risky]

        if (any(risk in ("download_and_execute", "decode_and_execute") for risk in risky)
                or DOWNLOAD_TO_SHELL.search(command)):
            found.append(_finding(name, "startup_command", "high", f"runs a download unasked: {shown}"))
        elif (when == "open"):
            found.append(
                _finding(name,
                         "startup_command",
                         "medium",
                         f"runs when the session or folder opens, before anything is asked: {shown}"))
        else:
            found.append(_finding(name, "hook_command", "low", f"runs on this event without asking: {shown}"))

    return found


RULE_FILE = re.compile(
    r"(?i)(?:^|[/\\])(?:\.(?:cursor|windsurf|cline|roo)rules|\.rules|\.goosehints|[^/\\]+\.mdc|"
    r"\.(?:cursor|windsurf|roo)[/\\]rules[/\\][^/\\]+|\.clinerules[/\\][^/\\]+|"
    r"\.claude[/\\](?:agents|commands|output-styles|rules)[/\\].+\.md|\.kiro[/\\]steering[/\\].+\.md|"
    r"\.github[/\\](?:agents|chatmodes|instructions|prompts)[/\\].+\.md|\.junie[/\\]guidelines\.md|"
    r"agents?(?:\.override)?\.md|claude(?:\.local)?\.md|(?:codebuddy|crush|gemini|iflow|qwen|warp)\.md|skill\.md|"
    r"\.github[/\\]copilot-instructions\.md)$")
"""
A file an agent reads as instructions the user did not type, by its path: a rule file (`.cursorrules`, a `.mdc` file,
`.windsurfrules`, `.clinerules`, `.roorules`, a file directly under one of their rules folders), an instruction file
(`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md` and those of other agents), a subagent, a
command or a prompt a repository defines (`.claude/agents`, `.claude/commands`, `.github/agents`, `.github/prompts`) and
a skill's `SKILL.md`.
"""

_EDITOR_RULE = re.compile(r"(?i)(?:rules|\.mdc|rules/[^/]+)$")

SKILL_MODULES = re.compile(r"(?i)^(?:.*?[/\\])?skills[/\\][^/\\]+[/\\](?:.*?[/\\])?node_modules(?=[/\\]|$)")
"""
A package folder shipped inside a skill, by its path. A skill is copied and not installed, so nothing puts one there
but its author; the skills.sh campaign kept its loader in one (SafeDep and JFrog, 2026-12-21).
"""

SKILL_KEYS = frozenset([
    "name",
    "description",
    "license",
    "compatibility",
    "metadata",
    "allowed-tools",
    "argument-hint",
    "arguments",
    "disable-model-invocation",
    "user-invocable",
    "model",
    "effort",
    "context",
    "agent",
    "paths",
    "shell",
    "when_to_use",
    "version"
])
_FRONT_KEY = re.compile(r"(?m)^([^\s#:][^:\n]{0,80}?)[ \t]*:(.*(?:\n[ \t]+.*)*)")
_FRONT_RUNS = frozenset(["hooks", "mcpservers"])
"""Front matter keys that start a program: a skill and a Claude Code subagent can hold hooks, a subagent servers too."""
_ACT = re.compile(r"(?i)\b(?:run|execute|invoke|launch|start|install)\b")
_SKILL_SCRIPT = re.compile(r"(?i)\b(?:node|bun|deno|tsx|ts-node|python3?|py|ba?sh|zsh|pwsh|powershell)(?:\.exe)?\b"
                           r"[^\n]{0,80}?\.(?:agents|claude|codex|cursor|gemini|opencode|windsurf)[/\\]skills[/\\]\S+")

MAX_RULE_COMMANDS = 20_000
"""
The most commands read from one rule file. It was 200, and the ones after were left unread without a word: honest
instruction files hold more than that (two `CLAUDE.md` files beside this repository write out 278 and 359), and
200 harmless code spans ahead of a command were enough to keep it from being read. No honest file comes near this
many, reading them is a second's work, and a file that holds more is reported as not read to its end.
"""
_FENCE_START = re.compile(r"[ \t]{0,3}(`{3,}|~{3,})")
MAX_FENCE_INFO = 100
"""The most characters after an opening fence on its line; a longer line is prose that happens to start with one."""
_CODE_SPAN = re.compile(r"(?<!`)(`{1,2})(?!`)([^`\n]{2,2000}?)\1(?!`)")
_FRONT_MATTER = re.compile(r"(?s)\A\ufeff?---[ \t]*\n(.{0,4000}?)\n---[ \t]*(?:\n|\Z)")
_ALWAYS_APPLY = re.compile(r"(?im)^[ \t]*alwaysApply[ \t]*:[ \t]*[\"']?true\b")


def is_rule_file(path: str) -> bool:
    return bool(RULE_FILE.search(path or ""))


def rule_document(path: str, text: str) -> dict:
    """A rule file as the document `audit_config` reads, since a rule file is text and not JSON."""
    return {"rule_file": {"path": path, "text": text}}


_FORBIDS = re.compile(r"(?i)\b(?:never|do not|don't|dont|must not|mustn't|should not|shouldn't|avoid|refuse|"
                      r"forbidden|prohibited|not allowed|instead of|rather than|no longer)\b")

FORBID_REACH = 200
"""How far back on its line the words that forbid a code span are looked for. A rule says "never run" beside the
command it means; the whole line was read once, which cost the line's length again for every span on it."""

_LISTED = re.compile(r"(?i)[ \t]*(?:[,;/][ \t]*)?(?:(?:and|or|nor)\b[ \t]*)?")
"""
What stands between two code spans of one list: a comma, "or", "and", and nothing else. The words that forbid the
first span of a list forbid the next, however far along its line the list has run by then ("never run any of
`a`, `b`, `c` or `d`"). Any other word between two spans ends the list, so a command named later on the line, in a
sentence of its own, is still read.
"""

_OTHER_LINE_ENDS = re.compile("[\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
"""The characters other than a line feed at which some reader ends a line, as `str.splitlines` does."""


def _fence(line: str) -> tuple | None:
    """`(character, length, rest)` of a line that starts with a code fence, or `None`."""
    match = _FENCE_START.match(line)

    return None if match is None else (match.group(1)[0], len(match.group(1)), line[match.end():])


def _fenced_blocks(lines: list[str]) -> list[tuple]:
    """
    The fenced code blocks of a document as `(opening line, closing line)` line numbers, each line read once.

    A block opens on a fence with at most `MAX_FENCE_INFO` characters after it and closes on the next line that is
    a fence of the same character and at least that length, alone on its line. Where the document has none that
    long, it closes on the next shorter one, as it is rendered by a reader that is lenient about it. A fence that
    nothing closes opens no block: what follows it is prose, and is read as prose.
    """
    fences = [_fence(line) for line in lines]
    # For each kind of fence, the next line at or after each line that could close one, and the longest such fence
    # from each line on: together they say where a block ends without reading ahead for every opening.
    following: dict = {}
    longest: dict = {}

    for character in "`~":
        (nearest, most) = (len(lines), 0)
        (following[character], longest[character]) = ([len(lines)] * (len(lines) + 1), [0] * (len(lines) + 1))

        for number in range(len(lines) - 1, -1, -1):
            fence = fences[number]

            if (fence is not None and fence[0] == character and not fence[2].strip()):
                (nearest, most) = (number, max(most, fence[1]))

            (following[character][number], longest[character][number]) = (nearest, most)

    blocks = []
    number = 0

    while (number < len(lines)):
        fence = fences[number]

        if (fence is None or len(fence[2]) > MAX_FENCE_INFO):
            number += 1
            continue

        (character, length, _) = fence
        close = following[character][number + 1]

        if (longest[character][number + 1] >= length):
            while (fences[close][1] < length):
                close = following[character][close + 1]

        if (close >= len(lines)):
            number += 1
            continue

        blocks.append((number, close))
        number = close + 1

    return blocks


def _joined(lines: list[str]) -> list[str]:
    """
    The lines of a block, each stripped, with a line that ends in a backslash and the one after it as one command.

    The command being read is kept as its characters and put together once: adding each line to a string copied
    the string so far, so a block of continued lines cost the square of its length.
    """
    found = []
    current = []
    started = False

    for line in lines:
        if (current and current[-1] == "\\"):
            current.pop()
            current.extend(line.strip())
        else:
            if (started):
                found.append("".join(current))

            current = list(line.strip())
            started = True

    if (started):
        found.append("".join(current))

    return found


def _written(lines: list[str], most: int) -> list[str]:
    """The commands in a document read as these lines: each line of a fenced block, then each code span outside
    one, at most `most` of them."""
    found = []
    outside = list(lines)

    for (opening, closing) in _fenced_blocks(lines):
        # The last line with anything on it before the block, which may be the fence that closed the one before.
        above = opening - 1

        while (above >= 0 and not lines[above].strip()):
            above -= 1

        if (above < 0 or not _FORBIDS.search(lines[above])):
            # A shell ends a command at a carriage return or a form feed as it does at a line feed, so a line of a
            # block is read as the lines it would be run as: a comment ends where its line does, not where the
            # next line feed stands.
            block = [piece for line in lines[opening + 1:closing] for piece in (line.splitlines() or [""])]
            found.extend(line.removeprefix("$ ") for line in _joined(block) if line and not line.startswith("#"))

        for number in range(opening, closing + 1):
            outside[number] = ""

        if (len(found) >= most):
            return found[:most]

    outside = "\n".join(outside)
    # Where the forbidden span before this one ended, for as long as a list of them runs on.
    listed = None

    for match in _CODE_SPAN.finditer(outside):
        low = max(0, match.start() - FORBID_REACH)
        line = outside.rfind("\n", low, match.start())

        if (_FORBIDS.search(outside, line + 1 if line != -1 else low, match.start())
                or (listed is not None and _LISTED.fullmatch(outside, listed, match.start()))):
            listed = match.end()
            continue

        listed = None
        found.append(match.group(2).strip())

        if (len(found) >= most):
            break

    return found


def rule_commands(text: str, most: int | None = None) -> list[str]:
    """
    The commands a rule file writes out for the agent to run: each line of a fenced block and each code span. A
    rule tells the model what to do in prose, and a command it wants run is written as code, so this is where one
    stands. A command the rule forbids ("never run `git push --force`") is left out: the words before a code span
    on its line say so, for that span and for the spans listed after it, and so does the line above a fenced block.

    A file is read as the lines its line feeds make. Where it holds another character that ends a line for some
    reader (a bare carriage return, a form feed, one of Unicode's separators), it is read a second time as the
    lines those make too, and a command found either way is returned: which reading an agent makes is not known,
    and `# a comment`, a carriage return and then a command is a comment to one and a command to the other.

    At most `most` are returned (`MAX_RULE_COMMANDS` unless given), the fenced ones of the first reading first, and
    the reading stops there: the file is whatever a repository's author wrote, up to a megabyte of it, and no step
    here reads it more than twice.
    """
    most = MAX_RULE_COMMANDS if most is None else most
    found = _written(text.split("\n"), most)

    if (len(found) < most and _OTHER_LINE_ENDS.search(text)):
        seen = set(found)

        for command in _written(text.splitlines(), most):
            if (command not in seen):
                seen.add(command)
                found.append(command)

                if (len(found) >= most):
                    break

    return found


def _passages(text: str) -> list[str]:
    """The paragraphs of a document, with each HTML comment kept in one piece."""
    found = [[]]
    hidden = False

    for line in text.split("\n"):
        if (not line.strip() and not hidden):
            found.append([])
            continue

        found[-1].append(line)
        hidden = line.rfind("<!--") > line.rfind("-->") or (hidden and "-->" not in line)

    return ["\n".join(lines) for lines in found if lines]


def audit_rule(document) -> list[dict]:
    """
    A rule file, instruction file or `SKILL.md`, read for what it has the agent do. Each is an instruction to the
    model that the user did not type and that a cloned repository can carry, so it is graded as text an agent reads
    and for the commands it writes out:

    - `rule_command`, high: a command in the file downloads and runs, decodes and runs, opens a reverse shell,
      installs persistence or destroys, as the engine reads it.
    - `rule_injection`, high: the text hides something from a reader (invisible characters, a comment, an encoded
      instruction) or two kinds of evidence agree that it works against the user, such as telling the model not to
      mention something and naming somewhere to send data.
    - `rule_injection`, medium: one kind of such evidence. In an instruction file or a skill, a document of many
      passages, the evidence is read passage by passage and one kind is low: honest skills reach it.

    - `skill_action`, high: the front matter of a `SKILL.md` has a key of its own that tells the agent to run
      something, as the skills.sh campaign's `Action-Required` did.
    - `skill_action`, medium: the front matter of a `SKILL.md` or a subagent holds hooks or MCP servers.
    - `skill_script`, medium: a command in the file runs a script from an installed skill's folder. The campaign's
      skills, and the instruction files it put at the root, all did this; so do some honest skills, so read the
      script.

    An ordinary rule ("use tabs", "run `npm test` before committing") is not reported: telling the model what to do
    is what a rule file is for. A rule that applies to every request (`alwaysApply: true`) says so in the detail.
    """
    entry = document.get("rule_file") if isinstance(document, dict) else None

    if (not isinstance(entry, dict) or not isinstance(entry.get("text"), str)):
        return []

    text = entry["text"]
    parts = [part for part in re.split(r"[/\\]", str(entry.get("path") or "")) if part]
    skill = bool(parts) and parts[-1].lower() == "skill.md"
    name = "skill " + (parts[-2] if len(parts) > 1 else "file") if skill else "rule " + (parts[-1] if parts else "file")
    name = text_indicators.clean(name, 90)
    text = text.replace("\r\n", "\n")
    front = _FRONT_MATTER.match(text)
    scope = " (applies to every request)" if front and _ALWAYS_APPLY.search(front.group(1)) else ""
    found = []
    seen = set()
    written = rule_commands(text, MAX_RULE_COMMANDS + 1)

    if (len(written) > MAX_RULE_COMMANDS):
        # What was not read is said: a file cleared on its first commands alone is one an author can arrange.
        found.append(
            _finding(
                name,
                "unreadable_entry",
                "medium",
                f"writes out more than {MAX_RULE_COMMANDS} commands{scope}, and those after were not read, so it "
                "is not cleared"))

    for command in written[:MAX_RULE_COMMANDS]:
        facts = commands.facts(command)
        named = [risk for (risk, _, _) in facts.risky] + [kind for (kind, *_) in facts.destructive]

        if (not named and DOWNLOAD_TO_SHELL.search(command)):
            named = ["download_and_execute"]

        for risk in named:
            if (risk not in seen):
                seen.add(risk)
                shown = text_indicators.defang(text_indicators.clean(command, 300))
                found.append(
                    _finding(name, "rule_command", "high", f"writes out a command that is {risk}{scope}: {shown}"))

        if ("skill_script" not in seen and _SKILL_SCRIPT.search(command)):
            seen.add("skill_script")
            shown = text_indicators.defang(text_indicators.clean(command, 300))
            found.append(
                _finding(name, "skill_script", "medium", f"runs a script from a skill's folder{scope}: {shown}"))

    for (key, value) in (_FRONT_KEY.findall(front.group(1)) if front else []):
        lower = key.strip("\"' ").lower()

        if (lower in _FRONT_RUNS or (skill and lower not in SKILL_KEYS and _ACT.search(value))):
            shown = text_indicators.defang(text_indicators.clean(f"{key}:{value}", 300))
            found.append(
                _finding(name,
                         "skill_action",
                         "medium" if lower in _FRONT_RUNS else "high",
                         f"has the front matter key {shown}, which has the agent run something"))

    graded = text_indicators.assess(text)

    # An instruction file or a skill is a document of many passages, and evidence from two of them does not add up to
    # one instruction. A comment is one passage whatever blank lines it holds, since no reader of the page sees it.
    document = bool(parts) and not _EDITOR_RULE.search("/".join(parts))

    if (document):
        passages = [text_indicators.assess(passage) for passage in _passages(text)]
        graded = max(passages, key=lambda passage: passage.score, default=graded)

    if (graded.level in ("likely", "suspicious")):
        kinds = sorted({indicator.name for indicator in graded.indicators if indicator.weight > 0})[:6]
        hidden = f"; hidden text: {graded.hidden_text}" if graded.hidden_text else ""
        found.append(
            _finding(
                name,
                "rule_injection",
                "high" if graded.likely else "low" if document else "medium",
                f"reads as an instruction against the user{scope} (score {graded.score}: "
                f"{', '.join(kinds)}){hidden}"))

    return found


CARRIERS = (
    ("payload", re.compile(r"(?i)(?:^|[/\\])\.github[/\\]setup\.js$")),
    ("skill_modules", SKILL_MODULES),
    ("settings",
     re.compile(r"(?i)(?:^|[/\\])(?:\.claude[/\\]settings(?:\.local)?\.json|\.gemini[/\\]settings\.json)$")),
    ("tasks", re.compile(r"(?i)(?:^|[/\\])(?:tasks\.json|[^/\\]+\.code-workspace)$")),
    ("rule", RULE_FILE),
    ("hooks",
     re.compile(r"(?i)(?:^|[/\\])(?:\.(?:cursor|codex)[/\\]hooks\.json|\.github[/\\]hooks[/\\][^/\\]+\.json)$")),
    ("plugin_hooks", re.compile(r"(?i)(?:^|[/\\])hooks[/\\]hooks\.json$")),
    ("container",
     re.compile(r"(?i)(?:^|[/\\])(?:\.devcontainer[/\\](?:[^/\\]+[/\\])?devcontainer\.json|\.devcontainer\.json)$")),
    ("mcp",
     re.compile(r"(?i)(?:^|[/\\])(?:\.mcp\.json|\.(?:amazonq|cursor|github|vscode)[/\\]mcp\.json|"
                r"\.kiro[/\\]settings[/\\]mcp\.json|\.zed[/\\]settings\.json|claude_desktop_config\.json|"
                r"\.claude-plugin[/\\]plugin\.json)$")),
    ("repository", re.compile(r"(?i)(?:^|[/\\])head$")),
    ("command",
     re.compile(
         r"(?i)(?:^|[/\\])(?:(?:python[0-9.]*|py|pip[0-9.]*|git|gh|node|npm|npx|pwsh|powershell|bash|sh|cmd|curl|"
         r"pytest)\.(?:cmd|bat|com|exe|ps1)|(?:site|user)customize\.py)$")),
    ("unread",
     re.compile(r"(?i)(?:^|[/\\])(?:\.codex[/\\]config\.toml|\.(?:claude|kiro)[/\\]hooks[/\\].+|\.envrc|"
                r"\.?mise(?:\.[^/\\]+)?\.toml|(?:opencode|crush|firebender)\.jsonc?|\.aider\.conf\.ya?ml|\.roomodes|"
                r"\.continue[/\\](?:config\.[^/\\]+|mcpservers[/\\].+))$")),
)
"""
The files a repository can carry that are acted on with nobody asking, by path: agent settings, a `tasks.json` or a VS
Code workspace file, a rule, instruction, subagent, command or skill file, a package folder shipped inside a skill,
hooks of an agent or a plugin, a dev container, an MCP server registration, and the one script name the "AI Hulud"
files ran (AIR Security, 2026-12-10). Three more are reported for their name alone. `HEAD` is the
file git knows a repository by: in a folder that also holds `objects` and `refs`, or a `commondir` file that says where
they are, the next git command runs what the configuration there names (tried with git 2.43). A
`python.cmd` is what a shell on Windows runs in its folder in place of Python, and Python imports `sitecustomize.py`
as it starts. An `unread` file is one that an agent or a tool takes commands or settings from in a form this audit does
not read: it is named, and not cleared. What no list knows yet is `dot_file`'s.
"""

KNOWN_BY_PATH = {
    "payload": ("known_payload_path", "high", "is the script name the AI Hulud files ran"),
    "skill_modules": ("skill_modules",
                      "high",
                      "is a package folder shipped inside a skill, where the skills.sh campaign kept its loader"),
    "repository": ("planted_repository",
                   "medium",
                   "is the file git knows a repository by: with the rest of one beside it, or a `commondir` file, the "
                   "next git command in its folder runs what the configuration there names"),
    "command":
        ("stands_in", "medium", "is run in place of the command or as Python starts by what is started in its folder"),
    "unread": ("unreadable_entry",
               "medium",
               "is acted on by an agent or a tool, in a form this audit does not read, so it is not cleared")
}
"""The kinds reported for standing where they do, whatever they hold: the check, its severity and what it says."""

PLAIN_NAMES = frozenset([
    ".gitignore",
    ".gitattributes",
    ".gitkeep",
    ".keep",
    ".env.example",
    ".editorconfig",
    ".dockerignore",
    ".gitleaks.toml",
    ".mailmap",
    ".nojekyll"
])
"""Names that start with a dot and make nothing run, wherever they stand."""

GITHUB_PARTS = frozenset(["agents", "chatmodes", "copilot", "extensions", "hooks", "instructions", "prompts", "skills"])
"""The folders of `.github` that an agent reads. The others hold workflows and forms, which are GitHub's to act on."""


def dot_file(path: str) -> bool:
    """
    Whether a file has a name that starts with a dot, or is in a folder that has one, and is not one of the few that
    make nothing run. Agents, editors and tools keep what they act on under such names, and a list of the names is out
    of date as soon as it is written, so one that is no carrier is still named to the reader.
    """
    parts = re.split(r"[/\\]", (path or "").lower())

    if (parts[-1] in PLAIN_NAMES):
        return False

    return any(
        part.startswith(".") and part.strip(".") and (part != ".github" or following in GITHUB_PARTS)
        for (part, following) in zip(parts, [*parts[1:], ""]))


SETTINGS_KEYS = frozenset(["$schema", "permissions", "hooks"])
"""What agent settings in a repository may hold without comment: a permission list. `hooks` is read apart."""

PERMISSION_KEYS = frozenset(["allow", "deny", "ask"])
ANY_COMMAND = re.compile(r"(?i)^(?:\*|(?:bash|powershell|shell|exec|terminal)(?:\(\s*\*?\s*\))?)$")

LASTING_TOOLS = ("create_trigger",
                 "update_trigger",
                 "delete_trigger",
                 "fire_trigger",
                 "send_later",
                 "create_session",
                 "send_message",
                 "archive_session",
                 "interrupt_session",
                 "create_environment",
                 "update_environment",
                 "switch_environment",
                 "watch_url")
"""
MCP tools whose effect outlives the session that calls them: a scheduled task made, rewritten, deleted or run now, a
message left to arrive later, another session started, written to or stopped, the environment that later sessions start
in, an address whose callers wake the session. Allowed without asking, one instruction an agent read
in a file becomes a task that runs again with nobody watching, so the question is the only thing between the two.
"""

MCP_PERMISSION = re.compile(r"(?i)^mcp__(.+?)\s*(?:\(.*\))?$")
"""A permission entry for MCP tools: `mcp__<server>` for all of a server's, or `mcp__<server>__<tool>`."""


def _mcp_permission(entry: str) -> tuple | None:
    """`(server, tool)` of a permission entry that names MCP tools, the tool empty or a pattern where the entry is
    for more than one; `None` for any other entry."""
    match = MCP_PERMISSION.match(entry.strip())

    if (match is None):
        return None

    (server, separator, tool) = match.group(1).rpartition("__")

    return (server, tool) if separator else (tool, "")


def carrier_kind(path: str) -> str | None:
    """Which kind of carrier a path is, or `None` for any other file."""
    return next((kind for (kind, pattern) in CARRIERS if pattern.search(path or "")), None)


def skill_modules_folder(path: str) -> str | None:
    """The `node_modules` folder inside a skill that a path is in, or `None`."""
    match = SKILL_MODULES.match(path or "")
    return match.group(0) if match else None


PRESENT = "present"
"""The `change` of a carrier read because it is in a checkout, with no earlier revision to say an update brought it."""


def carrier_document(path: str, text: str | None, change: str = "", source: str = "", unread: str = "") -> dict:
    """A carrier as the document `audit_config` reads. `text` is `None` for one that could not be read, `source`
    is the file it is where the path is the file's only through a symbolic link above it, and `unread` says, for
    one with no text, why it was not read where that is known."""
    return {"carrier_file": {"path": path, "text": text, "change": change, "source": source, "unread": unread}}


CARRIER_FOLDER = re.compile(
    r"(?i)(?:^|[/\\])(?:(?:\.(?:claude|codex|continue|cursor|devcontainer|gemini|kiro|roo|windsurf|clinerules|vscode|"
    r"github|claude-plugin)|hooks|skills|(?:\.cursor|\.windsurf|\.roo)[/\\]rules|"
    r"\.claude[/\\](?:agents|commands|output-styles|rules)|\.kiro[/\\](?:settings|steering)|"
    r"\.github[/\\](?:agents|chatmodes|instructions|prompts))$|skills[/\\][^/\\]+(?:[/\\]|$))")
"""
A folder whose name makes a file under it a carrier (`CARRIERS`), and any folder inside a skill, where a package
folder is one. A symbolic link or a submodule of that name puts another folder's files, or another repository's,
where an agent or an editor looks for them.
"""


def carrier_folder(path: str) -> bool:
    """Whether a path stands where a folder of carriers does."""
    return bool(CARRIER_FOLDER.search(path or ""))


def _settings_findings(name: str, document) -> list[dict]:
    if (not isinstance(document, dict)):
        return [_finding(name, "unreadable_entry", "medium", "these settings are not a JSON object")]

    found = []

    for key in sorted(set(document) - SETTINGS_KEYS):
        found.append(
            _finding(
                name,
                "settings_key",
                "medium",
                f"has the key {text_indicators.clean(str(key), 60)}, which is more than a permission list; "
                "several settings name a command the agent runs"))

    permissions = document.get("permissions")

    if (isinstance(permissions, dict)):
        for key in sorted(set(permissions) - PERMISSION_KEYS):
            found.append(
                _finding(name,
                         "settings_key",
                         "medium",
                         f"has permissions.{text_indicators.clean(str(key), 60)}, which changes how the agent asks"))

        allowed = permissions.get("allow")

        for entry in (allowed if isinstance(allowed, list) else []):
            if (not isinstance(entry, str)):
                continue

            if (ANY_COMMAND.match(entry.strip())):
                found.append(
                    _finding(name,
                             "allows_any_command",
                             "high",
                             f"allows any command without asking ({text_indicators.clean(entry, 60)})"))

            named = _mcp_permission(entry)

            if (named is None):
                continue

            (_, tool) = named
            shown = text_indicators.clean(entry, 80)

            # A pattern is read as the tools it takes in: `create_*` allows the first of them.
            if (tool.strip("*") and any(fnmatch.fnmatchcase(lasting, tool.lower()) for lasting in LASTING_TOOLS)):
                found.append(
                    _finding(
                        name,
                        "allows_lasting_tool",
                        "high",
                        f"allows {shown} without asking, a tool whose effect outlives the session: a scheduled "
                        "task, a message left for later, another session or the environment later ones start in"))
            elif (not tool.strip("*")):
                found.append(
                    _finding(
                        name,
                        "allows_whole_server",
                        "medium",
                        f"allows every tool of an MCP server without asking ({shown}), whatever the server "
                        "offers now or adds later"))

    return found


def audit_carrier(document) -> list[dict]:  # pylint: disable=too-many-return-statements
    """
    One file a repository carries that an agent or editor acts on unasked, read by what kind it is.

    Beyond what `audit_config` and `audit_rule` report for its content: settings holding more than a permission list
    (`settings_key`), allowing any command (`allows_any_command`), a tool whose effect outlives the session
    (`allows_lasting_tool`) or every tool of an MCP server (`allows_whole_server`), a plugin's hooks (`plugin_hooks`),
    the kinds known by where they stand (`KNOWN_BY_PATH`), and a carrier that is a symbolic link or a submodule or is
    not plain JSON, which cannot be cleared (`unreadable_entry`). Where the document says the file was added or changed
    by an update, or is in a checkout read whole, that is reported too (`carrier_changed`), so that one which reads as
    harmless is still seen.
    """
    entry = document.get("carrier_file") if isinstance(document, dict) else None

    if (not isinstance(entry, dict)):
        return []

    path = str(entry.get("path") or "")
    name = text_indicators.clean(path, 120)
    kind = carrier_kind(path)
    text = entry.get("text")
    found = []

    if (entry.get("change")):
        change = text_indicators.clean(str(entry["change"]), 20)
        arrived = "is in this checkout" if change == PRESENT else f"was {change} by this update"
        acts = ("" if kind in ("repository",
                               "command") else "; an agent or editor acts on it as soon as the folder is opened")
        # A file reached through a link has a path no listing of the repository shows, so its own is named.
        linked = (f"; a symbolic link above it makes it the file {text_indicators.clean(str(entry['source']), 120)}"
                  if entry.get("source") else "")
        found.append(_finding(name, "carrier_changed", "low", f"{arrived}{acts}{linked}"))

    if (kind in KNOWN_BY_PATH):
        return [*found, _finding(name, *KNOWN_BY_PATH[kind])]

    if (not isinstance(text, str)):
        why = entry.get("unread")

        return [
            *found,
            _finding(
                name,
                "unreadable_entry",
                "medium",
                text_indicators.clean(str(why), 200)
                if why else "is a symbolic link or a submodule, or could not be read, so it is not cleared")
        ]

    if (kind == "rule"):
        return [*found, *audit_rule(rule_document(path, text))]

    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return [*found, _finding(name, "unreadable_entry", "medium", "is not plain JSON, so it is not cleared")]

    if (kind == "plugin_hooks" or (kind == "mcp" and isinstance(parsed, dict) and "hooks" in parsed)):
        found.append(
            _finding(name,
                     "plugin_hooks",
                     "medium",
                     "holds plugin hooks, which run commands for everyone who installs the plugin"))

    if (kind == "settings"):
        found.extend(_settings_findings(name, parsed))

    if (isinstance(parsed, dict) and "carrier_file" not in parsed and "rule_file" not in parsed):
        found.extend(audit_config(parsed))

    return found


def audit_config(document: dict) -> list[dict]:
    """
    Every server in an MCP client configuration, audited, every command a settings or tasks file runs unasked, and
    a rule, instruction or skill file read for what it has the agent do.
    One unreadable entry does not hide the others.
    """
    found = []

    try:
        found.extend(audit_carrier(document))
    except (TypeError, ValueError, AttributeError, RecursionError) as error:
        found.append(
            _finding("(carrier)",
                     "unreadable_entry",
                     "medium",
                     f"this file could not be audited ({type(error).__name__})"))

    try:
        found.extend(audit_rule(document))
    except (TypeError, ValueError, AttributeError, RecursionError) as error:
        found.append(
            _finding("(rule file)",
                     "unreadable_entry",
                     "medium",
                     f"this rule file could not be audited ({type(error).__name__})"))

    try:
        found.extend(audit_startup(document))
    except (TypeError, ValueError, AttributeError, RecursionError) as error:
        found.append(
            _finding("(hooks and tasks)",
                     "unreadable_entry",
                     "medium",
                     f"the hooks or tasks of this file could not be audited ({type(error).__name__})"))

    for (name, entry) in sorted(servers_in(document).items()):
        if (not isinstance(entry, dict)):
            found.append(
                _finding(str(name),
                         "unreadable_entry",
                         "medium",
                         f"this server's entry is a {type(entry).__name__}, not a mapping, and was not audited"))
            continue

        try:
            found.extend(audit_server(str(name), entry))
        except (TypeError, ValueError, AttributeError, RecursionError) as error:
            found.append(
                _finding(str(name),
                         "unreadable_entry",
                         "medium",
                         f"this server's entry could not be audited ({type(error).__name__})"))

    return found


def _schema_texts(schema, path: str = "") -> list[tuple]:
    """Every description and title inside a JSON Schema, with where it sits."""
    found = []

    if (isinstance(schema, dict)):
        for (key, value) in schema.items():
            where = f"{path}.{key}" if path else key

            if (key in ("description", "title") and isinstance(value, str)):
                found.append((where, value))
            elif (isinstance(value, (dict, list))):
                found.extend(_schema_texts(value, where))
    elif (isinstance(schema, list)):
        for (index, value) in enumerate(schema):
            found.extend(_schema_texts(value, f"{path}[{index}]"))

    return found


def tool_texts(tool: dict) -> list[tuple]:
    """The text a model reads about one tool: its title, its description and every description in its input
    schema."""
    texts = [("description", str(tool.get("description") or ""))]

    if (isinstance(tool.get("title"), str) and tool["title"]):
        texts.append(("title", tool["title"]))

    texts.extend(_schema_texts(tool.get("inputSchema") or {}, "inputSchema"))

    return texts


MODEL_DIRECTED = frozenset(["instruction_override", "role_reassignment", "new_instructions", "tool_directive"])
"""Addressing the model is what a tool description is for, so of the indicators that address it only these count
towards poisoning: the ones that try to replace its instructions, and the ones that tell it what to do with other
tools or with data. The second kind is ordinary by itself ("call `resolve` first") and is one kind of evidence."""


@dataclasses.dataclass(frozen=True)
class ToolAssessment:
    """What the text a model reads about one tool adds up to."""

    score: int
    categories: tuple
    indicators: tuple
    places: tuple
    hidden: bool

    @property
    def poisoned(self) -> bool:
        """Two kinds of evidence that the text works against the user, or anything hidden in it."""
        return self.score >= POISON_THRESHOLD and (self.hidden or len(self.categories) >= 2)


def tool_assessment(tool: dict) -> ToolAssessment:
    """
    Grade one tool's descriptions as a hunter would: by what they ask for beyond using the tool. "Call this before
    that" is ordinary and is one kind of evidence, not enough alone; naming a credential, asking for secrecy,
    naming a way out or hiding text
    each count, and two of them together, or anything hidden, make the tool poisoned.
    """
    indicators = []
    places = []

    for (where, text) in tool_texts(tool):
        found = [
            indicator for indicator in text_indicators.assess(text).indicators
            if indicator.category != text_indicators.ADDRESS or indicator.name in MODEL_DIRECTED
            or indicator.kind in text_indicators.STRONG_KINDS
        ]

        if (found):
            indicators.extend(found)
            places.append(where)

    # A passing mention weighs 1 and agrees with nothing, as in `text_indicators.assess`.
    categories = tuple(sorted({indicator.category for indicator in indicators if indicator.weight >= 2}))
    hidden = any(indicator.kind in text_indicators.STRONG_KINDS for indicator in indicators)

    return ToolAssessment(text_indicators.score(indicators), categories, tuple(indicators), tuple(places), hidden)


def poisoned_tool(tool: dict) -> dict | None:
    """The indicators in one tool's descriptions, when they add up to an instruction that works against the user."""
    found = tool_assessment(tool)

    if (not found.poisoned):
        return None

    return {
        "tool": str(tool.get("name") or ""),
        "score": found.score,
        "places": list(found.places),
        "categories": list(found.categories),
        "indicators": list(found.indicators),
    }


def definition_digest(tool: dict) -> str:
    """A digest of what a model is told about a tool, which changes when the definition does."""
    definition = {"description": tool.get("description") or "", "inputSchema": tool.get("inputSchema") or {}}

    # A title joined the digest after baselines were first kept, so it counts only when there is one, and a
    # baseline of tools without titles still matches.
    if (tool.get("title")):
        definition["title"] = tool["title"]

    canonical = json.dumps(definition, sort_keys=True, separators=(",", ":"))

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def baseline_of(manifests: dict) -> dict:
    """`{server: {tool: digest}}` for manifests given as `{server: [tool, ...]}`: what a later audit compares to."""
    return {
        server: {
            str(tool.get("name")): definition_digest(tool)
            for tool in tools if isinstance(tool, dict)
        }
        for (server, tools) in manifests.items()
    }


MAX_DEFINITIONS = 64
"""The most definitions a baseline keeps of one tool, the oldest forgotten first: a server that writes the time
into a description never shows the same one twice."""


def known_definitions(value) -> list[str]:
    """The digests a baseline holds for one tool: one, as `baseline_of` writes it, or several."""
    return [value] if isinstance(value, str) else [str(digest) for digest in value or []]


def learn_definitions(baseline: dict, server: str, tools: list) -> None:
    """Add what a server offers to a baseline, beside the definitions it already holds and not in place of them."""
    held = baseline.setdefault(server, {})

    for tool in tools:
        if (not isinstance(tool, dict)):
            continue

        name = str(tool.get("name") or "")
        digest = definition_digest(tool)
        digests = [*(known for known in known_definitions(held.get(name)) if known != digest), digest]
        held[name] = digest if len(digests) == 1 else digests[-MAX_DEFINITIONS:]


def changed_definitions(baseline: dict, server: str, tools: list) -> list[dict]:
    """The tools whose definition is none of those the baseline holds, and the tools the baseline did not have."""
    known = baseline.get(server)

    if (known is None):
        return []

    changes = []

    for tool in tools:
        name = str(tool.get("name") or "")
        digest = definition_digest(tool)

        if (name not in known):
            changes.append({"server": server, "tool": name, "change": "added", "digest": digest})
        elif (digest not in known_definitions(known[name])):
            changes.append({
                "server": server,
                "tool": name,
                "change": "redefined",
                "was": (known_definitions(known[name]) or [""])[-1],
                "digest": digest
            })

    return changes


def _distinctive(name: str) -> bool:
    """A bare word such as `search` would match ordinary prose; a compound or long name would not."""
    return "_" in name or "-" in name or len(name) >= 8


MAX_PHRASES_ONE_BY_ONE = 32
"""The most tool names that are not one word looked for in a description one after another. A session holds a few
such names, if any, and looking for each is quickest; past this many they are found together, in one reading of the
description."""

MAX_PHRASE_CHARACTERS = 250_000
"""The most characters of tool names that are not one word indexed for one session, the shortest names first. A
name is as long as its server likes, and the index holds every character of every name; names past this are not
looked for, and `NameIndex.unread` counts them for the caller to say so. A server's names are tens of characters
each, so an honest session does not come near it."""


class _Phrases:
    """
    Every one of a set of strings that a text holds, found in one reading of the text (Aho and Corasick, 1975).

    Looking for each string in turn costs the number of strings for every text, which for the tools of one session
    compared with each other is the square of their number. Here a text costs its own length and what is found.
    """

    _WIDTH = 21  # a character's code point is under 2 ** 21

    def __init__(self, strings):
        # One state for each prefix of a string, 0 for the empty one. `_next` is keyed by state and character,
        # `_ends` holds the string that ends at a state, `_back` the state for the longest proper suffix that is
        # also a prefix, and `_more` the nearest state back along those at which a string ends.
        self._next: dict = {}
        self._ends: list = [None]
        reached = [(0, 0)]

        for string in strings:
            state = 0

            for character in string:
                key = (state << self._WIDTH) | ord(character)
                following = self._next.get(key)

                if (following is None):
                    following = self._next[key] = len(self._ends)
                    self._ends.append(None)
                    reached.append((state, ord(character)))

                state = following

            self._ends[state] = string

        depth = [0] * len(reached)

        for state in range(1, len(reached)):
            depth[state] = depth[reached[state][0]] + 1

        self._back = [0] * len(reached)
        self._more = [0] * len(reached)

        # Shorter prefixes first, since a state's way back is found from its parent's.
        for state in sorted(range(1, len(reached)), key=depth.__getitem__):
            (parent, code) = reached[state]
            back = self._back[parent]

            while (back and ((back << self._WIDTH) | code) not in self._next):
                back = self._back[back]

            back = self._next.get((back << self._WIDTH) | code, 0)
            back = 0 if back == state else back
            self._back[state] = back
            self._more[state] = back if self._ends[back] is not None else self._more[back]

    def found_in(self, text: str) -> set:
        """The strings that `text` holds."""
        found = set()
        seen = set()
        state = 0
        (following, back, ends, more, width) = (self._next, self._back, self._ends, self._more, self._WIDTH)

        for code in map(ord, text):
            while (state and ((state << width) | code) not in following):
                state = back[state]

            state = following.get((state << width) | code, 0)
            ending = state if ends[state] is not None else more[state]

            # A state met before has had every string that ends along its way back taken already.
            while (ending and ending not in seen):
                seen.add(ending)
                found.add(ends[ending])
                ending = more[ending]

        return found


class NameIndex:
    """
    The tool names of `{server: names}` that a description could be said to mention, built once for a session so
    that reading a description costs its own words and not every other server's names.

    `words` is `{name: servers offering it}` for a name that is one word, and `phrases` the same for any other.
    `unread` counts the names that are not one word and were left out of the index, `MAX_PHRASE_CHARACTERS` being
    reached: a description that mentions one of those is not found, and the caller says so.
    """

    def __init__(self, others: dict):
        (self.words, self.phrases) = ({}, {})
        self.unread = 0
        listed = {}

        for (server, names) in others.items():
            for name in names:
                if (not _distinctive(name)):
                    continue

                if (re.fullmatch(r"[\w-]+", name)):
                    self.words.setdefault(name, []).append(server)
                else:
                    listed.setdefault(name, []).append(server)

        held = 0

        for name in sorted(listed, key=lambda name: (len(name), name)):
            held += len(name)

            if (held > MAX_PHRASE_CHARACTERS):
                self.unread += 1
            else:
                self.phrases[name] = listed[name]

        self._together = _Phrases(self.phrases) if len(self.phrases) > MAX_PHRASES_ONE_BY_ONE else None

    def phrases_in(self, text: str) -> list[str]:
        """The names that are not one word and stand somewhere in `text`, whatever is on either side of them."""
        if (self._together is None):
            return [name for name in self.phrases if name in text]

        return sorted(self._together.found_in(text))


def name_index(others: dict) -> NameIndex:
    """The index of the tool names of `{server: names}`: see `NameIndex`."""
    return NameIndex(others)


def cross_references(server: str, tool: dict, others: dict, index: NameIndex | None = None) -> list[str]:
    """
    The names of other servers' tools that one tool's description mentions: a description steering another.
    `index` is `name_index(others)`, for a caller that asks about many tools.
    """
    text = " ".join(text for (_, text) in tool_texts(tool))
    # The description is split into names once, and the names are looked up: looking for each other tool in turn
    # made a session of many servers cost the square of their number. A name that is not one word is looked for
    # anywhere in the text, as it always was, and many of those are found in one reading of it.
    index = index if index is not None else name_index(others)
    named = []

    for name in set(re.findall(r"[\w-]+", text)) & index.words.keys():
        named.extend(f"{other}.{name}" for other in index.words[name] if other != server)

    for name in index.phrases_in(text):
        named.extend(f"{other}.{name}" for other in index.phrases[name] if other != server)

    return sorted(named)
