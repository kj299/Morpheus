#!/usr/bin/env python3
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
Hunt agent telemetry for malicious agentic AI behavior from the command line.

    ./hunt.py run fixtures/sessions/ fixtures/mcp/                         # every hunt, findings as JSON
    ./hunt.py run --hunt AAH-003 --min-severity high --table telemetry.jsonl
    ./hunt.py run ~/.claude/projects ~/.codex/sessions --table             # the session logs agents keep
    ./hunt.py run defender_export.csv --table                              # an EDR export
    ./hunt.py run --allow-host artifacts.example.com --window 900 --table logs/
    ./hunt.py audit-config ~/.cursor/mcp.json                              # MCP configuration and tool checks
    ./hunt.py audit-pull --repo ~/src/project --table                      # what a pull or a clone brought in
    ./hunt.py scan-text --file suspicious_issue.md                         # injection indicators in one text
    ./hunt.py baseline approved_tools.json > tool_baseline.json            # for AAH-007 later
    ./hunt.py run logs/ > results.json                                     # then silence one that is harmless:
    ./hunt.py suppress P-... --from results.json --file known.json --reason "nightly deploy"
    ./hunt.py run logs/ --suppressions known.json --table
    ./hunt.py measure ~/.claude/projects > counts.json                     # what each threshold would report
    ./hunt.py catalog --markdown

Needs only the Python standard library. Exit status: 0 with no findings at or above `--fail-on` (default
`critical`; `high` for audit-config, `medium` for audit-pull), 1 with some, and 2 when the hunt could not be run,
when one hunt did not finish or, under `--strict`, when any input was skipped. A
line or file that cannot be read is otherwise skipped, counted, and named on standard error: a skipped line is a
blind spot, so the count is never left out.
"""

import argparse
import json
import os
import shlex
import sys

# The engine is `morpheus.utils.agentic_hunt`, which needs only the standard library; reading it from this checkout
# lets the script run where Morpheus is not installed.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python", "morpheus"))

from morpheus.utils.agentic_hunt import catalog  # noqa: E402  pylint: disable=wrong-import-position
from morpheus.utils.agentic_hunt import identity  # noqa: E402  pylint: disable=wrong-import-position
from morpheus.utils.agentic_hunt import measure  # noqa: E402  pylint: disable=wrong-import-position
from morpheus.utils.agentic_hunt import service  # noqa: E402  pylint: disable=wrong-import-position
from morpheus.utils.agentic_hunt import text_indicators  # noqa: E402  pylint: disable=wrong-import-position


def suppressed_lines(suppressed: dict) -> list[str]:
    """What a list of suppressions did, so that a result it shortened never reads as a clean one."""
    lines = []

    if (suppressed["total"]):
        counts = ", ".join(f"{suppressed['counts'][severity]} {severity}" for severity in reversed(catalog.SEVERITIES)
                           if severity in suppressed["counts"])
        lines.append(f"{suppressed['total']} finding(s) hidden by suppressions ({counts})")

    for (key, why) in (("outgrown", "above the severity its entry holds to"), ("ended", "its entry has ended")):
        if (suppressed[key]):
            lines.append(f"reported again, {why}: {', '.join(suppressed[key])}")

    return lines


def table(result: dict, ids: bool = False) -> str:
    """Findings as aligned text for a terminal. Every cell is already cleaned of control characters."""
    rows = [("SEVERITY", "HUNT", "SESSION", "TIME", "SUMMARY")]

    for finding in result["findings"]:
        rows.append((finding["severity"],
                     finding["hunt_id"],
                     finding["session_id"][:40] or "-",
                     finding["ts"] or "-",
                     finding["summary"]))

    widths = [max(len(row[column]) for row in rows) for column in range(4)]
    lines = ["  ".join(cell.ljust(width) for (cell, width) in zip(row[:4], widths)) + "  " + row[4] for row in rows]

    if (ids):
        named = [
            f"\n          {finding['id']}  {finding['pattern_id'] or ''}".rstrip() for finding in result["findings"]
        ]
        lines = [line + name for (line, name) in zip(lines, ["", *named])]

    coverage = result["coverage"]
    lines.append(f"\n{result['total']} finding(s) over {coverage['events']} event(s), "
                 f"{coverage['sessions']} session(s), {coverage['configs']} configuration(s)")

    lines.extend(suppressed_lines(result["suppressed"]))

    if (result["truncated"]):
        lines.append(f"showing the first {len(result['findings'])}; raise --limit to see the rest")

    if (coverage["not_hunted"]):
        kinds = list(coverage["not_hunted"].items())
        more = f"; and {len(kinds) - 3} more kind(s)" if len(kinds) > 3 else ""
        lines.append("read and not hunted: " + "; ".join(f"{count} x {kind}" for (kind, count) in kinds[:3]) + more)

    if (coverage["missing_types"]):
        lines.append(f"no {', '.join(coverage['missing_types'])} events: hunts that need them saw nothing")

    return "\n".join(lines)


def warn_skipped(coverage: dict) -> None:
    """Say on standard error what the hunt did not cover, so a quiet result is never mistaken for a clean one."""
    if (coverage.get("skipped")):
        print(
            f"hunt.py: {coverage['skipped']} line(s) or file(s) could not be read and were NOT hunted, e.g. "
            f"{'; '.join(coverage['skipped_examples'][:3])}",
            file=sys.stderr)

    if (coverage.get("failed_hunts")):
        print(f"hunt.py: hunt(s) did NOT complete and report nothing: {', '.join(coverage['failed_hunts'])}",
              file=sys.stderr)

    if (coverage.get("limits")):
        print(f"hunt.py: a hunt compared LESS than the data holds: {'; '.join(coverage['limits'])}", file=sys.stderr)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run hunts over telemetry, transcripts, manifests and configurations")
    run.add_argument("paths", nargs="+", help="files, or directories to read every telemetry file under")
    run.add_argument("--hunt", action="append", dest="hunt_ids", choices=sorted(catalog.BY_ID))
    run.add_argument("--window", type=int, dest="window_seconds", help="seconds a sequence may span (600)")
    run.add_argument("--allow-host",
                     action="append",
                     dest="allow_hosts",
                     help="a destination that is ordinary here, added to the default list; a leading dot allows "
                     "every host under a domain, and github.com/acme is an account on GitHub")
    run.add_argument("--replace-allowlist",
                     action="store_true",
                     help="use only the --allow-host values, without the default list")
    run.add_argument("--calls-per-minute", type=int, help="tool calls in a minute that count as a burst (30)")
    run.add_argument("--distinct-files", type=int, help="files read in a session that count as a sweep (50)")
    run.add_argument("--injection-threshold", type=int, help="indicator score at which text is reported (3)")
    run.add_argument("--baseline", dest="baseline_path", help="tool baseline from the baseline command, for AAH-007")
    run.add_argument("--min-severity", default="info", choices=catalog.SEVERITIES)
    run.add_argument("--fail-on", default="critical", choices=catalog.SEVERITIES)
    run.add_argument("--limit", type=int, help="the most findings to print; all of them by default")
    run.add_argument("--strict", action="store_true", help="exit 2 if any line or file could not be read")
    run.add_argument("--table", action="store_true", help="print a table rather than JSON")
    run.add_argument("--ids", action="store_true", help="with --table, each finding's id and pattern id")
    run.add_argument("--suppressions", help="a file of findings known to be harmless, as the suppress command writes")

    audit = commands.add_parser(
        "audit-config",
        help="audit an MCP client configuration, a file of hooks or folder-open tasks, a rule, instruction or skill "
        "file, or a tool manifest")
    audit.add_argument("path")
    audit.add_argument("--baseline", dest="baseline_path")
    audit.add_argument("--suppressions", help="a file of findings known to be harmless")
    audit.add_argument("--ids", action="store_true", help="with --table, each finding's id and pattern id")
    audit.add_argument("--fail-on", default="high", choices=catalog.SEVERITIES)
    audit.add_argument("--table", action="store_true")

    pull = commands.add_parser(
        "audit-pull",
        help="audit the hooks, folder-open tasks, rule files and MCP registrations a pull, merge or rebase "
        "brought into a checkout, before the folder is opened with an agent; after a git checkout, name the "
        "revision you left with --from, or use --all. One run reads 2 MiB of these files, the smallest first, "
        "and reports the rest as not read")
    pull.add_argument("--repo", default=".", help="the checkout (default: the current directory)")
    since = pull.add_mutually_exclusive_group()
    since.add_argument(
        "--from",
        dest="old",
        help="the revision before the update (default: where the checkout was before its last pull, "
        "merge, rebase or reset; where it has had none, as a fresh clone has not, every such file is read)")
    since.add_argument("--all",
                       dest="whole",
                       action="store_true",
                       help="read every such file in the checkout, not only what an update brought")
    pull.add_argument("--to", dest="new", default="HEAD", help="the revision after it (HEAD)")
    pull.add_argument("--fail-on", default="medium", choices=catalog.SEVERITIES)
    pull.add_argument("--table", action="store_true")
    pull.add_argument("--install-hooks",
                      action="store_true",
                      help="write post-merge, post-checkout, post-rewrite and post-commit hooks into the checkout "
                      "that run this audit after each pull, merge, rebase and checkout, and exit. The post-commit "
                      "hook acts only on a merge commit, which is how a merge that stopped on a conflict is "
                      "finished. Git runs none of them after a reset, a cherry-pick, a revert or `git am`: run the "
                      "audit by hand after those. The hooks run this copy of the script, so none is written into the "
                      "checkout the copy is in, where a pull could change it")

    suppress = commands.add_parser(
        "suppress",
        help="record that a finding is harmless, by its id (that one) or its pattern id (every one like it)")
    suppress.add_argument("name", help="the finding's id (F-...) or pattern_id (P-...)")
    suppress.add_argument("--from", dest="results", required=True, help="the JSON a run printed, holding the finding")
    suppress.add_argument("--file", required=True, help="the list to add it to; made if it is not there")
    suppress.add_argument("--reason", required=True, help="why it is harmless, for whoever reads the list next")
    suppress.add_argument("--days", type=int, default=90, help="how long the entry holds (90); 0 for no end")

    scan = commands.add_parser("scan-text", help="score one text for injection indicators and credentials")
    source = scan.add_mutually_exclusive_group(required=True)
    source.add_argument("--file")
    source.add_argument("--text")

    commands.add_parser("summarize",
                        help="what event types, sessions and times the files cover").add_argument("paths", nargs="+")
    commands.add_parser(
        "measure",
        help="how the thresholds sit against these files, as counts only: no name, path or text of them is printed"
    ).add_argument("paths", nargs="+")
    commands.add_parser("baseline", help="digest every tool definition, for AAH-007").add_argument("paths", nargs="+")

    listing = commands.add_parser("catalog", help="the hunts, as JSON or as the skill's reference page")
    listing.add_argument("--markdown", action="store_true")
    listing.add_argument("--hunt", dest="hunt_id", choices=sorted(catalog.BY_ID))

    return parser.parse_args(argv)


HOOK_MARK = "# agentic-hunt audit-pull"
HOOKS = {
    "post-merge": "ORIG_HEAD HEAD",
    "post-rewrite": "ORIG_HEAD HEAD",
    "post-checkout": '"$1" "$2"',
    "post-commit": '"HEAD^1" HEAD'
}
"""The git hooks that fire after an update, and the two revisions each compares. None of them can stop the update:
they report what it brought in before anything opens the folder. Between them they run after a pull, a merge, a
rebase and a checkout of another commit.

`post-commit` is there for one case. A merge that stops on a conflict, as a pull does too, is finished with
`git commit` or `git merge --continue`, and git then runs `post-commit` and not `post-merge`: the update came in
with no hook run. Git runs `post-commit` after every commit of the person's own as well, so the hook leaves at once
unless the commit just made is a merge, and then compares it with the side the person was on.

Nothing runs after `git reset`, for which git has no hook, nor after a cherry-pick, a revert or `git am`, which
bring one commit's changes in as an ordinary commit: a hook there would audit every commit of the person's own."""

HOOK_GUARDS = {
    # A checkout of one file passes the same commit twice and changes nothing a pull would.
    "post-checkout": '[ "$1" = "$2" ] && exit 0\n',  # Only a merge has a second parent.
    "post-commit": 'git rev-parse -q --verify "HEAD^2^{commit}" >/dev/null 2>&1 || exit 0\n'
}
"""What a hook checks before it runs the audit, and leaves without a word where there is nothing to audit."""

NOT_AUDITED = (
    "agentic-hunt: this update was not audited: the script that audits is in this checkout, so the update can "
    "have changed it. Run audit-pull from another copy.")
"""What a hook says where the update it runs after can have changed the script it would run."""


def install_hooks(repo: str) -> list[str]:
    """
    Write the hooks into `repo`, and return the paths written. A hook that is already there and is not one of
    these is left alone and named in the error, since replacing someone's hook is not this command's to do.

    None is written into the checkout this script lies in. A hook runs after the update, and there the update can have
    changed this script and the engine beside it, so what a pull brought would be run to say what it brought. That
    checkout can run hooks written for another one all the same, where the two are worktrees of one repository or
    `core.hooksPath` is the person's own, so each hook looks where it is before it runs the script.
    """
    script = os.path.realpath(__file__)

    if (service.in_checkout(repo, script)):
        raise service.inputs.InputError(
            "this script is in the checkout it would audit, so a pull could change it and the hook would "
            "run the change; install the hooks from another copy of this repository, one you have read and do not pull")

    folder = service.hooks_folder(repo)
    os.makedirs(folder, exist_ok=True)
    written = []
    blocked = []

    for (name, revisions) in HOOKS.items():
        path = os.path.join(folder, name)

        # A link is someone else's too, and writing through one that leads nowhere yet would make the file it names.
        if (os.path.islink(path)):
            blocked.append(path)
            continue

        if (os.path.exists(path)):
            with open(path, encoding="utf-8", errors="replace") as handle:
                if (HOOK_MARK not in handle.read()):
                    blocked.append(path)
                    continue

        (old, new) = revisions.split()
        body = (
            f"#!/bin/sh\n{HOOK_MARK}\n"
            f"# Reports what this update added or changed among the files an agent or editor acts on unasked.\n"
            f"{HOOK_GUARDS.get(name, '')}"
            f'case {shlex.quote(script)} in "$(pwd -P)"/*) echo "{NOT_AUDITED}" >&2; exit 0;; esac\n'
            f'exec {shlex.quote(sys.executable)} -I {shlex.quote(script)} audit-pull --repo . --from {old} --to {new}'
            f" --table\n")

        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(body)

        os.chmod(path, 0o755)
        written.append(path)

    if (blocked):
        raise service.inputs.InputError("a hook is already there and was left alone: " + ", ".join(blocked))

    return written


def pull_table(result: dict) -> str:
    """What an update brought in, for a terminal: one line per finding, with the file it is about."""
    coverage = result["coverage"]
    lines = [
        f"{finding['severity']:<8}  {', '.join(finding['refs'])}: {finding['summary']}\n"
        f"          {'; '.join(finding['evidence'])}" for finding in result["findings"]
    ]
    (old, new) = coverage["revisions"]
    count = f"{len(coverage['carriers'])} file(s) an agent or editor acts on unasked"

    if (coverage["whole_checkout"]):
        lines.append(f"{count} in {new}, all of them read and not only an update's; "
                     f"{result['total']} finding(s)")
    else:
        lines.append(f"{count} changed between {old} and {new}; {result['total']} finding(s)")

    if (coverage["unchanged"]):
        lines.append("The two hold the same files, so nothing was read. To read every such file, use --all.")

    # A submodule's files are another repository's, which this audit has not read: say so, or it reads as cleared.
    if (coverage.get("submodules_not_read")):
        more = coverage["submodules_not_read"] - len(coverage["submodules"])
        lines.append(f"{coverage['submodules_not_read']} submodule(s) NOT read, their files being in another "
                     f"repository: {', '.join(coverage['submodules'])}{f' and {more} more' if more > 0 else ''}. "
                     "Run this audit in each one's checkout.")

    if (coverage.get("dot_files_not_read")):
        more = coverage["dot_files_not_read"] - len(coverage["dot_files"])
        lines.append(
            f"{coverage['dot_files_not_read']} other file(s) under a name that starts with a dot NOT read. Such "
            "a name is where tools keep what they act on, and this audit does not know these: "
            f"{', '.join(coverage['dot_files'])}{f' and {more} more' if more > 0 else ''}.")

    if (coverage.get("links_not_followed")):
        lines.append(f"{coverage['links_not_followed']} symbolic link(s) NOT followed: the repository holds more "
                     "links, or more files behind them, than this audit follows, so a file reached only through one "
                     "of them was not read.")

    # Each is a finding as well, so the exit status says it too; this says how many and why in one place.
    if (coverage.get("carriers_not_read")):
        more = coverage["carriers_not_read"] - len(coverage["carriers_not_read_examples"])
        lines.append(f"{coverage['carriers_not_read']} of these file(s) NOT read: together they hold more than this "
                     "audit reads in one run, and the smallest were read first. Not read: "
                     f"{', '.join(coverage['carriers_not_read_examples'])}{f' and {more} more' if more > 0 else ''}. "
                     "Audit each with `hunt.py audit-config <file>`.")

    if (coverage["carriers"]):
        lines.append("Read each before opening this folder with an agent or an editor.")

    return "\n".join(lines)


def _failed(result: dict, fail_on: str) -> bool:
    floor = catalog.SEVERITIES.index(fail_on)

    return any(catalog.SEVERITIES.index(severity) >= floor and count for (severity, count) in result["counts"].items())


def dispatch(args: argparse.Namespace) -> int:
    if (args.command in ("run", "audit-config")):
        suppressions = identity.load(args.suppressions) if args.suppressions else None

        if (args.command == "run"):
            ctx = service.context(window_seconds=args.window_seconds,
                                  allow_hosts=args.allow_hosts,
                                  replace_allowlist=args.replace_allowlist,
                                  baseline_path=args.baseline_path,
                                  calls_per_minute=args.calls_per_minute,
                                  distinct_files=args.distinct_files,
                                  injection_threshold=args.injection_threshold)
            result = service.run(args.paths,
                                 args.hunt_ids,
                                 ctx=ctx,
                                 min_severity=args.min_severity,
                                 strict=args.strict,
                                 limit=args.limit,
                                 suppressions=suppressions)
        else:
            result = service.audit_config(args.path, args.baseline_path, suppressions=suppressions)

        print(table(result, args.ids) if args.table else json.dumps(result, indent=2))
        warn_skipped(result["coverage"])

        if (_failed(result, args.fail_on)):
            return 1

        # A hunt that did not finish is not a clean result, whatever the other hunts found.
        return 2 if result["coverage"].get("failed_hunts") else 0

    if (args.command == "suppress"):
        if (args.days < 0):
            raise ValueError("--days must be 0 or more")

        with open(args.results, encoding="utf-8-sig") as handle:
            entry = identity.add(args.file, args.name, args.reason, json.load(handle), args.days)

        print(f"{args.file}: {entry['id']} is hidden up to {entry['up_to']}, "
              f"{'until ' + entry['until'] if entry['until'] else 'with no end'}")

        return 0

    if (args.command == "audit-pull"):
        if (args.install_hooks):
            for path in install_hooks(args.repo):
                print(f"wrote {path}")

            return 0

        result = service.audit_update(args.repo, args.old, args.new, whole=args.whole)
        print(pull_table(result) if args.table else json.dumps(result, indent=2))

        return 1 if _failed(result, args.fail_on) else 0

    if (args.command == "scan-text"):
        if (args.file):
            with open(args.file, encoding="utf-8-sig", errors="replace") as handle:
                text = handle.read()
        else:
            text = args.text

        print(json.dumps(service.scan_text(text), indent=2))
    elif (args.command == "summarize"):
        print(json.dumps(service.summarize(args.paths), indent=2))
    elif (args.command == "measure"):
        print(json.dumps(measure.measure(args.paths), indent=2))
    elif (args.command == "baseline"):
        print(json.dumps(service.baseline(args.paths), indent=2, sort_keys=True))
    elif (args.markdown):
        sys.stdout.write(catalog.markdown())
    elif (args.hunt_id):
        print(json.dumps(service.explain_hunt(args.hunt_id), indent=2))
    else:
        print(json.dumps(service.list_hunts(), indent=2))

    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command. Whatever goes wrong, the exit status is 2 and never 1, which means findings."""
    # A console that cannot show a character gets an escape for it, not a traceback.
    for stream in (sys.stdout, sys.stderr):
        if (hasattr(stream, "reconfigure")):
            stream.reconfigure(errors="backslashreplace")

    args = parse_args(sys.argv[1:] if argv is None else argv)

    try:
        return dispatch(args)
    except (OSError, ValueError) as error:
        # The message may quote a file name or a line of telemetry: it is cleaned like any finding.
        print(f"hunt.py: {text_indicators.clean(str(error), 400)}", file=sys.stderr)
    except Exception as error:  # pylint: disable=broad-exception-caught
        print(f"hunt.py: could not complete ({type(error).__name__}: {text_indicators.clean(str(error), 300)})",
              file=sys.stderr)

    return 2


if __name__ == "__main__":
    sys.exit(main())
