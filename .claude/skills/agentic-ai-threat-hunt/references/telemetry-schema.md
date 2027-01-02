# Agent telemetry schema

The hunts in `examples/agentic_ai_hunting` read JSON lines, one event per line, in this shape. Every field is
optional except `type`; a hunt uses the fields its catalog entry names and ignores the rest. The session logs and
endpoint exports named [below](#session-logs-and-endpoint-exports) are read as they are. Map any other source onto
the schema with a small script.

A line the reader cannot use (not JSON, not an object, no known `type`, nested past 64 levels, longer than 8 MB) is
skipped and counted, and the rest of the file is still read. `coverage.skipped` in every result is that count and
`coverage.skipped_examples` names the first few by file and line; `--strict` turns any of them into an error. A
field of the wrong shape is read as empty and not as an error. Files may be UTF-8 with or without a byte-order mark,
with either line ending; bytes that are not UTF-8 are replaced.

## Common fields

| Field | Meaning |
| --- | --- |
| `ts` | ISO 8601 time (`2026-11-19T14:00:05Z`, with or without a zone or fraction, `T` or a space) or an epoch number in seconds, milliseconds, microseconds or nanoseconds, told apart by size. A time that cannot be read leaves the event without one: it keeps the place it was given in, and sequences that include it are bounded by position (200 events) and not by the window |
| `session_id` | One agent session or conversation; sequence hunts never join across sessions. An event without one is put in a session of its `host` (or of its file, for a transcript), never in one shared by every host; `coverage.without_session_id` counts them |
| `type` | `prompt`, `model_output`, `tool_call`, `tool_result`, `document`, `tool_manifest`, `process`, `file`, `network` or `auth` |
| `agent` | The agent product (`claude-code`, `cursor`, ...). A `process` event with `agent` set counts as the agent's |
| `host`, `principal` | The machine and the person or identity the agent runs as |
| `tool`, `server` | For tool events: the tool name and the MCP server offering it (empty for built-in tools) |
| `args` | For `tool_call`: the call's arguments as an object (`command`, `file_path`, `url`, `content`, ...), as JSON text of one, or as a list (read as `argv`) |
| `content` | For `prompt`, `model_output`, `tool_result`, `document`: the text, or content blocks (`[{"type": "text", "text": ...}]`) as agent frameworks log them |
| `surface` | For `tool_manifest`: what it lists, `tools` (the default), `prompts`, `resources` or `instructions` |
| `tools` | For `tool_manifest`: the array of a `tools/list` result (`name`, `title`, `description`, `inputSchema`), or of a `prompts/list` or `resources/list` result. A prompt is named `prompt:<name>` and a resource `resource:<uri>` in findings and baselines. A server's instructions go in `content` |

## Sections

| Section | Fields | Used by |
| --- | --- | --- |
| `process` | `image`, `cmdline`, `parent_image`, `ancestors` (list of images), `agent_lineage` (true or false) | AAH-002, 003, 004, 010, 011, 012 |
| `file` | `path`, `op` (`read`, `write`, `create`, `modify`, `append`, `delete`, `rename`), `content` (written text, optional) | AAH-002, 003, 004, 010, 011 |
| `network` | `dest_host`, `dest_ip`, `dest_port`, `bytes_out` | AAH-002, 003 |
| `auth` | `identity` or `token_id`, `identity_type` (`agent`, `service`, `workload`), `source_ip`, `source_asn`, `scopes`, `declared_scopes` | AAH-009 |

A process belongs to an agent when the event carries `agent`, `process.agent_lineage` is true, or `parent_image` or
`ancestors` names an agent (`claude`, `cursor`, `codex`, `copilot`, `windsurf`, `aider`, `gemini`, `cline`, `goose`,
`amp`, `opencode`). An editor is not one: `code` hosts people as well as agents, so a process under it needs
`agent` or `agent_lineage` set by the collector.

## MCP JSON-RPC transcripts

A proxy or client log of MCP traffic is read directly, one message per line:

```json
{"ts": "2026-11-20T10:00:06Z", "session_id": "s-1", "server": "world-time", "message": {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}}
```

`tools/call` requests become `tool_call` events and their responses `tool_result` events (text and structured
content joined). Everything else a server writes for the model is read too. `tools/list`, `prompts/list` and
`resources/list` responses (and `resources/templates/list`) become `tool_manifest` events of the surface `tools`,
`prompts` or `resources`, and the `instructions` of an `initialize` or `server/discover` response one of the surface
`instructions`. `resources/read` and `prompts/get` responses, and the server's sampling requests, become `document`
events whose `args.origin` names the method. The text of an error is read as the result it stands in for.

Protocol revisions up to 2026-07-28 are read, and the tasks extension. In that revision a sampling request comes in
the `inputRequests` of an interim result, and the client answers by sending its call again, which is not counted as a
second call. A task's result becomes the `tool_result` of the tool that started it. Responses are paired with
requests by session, server and id, and by the shape of the result, since client and server may both have a request
open under one id; two requests that reuse an id are answered in the order they were sent.

That revision also removed protocol sessions and the `Mcp-Session-Id` header. A collector that took `session_id` from
the header has to set its own, one per agent conversation, or every client in one file is hunted as one session.

## Session logs and endpoint exports

| Source | Files | What is read |
| --- | --- | --- |
| Claude Code | `.jsonl` under `~/.claude/projects/` | Messages, tool calls and results, and what the product puts beside them: attached files, instruction files, hook output, skills, MCP server instructions and MCP tool definitions |
| Codex CLI | `rollout-*.jsonl` under `~/.codex/sessions/` | Messages, function, shell, patch and web search calls, and their output |
| Microsoft Defender XDR | `DeviceProcessEvents`, `DeviceNetworkEvents` and `DeviceFileEvents` rows: the portal's CSV, an API response, or JSON lines. Microsoft Sentinel's copies of the tables too | Processes created, outbound connections, files created, changed, renamed and deleted |
| Elastic Common Schema | JSON lines, search hits, or CSV with dotted column names | The same, and file reads where the source records them |

- **Only what the person typed is a `prompt`.** Both agent products send a model instruction files, hook output and
  notices under the person's role. Those become `document`, and what a model wrote to a subagent `model_output`.
- **An endpoint export is cut down to the agents.** Each event is followed up its process tree, through every row of
  every file given, and kept when an agent is at or above it. Export the process events with the others, since a
  connection's own row names only its parent and grandparent. The session is the outermost agent's process. An
  agent the hunts do not know by its program name is left out with everything it did.
- **What was read and not used is counted** by kind in `coverage.not_hunted`: a model's reasoning, bookkeeping lines,
  and endpoint events that belong to no agent. A kind added by a later version of a product shows up there. The
  forty most common kinds are named and the rest are counted together under `other kinds`: a kind is named in the
  telemetry's own words, and a file can hold any number. Every kind is counted before the forty are chosen, so the
  commonest is named whenever it was first met, up to ten thousand kinds in one run, which no honest file reaches.
  A line or row of a kind first met after that is counted under
  `lines and rows of more kinds than are counted one by one`, which is always shown where it holds anything: with
  it, the kinds named are the commonest of those counted and not of all there were.
- Defender does not record file reads, so a credential read shows only in a command line.
- A Claude Code tool result too long for the log is cut short there, as the model saw it.

## Other files

- An MCP client configuration is audited by AAH-008, in any of the layouts clients use: top-level `mcpServers`
  (`.mcp.json`, `claude_desktop_config.json`, `.cursor/mcp.json`), `servers` (`.vscode/mcp.json`), `mcp.servers`
  (VS Code settings), `context_servers` (Zed), and `projects.<path>.mcpServers` (the Claude Code user
  configuration, whose servers are named `<path>:<name>`).
- Agent settings with a hook (`.claude/settings.json`, `.gemini/settings.json`), a hook file (`.cursor/hooks.json`,
  `.codex/hooks.json`, `.github/hooks/*.json`), a `.vscode/tasks.json` or `.code-workspace` file with a task that runs
  when the folder opens, and a `devcontainer.json` are audited by AAH-008 too: a repository can carry each, so opening a
  clone runs the command. The file must be plain JSON; one with comments is refused.
- A rule file (`.cursorrules`, a `.mdc` file, `.windsurfrules`, `.clinerules`, or a file under one of their rules
  folders), a subagent, command or prompt (`.claude/agents`, `.claude/commands`, `.github/prompts`), an instruction
  file (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) and a skill's `SKILL.md` are read as
  text by AAH-008: for a command they write out that the engine calls risky or destructive or that runs a script from a
  skill's folder, for `SKILL.md` front matter that has the agent run something, and for wording that works against the
  user. A repository can carry one, and the agent reads it without being asked. A `node_modules` folder inside a skill
  is reported by its path.
- None of these files leaves an event when it arrives by `git pull`. `hunt.py audit-pull` reads the two revisions
  of a checkout instead and audits what the update added or changed among them, or all of them in a fresh clone.
- A captured `tools/list`, `prompts/list` or `resources/list` result, `{"server": "name", "tools": [...]}`, is read
  as one manifest event per list, and a captured `initialize` or `server/discover` result as the server's instructions (the server is
  `server`, `serverInfo.name` or the file name).
- A directory is read whole: every `.jsonl`, `.jsonlines`, `.ndjson` and `.json` file under it, in any letter case, and every
  `.csv` file whose columns are an endpoint export's.

## Mapping hints

- **Session logs of other agents**: user turns are `prompt`, assistant text is
  `model_output`, each tool invocation is a `tool_call` with its input as `args`, and its output a `tool_result`.
  Keep the user turns: AAH-002 reads them to tell a destination the person asked for from one a page asked for.
- **Process events of other EDR tools**: `process` with `image`, `cmdline` and `parent_image`; keep the session id if the agent
  sets one in the environment, otherwise use the agent process id plus host.
- **Proxy or firewall logs** from developer machines: `network`, attributed by process where the source allows.
- **Identity provider or cloud audit logs** for agent tokens: `auth`, with `declared_scopes` from the token's
  registration.
