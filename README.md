# HAINDY

[![CI](https://github.com/Haindy/haindy/actions/workflows/ci.yml/badge.svg)](https://github.com/Haindy/haindy/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/haindy.svg)](https://pypi.org/project/haindy/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

Give coding agents computer use.

HAINDY lets coding tools like Claude Code, Codex CLI, and OpenCode interact with real desktop and mobile apps by seeing the screen, clicking, typing, scrolling, and validating flows. Use it when your agent needs to work with a real UI instead of a DOM or selector tree.

```bash
pip install haindy
haindy setup
```

After setup, open your coding agent and use the `haindy` skill against a live app.

## Agent integration

HAINDY ships with bundled skills that `haindy setup` installs automatically for detected AI CLIs.

Supported CLIs:

- Claude Code
- Codex CLI
- OpenCode

If one of those CLIs is installed, `haindy setup` copies the HAINDY skill into the agent's skill directory and points the agent at the setup flow. For other coding agents, you can still use HAINDY by prompting them directly with the examples below.

## Try it now

Open your coding agent and use the `haindy` skill against a running desktop app, Android emulator or device, or iOS simulator or device.

If you are running an app locally, try prompts like:

- "Use HAINDY to do exploratory testing on my app."
- "Use HAINDY to test creating a new account."
- "Use HAINDY to check whether the login flow works end to end."
- "Use HAINDY to explore the settings screen and report whether notifications can be toggled."

Your agent will start the session, interact with the UI, and return screenshots and structured results.

## CLI usage

HAINDY can also be driven directly from the command line when you want explicit command-by-command control.

Start a session, read the returned `session_id`, and pass it explicitly to later commands:

```bash
haindy session new --desktop
haindy screenshot --session <SESSION_ID>
haindy act "click the Login button" --session <SESSION_ID>
haindy session close --session <SESSION_ID>
```

For mobile:

```bash
haindy session new --android --android-serial emulator-5554
haindy session new --ios --ios-udid <UDID>
```

For session hygiene:

```bash
haindy session prune --older-than 7
```

Every command returns structured JSON. A typical response looks like this:

```json
{
  "session_id": "8f4d2c1e-7c2d-4d92-a0bc-3d0a9c6c1b5e",
  "run_id": null,
  "command": "screenshot",
  "status": "success",
  "response": "Screenshot captured.",
  "screenshot_path": "/absolute/path/to/screenshot.png",
  "meta": {
    "exit_reason": "completed",
    "duration_ms": 0,
    "actions_taken": 0
  }
}
```

Under the hood, each action goes through a computer-use AI provider (OpenAI, Google Gemini, or Anthropic Claude) that takes a screenshot, reasons about the UI, and performs real OS-level input -- mouse, keyboard, scroll -- against the actual application. No DOM hooks, no selectors, no browser automation.

### Supported platforms

| Platform | Automation method |
|----------|------------------|
| Linux/X11 | uinput + xdotool + ffmpeg |
| macOS | pynput + mss |
| Windows | pynput + mss |
| Android | ADB |
| iOS | idb |

## act vs test vs explore

- **`act`** -- execute a single action ("click the submit button", "type hello into the search field")
- **`test`** -- dispatch a multi-step scenario with outcome validation, then poll `test-status`
- **`explore`** -- dispatch an open-ended goal, then poll `explore-status`

Use `test` when the scenario is backed by written requirements, a test plan, wireframes, or other explicit documentation and you want structured execution plus validation. Use `explore` when the goal is clear but the path is not, or when you are working from product knowledge rather than supporting docs. Use `act` when you want tight step-by-step control and to inspect the screen after each command.

For execute-mode commands such as `act`, HAINDY reports a failure if the computer-use provider returns no executable action for the requested step.

`act` returns the full screen captured after the last input. A successful
dispatch does not prove a change persisted. Check the image or use `test` for
expected-result validation. If capture fails, the response reports which inputs
ran and returns a null screenshot path. Inspect the screen before retrying.

The stabilization delay defaults to 2,000 ms
(`HAINDY_ACTIONS_COMPUTER_TOOL_STABILIZATION_WAIT_MS`). Screenshot requests skip
that delay. Existing overrides, including 1,000 ms in older example files, still
apply. To send a full image with the first OpenAI Computer Use request, set
`computer_use.openai_initial_screenshot` in settings or
`HAINDY_OPENAI_CU_INITIAL_SCREENSHOT=true`. This can avoid a screenshot round
trip but adds an image upload even when the model would have acted directly.
It is off by default. See the [benchmark and timing guide](docs/RUNBOOK.md#computer-use-evidence-and-timing).

To try local observation on a single X11 display, Android or compatible iOS
target, set `HAINDY_CU_LOCAL_OBSERVATION=true` before starting a session.
It is off by default. HAINDY checks the target before input and waits for
a visible change to settle. An unchanged screen can use the entire
`HAINDY_CU_OBSERVATION_TIMEOUT_MS` budget (5,000 ms by default). A changed
layout can stop a queued action. Check the returned screen before proceeding.
See [limits and rollback](docs/RUNBOOK.md#local-observation) and
[paired results](docs/research/LOCAL_OBSERVATION.md).

On a single Linux X11 display, also set `HAINDY_CU_LOCAL_PRIMITIVES=true`
to try literal navigation commands such as `haindy act "press tab" --session <id>`
or `haindy act "scroll down 120 pixels" --session <id>`. The focused target
gets one direct input without a planner request. Check the returned screen.
Both options default to false. Other instructions still use the configured
provider. See the [exact grammar and restrictions](docs/RUNBOOK.md#local-navigation)
and [measurements](docs/research/INTERRUPTIBLE_CONTROL.md).

### Grounded exploration

`explore` can choose an input while assessing the screen. Its compact
mode asks for just the next decision and new facts. It shortens corrective
scrolls and can replace quoted text in a focused single-line field, then
checks the exact result before continuing.

Google, OpenAI and Anthropic support compact exploration on Linux/X11,
macOS, Windows, Android and iOS. Use the same provider and model for both
roles. The default `auto` uses [measured models](docs/RUNBOOK.md#grounded-exploration)
on Linux/X11 and Android. To opt in on another
combination, set `HAINDY_CU_GROUNDED_EXPLORE=enabled` before starting a session.

Desktop supports clicks, scrolling inside a pane, short drags and
focus-checked navigation keys. Mobile supports taps and swipes, plus
contextual Back on Android. HAINDY checks a fresh screenshot
before input and inspects the result.
Other typing, uncertain targets and sensitive confirmations still use the
computer-use planner.
Set `HAINDY_CU_GROUNDED_EXPLORE=disabled` before opening a session to
restore separate planning. See [eligibility and rollout](docs/RUNBOOK.md#grounded-exploration).
Direct X11 commands are a separate option for `act`.

### Session variables

Store values your agent can reference across commands:

```bash
haindy session set USERNAME alice@example.com --session <ID>
haindy session set PASSWORD --value-file credentials.txt --secret --session <ID>
haindy session vars --session <ID>
```

## Run tests from requirements

HAINDY also includes a pipeline of specialized AI agents that can plan and execute tests autonomously from a requirements file.

```text
Requirements -> Scope Triage -> Test Planner -> Situational Agent -> Test Runner -> Report
```

```bash
haindy run --plan requirements.txt --context context.txt
haindy run --mobile --plan requirements.txt --context context.txt    # Android
haindy run --ios --plan requirements.txt --context context.txt       # iOS
```

This produces an HTML report with screenshots, pass/fail results, and a JSONL execution log.

## Configuration

### Credentials

```bash
haindy auth login openai        # stored in system keychain
haindy auth login openai-codex  # OAuth-based login
haindy auth login google
haindy auth login anthropic
haindy auth status              # verify
```

### Providers

HAINDY uses two providers independently: one for planning/analysis, one for computer-use actions.

```bash
haindy provider set openai                   # planning/analysis
haindy provider set-computer-use google      # computer-use
```

### Settings file

Create `~/.haindy/settings.json` for persistent non-secret configuration:

```json
{
  "model_defaults_version": 2,
  "agent": { "provider": "openai" },
  "computer_use": { "provider": "google" },
  "openai": { "model": "gpt-6.2-sol", "computer_use_model": "gpt-6.2-sol" },
  "openai-codex": { "model": "gpt-6.2-sol" },
  "google": { "model": "gemini-4-hydrogen", "computer_use_model": "gemini-4-hydrogen" },
  "anthropic": { "model": "claude-sonnet-5-5", "computer_use_model": "claude-sonnet-5-5" },
  "execution": {
    "automation_backend": "desktop",
    "actions_action_timeout_seconds": 600
  },
  "desktop": { "keyboard_layout": "auto" },
  "logging": { "level": "INFO" }
}
```

The same model IDs work for planning and computer use. OpenAI also accepts
`gpt-6.2-astra`, Anthropic accepts `claude-opus-5-5` and `claude-haiku-5-5`,
and Google accepts `gemini-4-neon` and `gemini-4-carbon`. Codex uses the
OpenAI planning models.

```bash
haindy provider set-model openai-codex gpt-6.2-astra
haindy provider set-model anthropic claude-opus-5-5 --computer-use
haindy provider set-model google gemini-4-neon
```

On upgrade, unversioned settings files that contain the former Anthropic
provider default (`claude-opus-5-5`) resolve to Sonnet. Use `provider set-model`
to select Opus again for either role. Environment and per-agent Opus overrides
remain explicit. For hand-written settings, `"model_defaults_version": 2`
preserves explicit Opus selections.

Environment variables override all other sources. Timeout settings use seconds. In `settings.json`, use `execution.actions_action_timeout_seconds`; the older `execution.actions_action_timeout_ms` key is only accepted as a legacy read-time alias. Linux desktop keyboard layout defaults to `auto`, which detects the active XKB layout and currently supports `us` and `es`; set `desktop.keyboard_layout` explicitly to override detection. See [`.env.example`](.env.example) for the full legacy env-var list.

#### Custom OpenAI endpoints

To point HAINDY at a proxy, gateway, or alternate OpenAI-compatible endpoint, set `openai.base_url` (or `HAINDY_OPENAI_BASE_URL`). It applies only to non-Computer-Use API-key calls and is ignored under `openai-codex` OAuth.

```json
{ "openai": { "base_url": "https://your-relay.example.com/v1" } }
```

**Compatibility:** HAINDY uses the OpenAI Responses API (`POST /v1/responses`), not Chat Completions. The endpoint must implement the Responses API. Known compatible options:

- OpenAI itself behind a transparent proxy or regional gateway (Cloudflare AI Gateway, Helicone, Portkey passthrough, internal corporate proxies).
- Azure OpenAI Service.
- vLLM started with `--enable-responses-api` (experimental, for self-hosted OSS models).
- [LiteLLM Proxy](https://github.com/BerriAI/litellm) — runs locally and translates Responses API to any Chat-Completions backend (Mistral, z.ai, Together, Groq, OpenRouter, Ollama, etc.). For Chat-Completions-only providers, this is the recommended bridge. When using LiteLLM as the bridge, set `litellm_settings: drop_params: true` so LiteLLM silently drops OpenAI-only fields (e.g. `reasoning_effort`) that the backend does not accept. Note that HAINDY's prompts are tuned for OpenAI's response style; reasoning models that emit analysis preambles may break HAINDY's structured-output parsing.

Chat-Completions-only providers will not work if pointed to directly.

A separate `openai.cu_base_url` (`HAINDY_OPENAI_CU_BASE_URL`) overrides the OpenAI Computer Use client's base URL. **Warning:** Computer Use additionally requires the GA `computer` tool on top of the Responses API. Almost no relay implements this. Only set it if your endpoint explicitly supports OpenAI Computer Use.

### Artifact storage

Runtime data artifacts default to `~/.haindy/data/projects/<project-id>/`, where `<project-id>` is derived from the resolved current working directory. This includes traces, model-call logs, screenshots, and replay/coordinate/planning caches. Tool-call session state stays separate under `~/.haindy/sessions/<session-id>/`.

Set `HAINDY_DATA_DIR` or `storage.data_dir` to use an exact custom data root without project scoping. Specific path overrides such as `HAINDY_MODEL_LOG_PATH`, `HAINDY_DESKTOP_SCREENSHOT_DIR`, and `storage.planning_cache_path` still win. If you copied old env vars that point at `data/...`, HAINDY will keep writing to `./data` until those overrides are removed.

## Platform prerequisites

| Platform | Requirements |
|----------|-------------|
| Linux/X11 | `ffmpeg`, `xdotool`, `xclip`, `/dev/uinput` access |
| macOS | Grant Accessibility + Screen Recording to your terminal (System Settings > Privacy & Security) |
| Windows | Python 3.11+, optional `adb`, long paths enabled, and run unelevated targets unless HAINDY is also elevated |
| Android | `adb` installed, device/emulator reachable |
| iOS (macOS) | `brew install facebook/fb/idb-companion` (1.6.2+ for Xcode 27), device paired |

`haindy doctor` checks all of these for you. See [docs/RUNBOOK.md](docs/RUNBOOK.md) for detailed setup.

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install -e ".[dev]"
```

```bash
ruff check .          # lint
ruff format --check . # format check
mypy haindy           # type check
pytest                # tests
```

## Architecture

| Directory | Purpose |
|-----------|---------|
| `haindy/tool_call_mode/` | Tool-call CLI, daemon, IPC, session state |
| `haindy/agents/computer_use/` | Multi-provider computer-use session orchestrator |
| `haindy/agents/` | Scope triage, test planner, situational, action, and test runner agents |
| `haindy/linux/` | Linux/X11 automation (uinput, xdotool, ffmpeg) |
| `haindy/macos/` | macOS automation (pynput, mss) |
| `haindy/windows/` | Windows automation (pynput, mss) |
| `haindy/mobile/` | Android (ADB) and iOS (idb) automation |
| `haindy/config/` | Settings, env vars, settings file loader |
| `haindy/orchestration/` | Multi-agent workflow coordination |
| `haindy/monitoring/` | JSONL logging, HTML report generation |

## Reporting issues

Both batch and tool-call modes emit a pre-filled GitHub issue URL with run
context (HAINDY version, platform, command, exit reason, truncated error).
Batch mode prints it at the end of a run; tool-call mode adds a `feedback_url`
field to the JSON envelope on failure. Set `HAINDY_NO_FEEDBACK_URL=1` to
suppress it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and how to submit changes.

## License

[MIT](LICENSE)
