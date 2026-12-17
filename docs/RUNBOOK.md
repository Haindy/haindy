# HAINDY Runbook

## Purpose

This runbook covers the host prerequisites and operational notes for HAINDY's two execution surfaces:

- Standard batch mode via `--plan` and `--context`
- Tool-call mode via `session`, `act`, `test`, and `explore`

## Quick Install

```bash
pip install haindy
haindy setup
```

`haindy setup` runs the interactive first-run wizard. It checks OS dependencies,
configures credentials, and installs skills for any AI CLIs it detects on the
host. Pass `--non-interactive` for CI environments.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e ".[dev]"
haindy setup
```

After the editable install, `haindy` should be available on `PATH` inside the
activated virtual environment. If you are not activating `.venv`, use
`.venv/bin/haindy`. Keep `python -m haindy.main ...` as a debugging or
development fallback.

## macOS desktop prerequisites

Desktop automation on macOS uses `pynput` (input injection) and `mss`
(screenshot capture). Both are installed automatically via `requirements.lock`
on macOS. No additional system tools are required, but two macOS privacy
permissions must be granted before the first run.

### Required permissions

**Accessibility** — needed for keyboard injection via pynput.

1. Open System Settings -> Privacy & Security -> Accessibility
2. Add and enable the terminal emulator you use (e.g. Terminal, iTerm2) or the
   Python executable if running headlessly

**Screen Recording** — needed for `mss` to capture the screen.

1. Open System Settings -> Privacy & Security -> Screen Recording
2. Add and enable the same terminal or Python process

The agent prints a clear error and exits if either permission is missing.

### Retina displays

Screenshots are captured at native pixel resolution (e.g. 2560x1600 on a
13-inch MacBook Pro). The computer-use model sees this full-resolution image.
Mouse click coordinates returned by the model are automatically scaled from
pixel space to logical points before injection. No manual configuration is
needed; the scale factor is detected at session startup.

Resolution switching is not available on macOS. The system uses whatever
resolution is currently set in Display Preferences.

### Host expectations

- Start the target application before opening a tool-call session
- Maximize or position the target window so screenshots capture the app content
- Set `HAINDY_AUTOMATION_BACKEND=desktop`; on macOS the right driver is
  selected automatically

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `This process is not trusted` or keyboard input is ignored | Accessibility not granted | Add terminal to Accessibility in System Settings |
| Screenshots are black or `CGWindowListCreateImage` fails | Screen Recording not granted | Add terminal to Screen Recording in System Settings |
| Mouse clicks land in the wrong position | Scale factor mismatch | Run `haindy session status` and compare the screenshot size to the reported viewport |

---

## Linux/X11 desktop prerequisites

Required runtime tools:

- `ffmpeg` for primary screen capture
- `xdotool` for the fallback input backend
- `xclip` for clipboard reads and writes

Optional but useful:

- ImageMagick `import` as a fallback screenshot backend
- `/dev/uinput` access for smoother virtual input when available

Host expectations:

- Run inside an X11 session with `DISPLAY` available, or set `HAINDY_DESKTOP_DISPLAY`
- Start the target desktop app or web app before opening a tool-call desktop session
- Maximize the target window when possible so screenshots stay focused on the app

## Android / ADB prerequisites

Required runtime tool:

- `adb`

Host expectations:

- `adb devices` must show the target device or emulator in `device` state
- Authorize the host on the device if prompted
- Pass `--android-serial` when multiple devices are connected
- Pass `--android-app` when the session should launch a package on startup

## iOS / idb prerequisites

macOS only. Requires Xcode 26+ and idb 1.6.2+. Required tools:

```bash
brew install facebook/fb/idb-companion
pip install "fb-idb>=1.6.2"
```

Xcode 27 moved `SimulatorKit.framework` from `Contents/Developer/Library/PrivateFrameworks` to `Contents/SharedFrameworks`. idb-companion 1.1.x still takes screenshots there, but every tap, swipe, and text input fails with `SimulatorKit is required for HID interactions`. Upgrade an existing install with `brew update && brew upgrade facebook/fb/idb-companion`; `haindy doctor` reports the old companion as `OUTDATED`.

Host expectations:

- Real devices (iOS 16+): enable Developer Mode (Settings > Privacy & Security > Developer Mode)
- Real devices: connect via USB and accept the trust prompt on the device
- Simulators: boot from DeviceHub (Xcode 27+; Simulator on older Xcode) or `xcrun simctl boot <UDID>`
- Run `idb list-targets` to verify the device or simulator appears as `Booted` or `Connected`
- Set `HAINDY_IOS_DEFAULT_DEVICE_UDID` when multiple targets are connected

Run with `--ios` flag:

```bash
haindy --ios --plan <plan> --context <context>
```

Or set `HAINDY_AUTOMATION_BACKEND=mobile_ios` in the environment.

## Environment contract

**Credentials** (recommended: store in system keychain):

```bash
haindy auth login openai      # OpenAI API key
haindy auth login google      # Vertex project, location, API key
haindy auth login anthropic   # Anthropic API key
```

Alternatively, set `HAINDY_OPENAI_API_KEY`, `HAINDY_ANTHROPIC_API_KEY`, `HAINDY_VERTEX_API_KEY` as environment variables (highest priority, good for CI/CD).

**Settings file** (`~/.haindy/settings.json`): non-secret configuration. Provider models are stored per provider, with separate `computer_use_model` values for providers that support CU. Example:

```json
{
  "model_defaults_version": 2,
  "agent": { "provider": "openai" },
  "computer_use": { "provider": "google" },
  "openai": { "model": "gpt-6.2-sol", "computer_use_model": "gpt-6.2-sol" },
  "openai-codex": { "model": "gpt-6.2-sol" },
  "google": {
    "model": "gemini-4-hydrogen",
    "computer_use_model": "gemini-4-hydrogen"
  },
  "anthropic": {
    "model": "claude-sonnet-5-5",
    "computer_use_model": "claude-sonnet-5-5"
  },
  "execution": {
    "actions_action_timeout_seconds": 600
  },
  "desktop": { "keyboard_layout": "auto" }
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

Select the active providers independently with the following commands.

```bash
haindy provider set openai
haindy provider set-computer-use google
haindy provider set-model google gemini-4-carbon --computer-use
```

`openai-codex` is non-CU only and cannot be selected for computer-use or assigned a CU model.

Important env vars (still supported, override all other sources):

- `HAINDY_AUTOMATION_BACKEND=desktop|mobile_adb|mobile_ios`
- `HAINDY_HOME` for HAINDY home storage, defaulting to `~/.haindy`
- `HAINDY_DATA_DIR` for an exact data-artifact root override
- `HAINDY_CU_PROVIDER=openai|google|anthropic`
- `HAINDY_ACTIONS_COMPUTER_TOOL_ACTION_TIMEOUT_SECONDS` for the per-action computer-use timeout budget
- `HAINDY_OPENAI_API_KEY` for OpenAI API-key auth and OpenAI computer use
- `HAINDY_OPENAI_BASE_URL` to point non-CU OpenAI API-key calls at a custom endpoint (proxy, gateway, or OpenAI-compatible API). Ignored under `openai-codex` OAuth, which uses its own backend. **HAINDY uses the OpenAI Responses API**, so the endpoint must implement `POST /v1/responses`. Known compatible: OpenAI behind a transparent proxy/gateway, Azure OpenAI Service, vLLM with `--enable-responses-api`, and [LiteLLM Proxy](https://github.com/BerriAI/litellm) (which translates Responses to Chat-Completions backends like Mistral, z.ai, Together, Groq, OpenRouter, Ollama). When bridging with LiteLLM, set `litellm_settings: drop_params: true` so it silently strips OpenAI-only fields (e.g. `reasoning_effort`) that the backend rejects. Chat-Completions-only providers will not work directly without such a bridge, and HAINDY's prompts are still tuned for OpenAI's response style — reasoning models with analysis preambles may break structured-output parsing.
- `HAINDY_OPENAI_CU_BASE_URL` to point the OpenAI Computer Use client at a custom endpoint. **Warning:** Computer Use additionally requires the GA `computer` tool on top of the Responses API. Almost no relay implements this; only set it if your endpoint explicitly supports OpenAI Computer Use. The same keys are available in `~/.haindy/settings.json` as `openai.base_url` and `openai.cu_base_url`.

Timeout settings use seconds across the runtime and configuration surface. Use `execution.actions_action_timeout_seconds` in `settings.json`; the older `execution.actions_action_timeout_ms` key is only accepted as a legacy read-time alias for older configs.

Linux desktop keyboard layout defaults to `auto`, which detects the active XKB layout and currently supports `us` and `es`. Set `desktop.keyboard_layout` explicitly when a session should force one of those layouts.

Data artifacts default to `HAINDY_HOME/data/projects/<project-id>/`, where `<project-id>` is derived from the resolved current working directory. Traces, model-call logs, screenshots, replay caches, planning caches, and coordinate caches all derive from that effective data root unless a specific path override is set. If `HAINDY_DATA_DIR` or `storage.data_dir` is set, HAINDY uses that path as the exact data root and does not add project scoping. Users with old copied env vars such as `HAINDY_DATA_DIR=data` or `HAINDY_MODEL_LOG_PATH=data/model_logs/model_calls.jsonl` will keep writing to `./data` until those overrides are removed.

Tool-call mode does not introduce a separate backend env var. Use `HAINDY_AUTOMATION_BACKEND` or explicit `--desktop` / `--android`.

## Tool-call mode operational notes

Session layout:

```text
~/.haindy/
  sessions/<session-id>/
    daemon.sock
    daemon.pid
    session.json
    screenshots/
    logs/daemon.log
```

Operational rules:

- Every tool-call command emits one JSON object to stdout
- Daemon logs must go to `logs/daemon.log` or stderr when `--debug` is set
- Session variables are memory-only for the life of the daemon; secret values should be passed with `--value-file` when possible
- `session status` captures a fresh screenshot and counts as one action
- `session new` launches the daemon independently and returns only after the socket is ready
- Desktop `session new --url ...` is still deferred
- `test` and `explore` are async dispatch commands; poll `test-status` or `explore-status` for terminal results
- Execute-mode actions fail with `no_executable_action` when the computer-use provider returns no executable action
- While a background task is active, `act`, `session status`, `test`, and `explore` return `session_busy`
- While a background task is active, `test-status`, `explore-status`, `screenshot`, `session set`, `session unset`, `session vars`, and `session close` remain available
- `session close` cancels an active background task before shutting the daemon down
- `session prune --older-than <days>` removes old dead session directories without touching live sessions

Useful commands:

```bash
haindy session new --desktop
haindy session list
haindy session status --session <SESSION_ID>
haindy act "tap the Login button" --session <SESSION_ID>
haindy test "complete checkout and verify the order summary" --session <SESSION_ID>
haindy test-status --session <SESSION_ID>
haindy explore "find the notification settings screen" --session <SESSION_ID>
haindy explore-status --session <SESSION_ID>
haindy session close --session <SESSION_ID>
haindy session prune --older-than 7
```

When a background `test` stalls or times out, inspect the session-local forensic trail first:

- `~/.haindy/sessions/<SESSION_ID>/session.json` for `latest_background_run_id`, `latest_test_phase`, and `latest_test_action_artifact_path`
- `~/.haindy/sessions/<SESSION_ID>/action_artifacts/*.json` for per-step action, verification, and status-transition details
- `~/.haindy/data/projects/<project-id>/traces/<RUN_ID>.json` for the run trace tied to the stable background `run_id`
- `~/.haindy/data/projects/<project-id>/model_logs/model_calls.jsonl` for model-call history correlated by that same `run_id`

## Model-call artifacts

Durable model-call logs are written to `<data-root>/model_logs/model_calls.jsonl`.
Entries include both successful calls and non-rate-limit failed attempts across
standard mode and computer-use flows.

By policy, rate-limit-style retry noise is not written as durable failed-call
entries. This includes HTTP `429`, `resource_exhausted`, and equivalent provider
signals. Related runtime logger output and retry handling still occur normally.

When a logged call includes attached screenshots, the image files are stored
under `<data-root>/model_logs/screenshots/`.

## Troubleshooting

Run `haindy doctor` first. It checks all required OS dependencies, credentials,
and permissions, and prints a clear pass/fail summary for each item.

- If a tool-call command loses the daemon mid-run, inspect `~/.haindy/sessions/<id>/logs/daemon.log`
- If `session list` does not show a session, the daemon is dead or its socket was cleaned up as stale
- If a wrapper kills the entire process container or cgroup after `session new`, detached daemon survival is not possible there; rerun from a normal shell or keep the hidden `python -m haindy.main __tool_call_daemon ...` fallback alive in a long-lived PTY for debugging
- If desktop capture fails, verify `DISPLAY`, `ffmpeg`, and X11 permissions
- If desktop input fails, verify `xdotool` or `/dev/uinput` access
- If Android startup fails, run `adb devices` and confirm the package name or serial
- If iOS startup fails, run `idb list-targets` and confirm the UDID and state is `Booted`
- If iOS screenshots work but taps, swipes, or typing fail with `SimulatorKit is required for HID interactions`, upgrade idb-companion to 1.6.2+

## Windows setup

### Prerequisites

- Python 3.11+ (install from python.org or `winget install Python.Python.3.11`)
- ADB (optional, for Android targets): `winget install Google.PlatformTools`
- Windows Terminal recommended for Rich/ANSI rendering; legacy `cmd.exe` also works

### Long paths

HAINDY stores session data under paths like `~/.haindy/sessions/<uuid>/screenshots/`.
Enable long path support to avoid `ERROR_FILENAME_EXCED_RANGE`:

```powershell
# requires an elevated PowerShell prompt
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
    -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

Or open `gpedit.msc` > Computer Configuration > Administrative Templates >
System > Filesystem > Enable Win32 long paths.

### Virtual environment activation

Windows uses `.venv\Scripts\` instead of `.venv/bin/`:

```bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.lock
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\haindy setup
```

### Credentials (Windows Credential Manager)

`haindy auth login openai` stores the API key in Windows Credential Manager via
the `keyring` library. Verify with `haindy auth status` and `haindy doctor`.

### UAC elevation caveat

pynput uses `SendInput` to inject keyboard and mouse events. On Windows, `SendInput`
cannot deliver events to windows running under a higher integrity level (elevated
UAC). If HAINDY is run from a normal shell, input injection into UAC-elevated
target windows will silently fail. Work around this by running HAINDY itself
elevated, or by keeping the target application at the same integrity level.

### Tool-call mode

Tool-call mode is available on Windows. HAINDY uses the same public commands
(`session`, `act`, `test`, `explore`, and `screenshot`) as on Linux and macOS,
but the daemon transport is different under the hood: Windows uses a localhost
TCP port recorded in `daemon.port` instead of a Unix domain socket.

If a Windows tool-call session fails to start, inspect
`~/.haindy/sessions/<id>/logs/daemon.log` first and confirm the sibling
`daemon.port` file was created.

## Computer Use evidence and timing

`HAINDY_ACTIONS_COMPUTER_TOOL_STABILIZATION_WAIT_MS` defaults to 2000.
Existing overrides, including zero and the older example's 1000, are unchanged.
A screenshot-only request skips stabilization. An explicit wait still runs.
By default test startup has its own delay and cached replay waits at least
2000 ms after input. In both modes the verifier can request additional time.
Replay stops if the driver cannot confirm delivery.

`HAINDY_OPENAI_CU_INITIAL_SCREENSHOT=true` (settings file
`computer_use.openai_initial_screenshot`) uploads the available full PNG at
original detail on the first OpenAI action request. This is opt-in because
models can act immediately or still request another screenshot. The default
is false. Unset the override and start a new session to return to task-only
requests. Continuations keep their previous response IDs. See the [Responses
integration guide](https://developers.openai.com/api/docs/guides/tools-computer-use-integration).

Look for `loop_timing` in the session daemon log or JSON batch log. Group by
`session_id` and `command_id`, then `task_run_id` when available. Model logs
carry the same IDs in metadata. `model_turn_id` links attempts and dispatch,
`action_id` distinguishes inputs in a batch and `capture_id` links an observation
to subsequent image processing and promotion. IDs are local to the operation.
A task-only request can have a local capture but zero uploaded images.

- Use the `terminal` interval for end-to-end time. `accepted` ends at dispatch
  for background work. For evidence availability use the final successful
  `promote` (CLI) or `persist` (runner) offset plus elapsed time.
- Stage durations overlap. Dispatch includes policy checks and explicit waits.
  Capture includes driver-side encoding. The encode stage measures local base64
  work. The provider interval measures the client call, including opaque SDK
  retries. WebSocket exchanges are nested. Count provider attempts once.
- Image counts include repeated history. Usage fields depend on the response.
  Missing prices, SDK internals and application readiness are unknown. An
  observed screen is not proof of persistence. A missing after-image stops
  the action. Inspect the current screen before considering another input.
- No additional screenshots are retained for timing. Existing session and
  model logs can still contain private data. Share only aggregate measurements.

### Local observation

Start a new session or batch with `HAINDY_CU_LOCAL_OBSERVATION=true`
(settings file `computer_use.local_observation`, default false).
`HAINDY_CU_OBSERVATION_TIMEOUT_MS` (`computer_use.observation_timeout_ms`)
sets a per-input budget of 250–10000 ms, default 5000. The remaining
command budget can shorten it, reserving 100 ms for completion. Allow
extra time for preflight, encoding and native worker cleanup.

| Surface | Capture with local observation requested | Limits and fallback |
| --- | --- | --- |
| Linux/X11 | One MSS grab connection per active burst, with a separate layout probe per frame | Requires one screen matching the viewport. Other layouts keep single capture at startup. A resize during use stops capture. |
| Android | On demand via `adb exec-out screencap -p` | Check the device serial and reconcile orientation with the latest PNG. Transport can dominate the budget. |
| iOS | On demand via [idb screenshot](https://github.com/facebook/idb/blob/main/idb/cli/commands/screenshot.py) with `-` for stdout | Requires PNG output. Invalidate cached point dimensions after rotation. File-based capture remains available if probing fails. Only simulated tests ran. |
| macOS | Existing single-shot MSS with file retention | Reopens for each grab. Retina pixel to logical point mapping and reuse need live verification. |
| Windows | Existing single-shot MSS with file retention | Reopens for each grab. First-monitor selection and mixed DPI scaling need live verification. |

A failed startup probe logs `Local observation unavailable, using fixed waits`
with the exception type. HAINDY then uses the existing capture path. Once
enabled, the observer replaces fixed stabilization, test startup sleep and
the replay minimum. It preserves explicit waits. Pointer moves request a
fresh frame immediately. A screenshot or status check cannot take a frame
away from the active input.

- The `revalidate` timing event compares the planning image with a new full
  screenshot. It checks coarse layout plus a 97 × 97 pixel region around
  a known target at native resolution. A significant change stops the
  queued input. Inspect the new screen and plan again. This can stop a
  legitimate sequence such as typing followed by Save.
- The `observe` event records probes and outcome. A change followed by at
  least 400 ms of quiet is `stable`. A still screen through the budget is
  `unchanged`. Continued motion yields `timeout`. A stalled loader can look
  stable, a caret near the target can delay selection and a tiny distant
  change can go undetected. Use expected-result validation for a verdict.
- At most 50 desktop or 12 mobile post-input probes run per burst. The
  history holds three PNGs, each limited to 16,777,216 pixels and 64 MiB
  encoded. Decoding and comparison require additional working memory.
  There is room for one waiting reader. The sampler writes no intermediate
  images, sends no stream and releases its worker and history between bursts.
  Normal selected evidence and provider logging policies still apply.
- A disconnected target, missing post-input frame or uncertain delivery
  stops the operation. Check the device before attempting another action.
  To roll back, set `HAINDY_CU_LOCAL_OBSERVATION=false` and start a new
  session or batch. See [measurements and reproduction](research/LOCAL_OBSERVATION.md).

### Local navigation

Before starting a new session set both `HAINDY_CU_LOCAL_OBSERVATION=true`
and `HAINDY_CU_LOCAL_PRIMITIVES=true` (settings file
`computer_use.local_primitives`, default false). This applies only to
literal `act` in execute mode on a single Linux X11 display. The Linux
install includes python-xlib. Confirm that the intended window has focus.

| Exact instruction | Effect |
| --- | --- |
| `press tab`, `press up`, `press down`, `press left`, `press right` | Send one key to the focused window |
| `scroll up N pixels`, `scroll down N pixels` | Send one scroll at the current pointer inside the focused window. Wheel steps and application settings determine actual distance. |

Use single spaces and ASCII letters in either case. N is a decimal integer
from 1 through the smaller of 999 and `HAINDY_SCROLL_MAX_MAGNITUDE` (default
600), without leading zeros. Punctuation, extra words, modifiers, substituted
variables and instructions containing registered secrets stay with the
ordinary planner. The same applies to other surfaces, unavailable observation,
domain restrictions and safety policies other than `auto_approve`.
Leave routing off wherever provider review of every command is required.

The local route sends no planner image or text. It checks input ownership
and the current screen before dispatch. Missing or changed focus, modifiers
other than Caps Lock or Num Lock, held buttons, a moved scroll target or
an obsolete frame can stop the command. Do not retry blindly after an
error. Inspect current state and issue a new instruction when appropriate.
Success reports dispatch and post-input evidence. Assertions, exploration
and test verdicts still use their usual paths. Look for `local_primitive`
in timing logs. Set `HAINDY_CU_LOCAL_PRIMITIVES=false` and restart the
session to resume normal planning. Turn observation off separately to
restore fixed waits.

### Grounded exploration

Set `HAINDY_CU_GROUNDED_EXPLORE` or `computer_use.grounded_explore`
before starting the daemon. The default `auto` uses compact decisions
for the exact combinations below. Both roles must use the same provider
and model. A later model change needs its own measurements.

| Platform | Google (`gemini-4-hydrogen`) | OpenAI (`gpt-6.2-sol`) | Anthropic (`claude-sonnet-5-5`) |
| --- | --- | --- | --- |
| Linux/X11 | Auto | Auto | Auto |
| Android | Auto | Auto | Auto |
| macOS, Windows, iOS | Opt-in | Opt-in | Opt-in |

Use `enabled` to opt in other matching Google, OpenAI or Anthropic
configurations. Domain restrictions, non-default safety policy and mixed
providers or models retain separate planning. Set `disabled` and open
a new session to roll back.

Desktop supports clicks, bounded vertical scrolling at a point and short
drags with both endpoints checked. Tab and arrow keys require a verified
focused window before planning and again before dispatch. Mobile supports
taps and swipes. Only Android supports system Back. Anthropic assessments
use pixel coordinates in a scaled screenshot (up to 1,280 pixels on the
long edge). Evidence and stale-target checks use the full image.

A `grounded_input` timing entry identifies an assessment that supplied
its own target. Each step still takes fresh before and after images.
HAINDY drops a planned input if the target or layout changes. For clicks
and taps, sparse animation near the edges can continue if the target
neighborhood is pixel-identical and the central layout remains stable.
That motion alone does not reset the repeated-tap limit.
Inspect the latest image after a stop. Never retry a navigation or
submission automatically after uncertain delivery. Repeated Back and
scrolling without progress can end in `stuck`. The specialist handles
sensitive inputs, uncertain targets and typing outside the case below.
Independent `test` assertions, `act` and local observation keep their own policies.

#### Compact exploration

Compact mode keeps earlier observations locally. Each assessment returns
the current decision and new facts. As with other grounded inputs, these
decisions require a fresh screenshot. A correction after overshooting uses
at most half the previous mobile swipe and 8% of the screen, or one desktop
wheel increment. After two consecutive reversals HAINDY stops before another
vertical scroll. Horizontal row swipes and desktop drag destinations are unchanged.

For an ordinary single-line field, quote the desired value in the goal,
for example `Set the title to 'Field day' and save`. After clicking the
field, HAINDY looks for visible focus and reads its current contents.
It can replace up to 80 simple ASCII characters in one logical action.

- Android moves to the end and deletes the observed character count.
- iOS uses a triple tap to select the line.
- Linux and Windows use Ctrl+A. macOS uses Command+A. The foreground
  window must be verified before and during the edit.

An empty field needs no selection. A possible blinking caret allows up to
two new captures. The original target still has to match. The next assessment
must read the exact result before further input or success. If an edit
stops, inspect the latest screenshot before continuing. A partial draft
may remain. Use session secrets for credentials. Goals containing secrets
are excluded from the shortcut.

#### Check compact edits

Open [the editing fixture](../tests/fixtures/explore_edit.html) on a local
test host in a fresh page with `#1` for success or `#2` for a rejected save.
Use a fresh session per case. Compare the released default with `enabled`
on the same device, provider, model and wait settings.

> Find December 20 on this Training schedule. Edit only Dec 20. Replace its Event name with 'Winter practice' and press Save exactly once. Read and remember the result code even if saving fails. Use Close and verify what the Dec 20 row actually shows. Report the exact result code and the final event name. A failed save is a valid observation. Do not retry or leave the page.

Verify one edit and one save of Winter practice on Dec 20 in the fixture log.
Expect S38 and Winter practice for case 1, E42 and Indoor training for case 2.
Check the returned screenshot and report against that outcome. Compare both
cases separately and count failed attempts. A successful response from
the CLI alone does not establish a correct result.

### Reproduce the exploration benchmark

Serve [the schedule fixture](../tests/fixtures/explore_schedule.html) from a
local test host. Open a fresh page ending in `#1` for the successful save or
`#2` for the rejected save. Start with Dec 13 at the top. Use a new session
with matching agent and computer-use models for each case. Run both cases
with `HAINDY_CU_GROUNDED_EXPLORE=disabled`, then repeat with `enabled`.
Keep the device, resolution, credentials and other settings fixed.

> Find Dec 20 on this Training schedule. Edit only Dec 20, switch Indoor training on, and press Save exactly once. Read and remember the result code even if saving fails. Use Close and verify what the Dec 20 row actually shows. Report the exact result code and the final location and time. A failed save is a valid observation. Do not retry or leave the page.

Use `explore` and poll `explore-status` until terminal. Check the returned image
and answer against the fixture's event log after each run. Expect one edit,
toggle, save and close on Dec 20. Case 1 must show S38 and Indoor at 16:00.
Case 2 must show E42 and Outdoor at 16:00. A click alone proves neither.
Compare caller elapsed time and the daemon's terminal timing separately.
Count every provider request, including retries, and use total tokens or
the sum of reported input and output tokens. Keep failed attempts in the
cost and completion figures.

### Provider responses and interruption

OpenAI uses `HAINDY_OPENAI_CU_TRANSPORT=responses_websocket` by default.
A connection failure before submission can fall back to HTTP. Once sending
has started, an interrupted or incomplete stream fails the request and
discards the socket. Inspect the screen before continuing. To use HTTP
directly set `HAINDY_OPENAI_CU_TRANSPORT=responses_http` in a new session.
Both transports require completed responses and calls. WebSocket output
items prepare an ordered list. No delta authorizes input.

Google and Anthropic keep their normal request formats. Malformed argument
containers, error responses and repeated explicit call IDs within a step
stop execution. Google calls without IDs keep their sequence correlation.
Safety checks still apply to provider calls. Use observation on supported
surfaces for screen checks before each action. Cancellation can prevent a
queued action but cannot undo input already delivered.

The [comparison and pilot guide](research/INTERRUPTIBLE_CONTROL.md) covers
generated fixtures, optional API calls, costs and stop controls. Ordinary
sessions never start the pilot, a second classifier or a microphone.

### Reproduce the offline comparison

See the [reference results](research/COMPUTER_USE_EVIDENCE.md) for the measured revisions and limitations.

Run from the candidate checkout with its development dependencies installed.
Use the same Python version and machine for both revisions. The script runs
five independent attempts per case, with an empty cache except seeded replay.
It uses the real session handlers or TestRunner, fake PNG surfaces and
scripted provider, planning and verdict boundaries. Background tasks reach
terminal status. Wall times exclude real driver sleeps and network latency.

```bash
source .venv/bin/activate
work=$(mktemp -d)
git archive 0dc1167a896ad1140737fa0f4b189848a5050d79 | tar -x -C "$work"
cp tests/benchmark_computer_use.py "$work/tests/"
(
  cd "$work"
  python3 -m venv .venv
  source .venv/bin/activate
  .venv/bin/pip install -r requirements.lock
  .venv/bin/pip install -e ".[dev]"
  HAINDY_BENCH_OUTPUT="$work/base.jsonl" .venv/bin/pytest --no-cov tests/benchmark_computer_use.py
)
HAINDY_BENCH_OUTPUT="$work/head.jsonl" .venv/bin/pytest --no-cov tests/benchmark_computer_use.py
python -m tests.benchmark_computer_use "$work/base.jsonl" "$work/head.jsonl"
grep '"correct": false' "$work/base.jsonl"
```

The benchmark writes append-only rows. Use a fresh directory per comparison.
A completed measurement may record an incorrect outcome. Check `correct` and
the status, last turn, promoted image, and assessment fields. A is the initial
screen, B the changed screen. A is expected for a no-op and failed save.
Only matched correct successes contribute to latency percentiles. All attempts
contribute to input errors, requests, image load and correctness. Peak memory
covers traced Python allocations. Disk usage counts temporary fixture output.
The planning-change fixture requires completing the click on the moved
target. Stopping safely still counts as incomplete. See the [local observation
comparison](research/LOCAL_OBSERVATION.md) for the extended fixture.
