# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.11.1] - 2026-12-17

### Changed

- `explore` keeps earlier observations locally and asks the model for the next action and new facts. This reduces the time spent rewriting the plan.
- When a scroll passes the target, `explore` uses a shorter swipe or a single wheel increment to correct it. After two consecutive reversals it stops scrolling to avoid a loop.
- Quote the desired value in the goal to let `explore` replace simple text in a focused single-line field in one action. It checks the full value on screen before continuing and stops if the edit cannot be verified.
- These improvements run automatically on Android and Linux/X11 for [benchmarked Google, OpenAI and Anthropic models](docs/RUNBOOK.md#grounded-exploration) when both roles match. On macOS, Windows, iOS or other matching models, set `HAINDY_CU_GROUNDED_EXPLORE=enabled` before starting a session to opt in.

## [0.11.0] - 2026-12-17

### Added

- Desktop `explore` can now scroll within a pane, perform short drags and use Tab or the arrow keys while assessing the screen. HAINDY verifies both drag endpoints and checks keyboard focus before sending a key.

### Changed

- `explore` now combines screen assessment and input selection by default for matching Google, OpenAI and Anthropic models on Android and matching Google and Anthropic models on Linux/X11. See the [model and platform table](docs/RUNBOOK.md#grounded-exploration) for eligibility and opt-in settings.
- Anthropic uses pixel coordinates from the image it receives. HAINDY converts them to device coordinates and checks the full screenshot before dispatch.

### Fixed

- A thin animated border could cause `explore` to cancel every tap on a stationary button and report `stuck`. Clicks can now proceed through sparse edge animation when the target pixels and central layout remain stable. Border motion alone does not count as progress.

## [0.10.1] - 2026-12-16

### Changed

- Android `explore` can choose a tap, swipe or contextual Back while assessing the screen. This saves a separate targeting request on eligible steps when both providers use the default Google model. Typing and uncertain actions still use the computer-use planner.
- Grounded exploration checks the screen again before input, bounds repeated navigation and uses shorter vertical swipes with a controlled duration. Replay preserves that duration.

### Configuration

- Set `HAINDY_CU_GROUNDED_EXPLORE=disabled` and start a new session to restore separate planning. The default is `auto`. Other matching providers and supported surfaces can opt in with `enabled`. See the [runbook](docs/RUNBOOK.md#grounded-exploration).

## [0.10.0] - 2026-12-16

### Added

- Set `HAINDY_CU_LOCAL_OBSERVATION=true` to check the screen before input and wait for visible changes to settle on a single Linux X11 display, Android or compatible iOS targets. A changed target can stop a queued action. Fixed waits remain the default.
- On X11, also set `HAINDY_CU_LOCAL_PRIMITIVES=true` to run exact navigation instructions such as `press tab` and `scroll down 120 pixels` without a planner request. HAINDY checks focus and still returns post-action evidence.
- Set `HAINDY_OPENAI_CU_INITIAL_SCREENSHOT=true` to include an available full screenshot in the first OpenAI computer-use request. This can save a round trip at the cost of an extra image upload.
- Session and batch logs now include timing for capture, provider calls, input dispatch and evidence delivery.

### Changed

- Screenshot requests skip the stabilization delay. The example configuration now matches the existing 2,000 ms default for other actions. Existing overrides still apply.
- OpenAI computer use now sends each WebSocket request once and checks completed calls against the final response. If the stream breaks after submission, HAINDY stops without resending the request over HTTP.

### Fixed

- `act` and `explore` use the full screen captured after the last input, including when a provider first requested a screenshot. If capture fails, HAINDY reports the executed inputs and returns no screenshot instead of reusing an earlier image.
- Incomplete responses and repeated provider call IDs stop the affected batch before input. Cancelling a Linux drag or key press releases held inputs.

## [0.9.0] - 2026-12-10

### Changed

- Planning and computer use now default to GPT-6.2 Sol, Claude Sonnet 5.5 and Gemini 4 Hydrogen. Codex planning also defaults to Sol. Select GPT-6.2 Astra, Claude Opus or Haiku 5.5, or Gemini 4 Neon or Carbon with `haindy provider set-model`.
- Existing default settings migrate on upgrade. To keep using Opus 5.5 from an older settings file, select it again for planning or computer use. Opus overrides in environment variables or per-agent settings take priority.
- Updated the provider SDKs, model-specific request parameters and Gemini 4 browser, desktop and mobile tool declarations.

### Fixed

- Per-agent model settings in JSON now survive environment loading. OpenAI computer-use overrides are preserved when another computer-use provider is active.

## [0.8.1] - 2026-09-29

### Changed

- Raised the macOS `fb-idb` requirement to `>=1.6.2` for Xcode 27 simulator support. Xcode 27 moved SimulatorKit, so idb-companion 1.1.x can still take screenshots but every tap, swipe, text input, and button press fails; upgrade with `brew upgrade facebook/fb/idb-companion`.

### Fixed

- `haindy doctor` reports an idb-companion 1.1.x install as OUTDATED on Xcode 27 instead of OK.
- `haindy doctor` now lists iOS as a ready automation backend when idb-companion and the fb-idb package are both OK, so an iOS-only setup passes the required backend check.
- iOS app launches pass the target UDID through `IDB_UDID`, fixing "multiple companions to run against" failures when more than one idb companion is registered.
- Launching an iOS app that is already running now brings it to the foreground instead of failing, for tool-call sessions started with an iOS app and for situational setup with a bundle ID.

## [0.8.0] - 2026-09-24

### Changed

- Updated the default production models to OpenAI `gpt-6-sol`, Google `gemini-3.8-flash`, and Anthropic `claude-opus-5-5` for both planning and supported Computer Use paths, with saved `gpt-5.6-sol`, `gemini-3.7-flash`, and `claude-opus-5` settings migrated automatically.
- Moved Anthropic Computer Use to the GA `computer_toolset_20260801` toolset, which Claude Opus 5.5 requires: requests use the standard Messages API with no beta header, member calls run as ordered batches that stop at the first failure, every result echoes `toolset_name`, and the `zoom` and `cursor_position` members are withheld because the automation drivers cannot serve them. Anthropic Computer Use now needs a model that supports the toolset.

### Removed

- Removed the `HAINDY_ANTHROPIC_CU_BETA` setting (`computer_use.anthropic_beta`); the computer toolset needs no beta header.

### Fixed

- Anthropic Computer Use `wait` durations are now read as seconds, and `key` actions honor the `repeat` count.
- Updated OpenAI cost estimation to GPT-6 Sol pricing.
- Stopped the log sanitizer from masking versioned provider tool types such as `computer_toolset_20260801` as generic API keys.

## [0.7.0] - 2026-08-19

### Added

- Added GPT-5.6 `max` reasoning effort support and direct runtime declarations for Haindy's HTTP and WebSocket clients.

### Changed

- Updated the default production models to OpenAI `gpt-5.6-sol`, Google `gemini-3.7-flash`, and Anthropic `claude-opus-5` for both planning and supported Computer Use paths.
- Updated provider SDKs to `openai>=3.3.0`, `google-genai>=2.18.1`, and `anthropic>=0.123.0`, refreshed runtime and development dependencies, and regenerated the cross-platform lockfile.
- Consolidated formatting and import sorting on Ruff by removing the unused Black and isort development configuration.

### Fixed

- Migrated saved defaults from every prior released model generation, including Google planning and Computer Use settings.
- Omitted unsupported sampling parameters for Gemini 3.6+ and Claude Opus 5, and updated GPT-5.6 Sol cost estimation.
- Updated Gemini Computer Use action normalization for the current 3.7 action schema, including mouse, keyboard, scroll, wait, screenshot, and mobile actions.
- Bounded OpenAI Computer Use WebSocket handshakes so stalled connections fall back promptly to the Responses HTTP transport instead of locking a session for the full request timeout.
- Excluded provider credentials from settings representations and isolated the test suite from real user settings and keychain values.
- Replaced stale OpenAI Computer Use preview guidance with the GA `computer` tool contract and refreshed version, platform, and setup documentation.

## [0.6.1] - 2026-05-20

### Changed

- Updated default OpenAI models to `gpt-5.5` and Anthropic models to `claude-opus-4-7`, with migration support for previous default model names in existing settings.
- Refreshed provider and development dependencies, including `openai>=2.36.0`, `google-genai>=2.0.1`, `anthropic>=0.100.0`, and `mypy==2.0.0`.

### Fixed

- Google Computer Use now extracts function calls and assistant text from the current Interactions API `steps[]` response schema, restoring execution for `click_at` and related tool calls returned by Gemini.
- Execute-mode Computer Use actions now fail with `no_executable_action` when the provider returns no executable action, instead of reporting a successful no-op.

## [0.6.0] - 2026-05-08

### Added

- `HAINDY_OPENAI_BASE_URL` (settings: `openai.base_url`) overrides the base URL for non-Computer-Use OpenAI API-key calls so HAINDY can target proxies, gateways, or OpenAI-compatible endpoints that implement the OpenAI Responses API. Ignored under `openai-codex` OAuth, which keeps its dedicated backend.
- `HAINDY_OPENAI_CU_BASE_URL` (settings: `openai.cu_base_url`) overrides the base URL for the OpenAI Computer Use client. The Action Agent emits a one-time runtime warning when this override is set, since Computer Use additionally requires the `computer_use_preview` tool that almost no OpenAI-compatible relay implements.
- README, RUNBOOK, `.env.example`, and the `haindy-setup` skill document the Responses API requirement and recommend [LiteLLM Proxy](https://github.com/BerriAI/litellm) as the bridge to Chat-Completions-only providers (Mistral, z.ai, Together, Groq, OpenRouter, Ollama, etc.), including the `litellm_settings: drop_params: true` flag and the caveat that HAINDY's prompts are tuned for OpenAI's response style.

## [0.5.0] - 2026-05-01

### Added

- Repo-local `haindy-self-regression` skill for manually exercising HAINDY through its own public commands across configured providers and available desktop/mobile surfaces before release-facing provider/runtime changes
- Regression coverage that keeps the self-regression skill local-only and verifies its HAINDY-only boundaries, provider order, cleanup, and reporting requirements

### Changed

- Refreshed the provider-focused lockfile set to `openai==2.33.0`, `google-genai==1.74.0`, `anthropic==0.97.0`, `pydantic==2.13.3`, and `websockets==16.0`

## [0.4.2] - 2026-04-23

### Added

- Regression coverage for the repo-local `haindy-test-forensics` artifact locator helper across configured data roots, reports directories, and tool-call session lookups

### Fixed

- Repo-local `haindy-test-forensics` guidance now covers tool-call sessions and distinguishes durable run artifacts from session-local evidence
- The repo-local forensics helper now resolves effective `HAINDY_HOME`, `data_dir`, and `reports_dir` settings instead of assuming legacy repo-local artifact paths

## [0.4.1] - 2026-04-21

### Added

- Repo-local `haindy-release` Codex skill documenting HAINDY release prep, validation, publish steps, and version guardrails

### Fixed

- `haindy version` now reports the installed package version from package metadata instead of a stale hardcoded string
- Regression coverage for CLI version reporting so future releases do not silently drift from package metadata

## [0.4.0] - 2026-04-21

### Added

- Windows desktop automation via `haindy/windows/` using `pynput` for input and `mss` for screen capture
- Windows tool-call mode support using a detached daemon plus TCP loopback transport instead of Unix domain sockets
- Windows-specific runtime settings, screenshot and coordinate-cache paths, doctor checks, and RUNBOOK coverage
- New Windows driver test coverage in `tests/test_windows_driver.py`

### Changed

- Split desktop host implementations into explicit `haindy/linux/`, `haindy/macos/`, and `haindy/windows/` modules
- Moved shared driver logic into `haindy/core/` so desktop-platform behavior is clearer and easier to extend
- Updated desktop environment detection, OpenAI computer-use environment mapping, and host-specific system prompts for Windows
- Expanded packaging metadata and dependency markers so Windows installs receive the correct desktop dependencies

### Fixed

- Setup wizard execution inside an already-running asyncio event loop
- Windows process liveness checks for tool-call daemon management
- Windows console-script detection in smoke tests when `pip` installs `haindy.exe`

## [0.1.0] - 2026-03-26

Initial public release.

### Added

- **Tool-call mode**: JSON CLI for coding agents to drive computer-use sessions interactively (`session`, `act`, `test`, `screenshot` commands)
- **Batch mode**: autonomous test planning and execution from requirements files (`haindy run`)
- **Multi-provider computer use**: OpenAI, Google Gemini, and Anthropic Claude as interchangeable computer-use backends
- **Cross-platform automation**: Linux/X11 (uinput), macOS (pynput + mss), Android (ADB), iOS (idb)
- **Agent pipeline**: scope triage, test planner, situational agent, action agent, test runner
- **Setup wizard**: `haindy setup` for interactive first-run configuration, `haindy doctor` for environment verification
- **Credential management**: system keychain storage via `haindy auth`, with encrypted file fallback
- **Provider management**: `haindy provider set` and `haindy provider set-computer-use` for switching AI providers
- **Settings file**: `~/.haindy/settings.json` for persistent non-secret configuration
- **Bundled skills**: auto-installed for Claude Code, Codex CLI, and OpenCode during setup
- **Caching**: plan cache, situational cache, and execution replay cache
- **Reporting**: HTML test reports with screenshots, JSONL execution logs, model call tracing
