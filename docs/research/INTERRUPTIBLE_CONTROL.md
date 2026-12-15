# Interruptible control measurements

**Recommendation** — Adopt the single Responses WebSocket request format
and complete-response checks. Keep local observation and literal X11
navigation opt-in. Defer a second model, automatic context sharing across
commands, and production Realtime or voice control. The overall 2× median
target remains **unmeasured**. The exact navigation benchmark clears it on a generated panel. The fixed suite uses simulated waits and provider responses.

## What was exercised

| Surface | Google | OpenAI | Anthropic | Local route |
| --- | --- | --- | --- | --- |
| Linux X11 | CLI pass | CLI pass | CLI pass | Dedicated X11 display, seven direct inputs |
| Android | CLI pass | CLI pass | CLI pass | Disabled |
| iOS | Unavailable | Unavailable | Unavailable | Disabled |
| macOS and Windows | Untested | Untested | Untested | Disabled |
| Generated fixtures | Scripted | Scripted and live API | Scripted | Key and scroll fixtures |

The installed development build passed same-session exploration, action,
status and normal close for each live CLI cell above with both flags off.
These were smoke checks during development, before final malformed-call
and cancellation tests. The desktop viewports were 1280 × 1024 for Google
and 1920 × 1080 for the others. Android used 1200 × 2640. The host lacked
the macOS-only idb tooling. No provider comparison uses these different
viewports. All six sessions closed normally. No pilot ran on a user device.

A separate 800 × 600 Xvfb check used the Linux controller, MSS, xdotool
and a focused X11 window changing color on each event. The planner was
disabled for this check. Tab, four arrow keys and both 120-pixel scroll
directions each delivered one expected event and the corresponding full
image in 501–669 ms. Holding Shift blocked the next Tab. This covers the
xdotool path. Native uinput release on cancellation has simulated tests.

## Fixed suite

The original baseline is `0dc1167a896ad1140737fa0f4b189848a5050d79`.
The second delivery is `7e61c132150d6c36441b4e5f284bf5566ce3e3c7`.
The candidate is `3ffa4b343f3f3c5df52bcb4c48ec059be13e0f3c`.
All five configurations used the same 21 cases, five fresh attempts each,
Linux, Python 3.11.15 and a 1024 × 768 synthetic desktop. The harness
extends the [previous suite](LOCAL_OBSERVATION.md) with Tab and scroll
down. Provider transcripts, time and device edges are controlled. Handlers,
evidence selection, background completion and runner paths execute locally.

Correct counts include expected failures, cancellation and disconnect.
Success counts require a correct outcome and a successful terminal status.
Timing cells show median / nearest-rank p95 milliseconds on the same 60
successes in all five configurations, paired by repeat, case, mode and
provider. The first input is measured at the driver. Timings exclude
requested sleeps. Local CPU and scheduler noise affect these short samples.

| Configuration | Correct / 105 | Success / 105 | Wrong / duplicate inputs | First input | Evidence | Terminal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original fixed | 80 | 65 | 5 / 0 | 11.7 / 31.9 | 14.8 / 53.1 | 15.2 / 53.5 |
| Second fixed | 95 | 75 | 5 / 0 | 14.3 / 33.9 | 17.5 / 57.0 | 17.9 / 57.4 |
| Second observed | 95 | 75 | 0 / 0 | 13.9 / 39.0 | 36.5 / 83.0 | 37.4 / 83.7 |
| Candidate fixed | 95 | 75 | 5 / 0 | 15.9 / 36.2 | 19.1 / 58.8 | 19.6 / 59.5 |
| Candidate observed and routed | 95 | 75 | 0 / 0 | 13.0 / 33.8 | 35.1 / 71.3 | 37.0 / 72.1 |

| All attempts | Captures | CU requests | Validations | Requested wait (s) | CPU (s) | Peak Python MB | Output MB | Cold / warm replay medians (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original fixed | 355 | 135 | 35 | 300 | 2.37 | 14.71 | 2.061 | 28.9 / 6.0 |
| Second fixed | 265 | 135 | 35 | 270 | 2.50 | 14.73 | 2.054 | 31.4 / 7.4 |
| Second observed | 970 | 135 | 40 | 119.75 | 3.87 | 14.50 | 2.075 | 44.6 / 19.6 |
| Candidate fixed | 265 | 135 | 35 | 270 | 2.65 | 14.73 | 2.057 | 32.2 / 7.6 |
| Candidate observed and routed | 970 | 125 | 40 | 119.75 | 3.51 | 14.50 | 2.052 | 43.2 / 18.8 |

Every configuration sent 55 scripted images totaling 221,190 bytes.
The two literal commands already had zero uploaded images in these
transcripts. They saved ten requests and no captures versus observation
alone. Tab terminal time went from 30.3 / 31.5 to 19.6 / 32.9 ms and
scroll from 30.2 / 33.7 to 19.5 / 20.0 ms. Both missed 2× on local
processing alone. Cold replay required ten calls over five runs and
seeded replay required zero. Tokens, billed cost per success and
network retries are unknown for scripted providers. Observation takes
more CPU and captures. There is no idle capture loop.

- The original missed five each for screenshot then click in both
  `act` and `explore`, capture failure, late load and a moving target.
  Both newer fixed runs retained the five early images and five wrong
  clicks on the moved target. The legacy delay has no preflight guard.
- Both observed runs caught the delayed change and avoided stale input.
  Each stopped five times on the moving target and five times between
  typing and Save when the entire layout changed. Those tasks still need
  a fresh plan. Routing preserved the observed completion rate. No settling timeouts occurred.
- Each current configuration correctly handled five cancellations, five
  disconnects, five missing after-images and five failed saves. There
  were no duplicate inputs or false save verdicts. A stable screen alone
  never grants acceptance. See the [runbook](../RUNBOOK.md#local-navigation)
  for fallback and the limits of screen comparison.

## Live OpenAI calls on generated images

All model benchmarks below used generated content. Elapsed times include
network time. Samples are small and cache state was provider-controlled.
Prices are estimates using [standard rates](https://developers.openai.com/api/docs/pricing)
per million tokens. Sol input, cached input, 30-minute writes and output
cost $2, $0.10, $2.50 and $10 respectively. Luna used $0.10 input and
$0.50 output. Estimates include all attempts with usage available. Invoices
and opaque retries were unavailable.

### Direct navigation

The real `act` handler ran `press tab` in a fresh session on the same
600 × 240 three-tile in-memory panel. One attempt of each mode ran per
round, in fixed order. The model was `gpt-6.2-sol` over Responses WebSocket
with initial upload off, no SDK retries and a 45-second deadline. A success
required exactly one Tab and a returned PNG matching the changed panel.
Times run through evidence availability at handler return. Costs use
uncached rates because this trace lacks the cache breakdown.

| Candidate mode | Correct | First input ms | Terminal ms | Captures / calls / image bytes | Input / output tokens | USD / success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 5/5 | 3562 / 4562 | 5671 / 6652 | 15 / 10 / 36,635 | 10,493 / 204 | 0.004605 |
| Observed | 5/5 | 3726 / 4390 | 4313 / 4986 | 40 / 10 / 36,635 | 10,485 / 195 | 0.004584 |
| Observed and routed | 5/5 | 20 / 20 | 544 / 558 | 35 / 0 / 0 | 0 / 0 | 0 |

All 15 passed without timeout. First-round terminal times were 6652,
4673 and 532 ms. Subsequent four medians were 5595, 4131 and 549 ms.
Observation alone missed 2×. Direct execution met it for this command
(10.4× versus fixed and 7.9× versus observation). A separate development
run also passed 15/15 with medians of 5682, 4268 and 450 ms. The panel
has deterministic focus and nearly free capture. Demand, live device
latency, app readiness and task mix remain unknown.

### Transport

[Computer Use](https://developers.openai.com/api/docs/guides/tools-computer-use-integration)
groups actions under a call ID. The [Responses WebSocket protocol](https://developers.openai.com/api/docs/guides/websocket-mode)
supports a flat creation event and continuation by response ID. Send that
event once. While reading, stage the ordered completed calls. Verify the
response ID, final status and staged calls before execution. Preserve IDs
for screenshots and confirmations. Do not retry an uncertain submission.

The same transport probe ran on the second delivery and the candidate
transport during development, with four Tab trials per mode, a
640 × 400 image and Sol. No driver input was sent. The first request
used a new client and subsequent requests reused it. Context mode also
continued the same response chain. Times end when one complete requested
keypress is available. Warm p95 here is the maximum of three samples.

| Revision and mode | Correct | Cold ms | Warm median / p95 ms | Logical calls | Input / output tokens | USD / success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Second HTTP | 4/4 | 5784 | 4128 / 4193 | 8 | 10,508 / 156 | 0.001069 |
| Candidate HTTP | 4/4 | 4808 | 4128 / 4462 | 8 | 10,512 / 161 | 0.001084 |
| Second socket | 4/4 | 5638 | 5075 / 5114 | 8 | 10,514 / 163 | 0.001292 |
| Candidate socket | 4/4 | 4148 | 3515 / 3875 | 8 | 10,509 / 157 | 0.000869 |
| Second socket with context | 4/4 | 5946 | 2505 / 2731 | 5 | 8357 / 118 | 0.001188 |
| Candidate socket with context | 4/4 | 3612 | 1800 / 1928 | 5 | 8333 / 111 | 0.000964 |

The initial single-response probe produced Tab **0 times in 12 attempts
on each revision**. The model requested screenshots. Those attempts cost
an estimated $0.00609 and $0.00346 in total with no success denominator.
The completed probe honored the screenshot requests. HTTP and plain socket
each sent 66,320 image bytes, context sent 41,450. Logical calls exclude
the old transport's extra envelope attempts. No completion probe timed out.
Warm socket latency improved about 31%, below 2×. Keep existing step-scoped
reuse. Context reduced calls here but carrying state across independent
commands risks stale targets and did not lower estimated cost versus the
candidate socket. Defer broader reuse and execution from partial output.

### Bounded visibility question

The six 640 × 400 cases included a saved template, a closed window,
a shifted dialog, a different dialog, a page label and a covered title.
The last case requires an uncertain answer. Both live models answered
every case independently with a typed enum. The routing estimates below
select measured calls in order on the same image, including a handoff for
uncertainty. They describe sequential decision time only. No path is
allowed to dispatch an input or award a final pass.

| Strategy | Correct labels / 6 | Abstentions | Median / p95 ms | Calls / bytes | Input / output tokens | USD / correct label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact PNG lookup | 3 | 4 | <1 / <1 | 0 / 0 | 0 / 0 | 0 |
| gpt-6-luna | 6 | 1 | 1674 / 2773 | 6 / 38,979 | 1614 / 414 | 0.000061 |
| gpt-6.2-sol | 6 | 1 | 1685 / 3106 | 6 / 38,979 | 1674 / 76 | 0.000685 |
| Luna then Sol on uncertainty | 6 | 1 | 1772 / 5640 | 7 / 43,768 | 1893 / 427 | 0.000176 |
| Templates then Luna then Sol | 6 | 1 | 730 / 5640 | 5 / 32,568 | 1355 / 380 | 0.000163 |

Lookup recognized only two known screens. Its third correct label was the
required abstention. The small model saved tokens in the prompt but used
more output and missed 2× on latency. Handing off the obscured case added
a request without resolving it. The template cascade cleared 2× on the
estimated median for this deliberately repeated set and worsened p95.
Keep the experiment outside the product. Uncertainty remains with the
existing judge. No new classifier call is enabled.

### Interruptible Realtime pilot

The [Realtime conversation guide](https://developers.openai.com/api/docs/guides/realtime-conversations)
and [WebSocket guide](https://developers.openai.com/api/docs/guides/realtime-websocket)
describe multimodal conversation items and function calls. The pilot opens
one public `gpt-realtime-2.1-mini` socket per intent. It sends a generated
PNG, monotonic timestamp and typed command or synthetic audio. It waits
for accepted inputs and one completed matching `navigate` call, checks
the active command and connection, and uses the same primitive executor.
The function output includes the original call ID and panel focus.

| Trial | Intended actions delivered | Stop / redirect / disconnect inputs | First input median / p95 ms | Delivered terminal median / p95 ms | Reported input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial adapter | 1/3 | 0 / 0 / 0 | 2481 / 2481 | 5022 / 5022 | 969 / 152 |
| Separate accepted inputs | 1/3 | 0 / 0 / 0 | 1647 / 1647 | 2408 / 2408 | 969 / 138 |
| Completed message plus one call allowed | 3/3 | 0 / 0 / 0 | 1676 / 1732 | 2453 / 2512 | 969 / 132 |
| Committed adapter | 3/3 | 0 / 0 / 0 | 1541 / 1951 | 2229 / 2638 | 969 / 161 |

Each trial submitted six requests. The two early adapters rejected two
responses apiece, including both speech attempts. The second showed a
completed message alongside one function call. Accepting that combination
preserved the single-call constraint. The final trial stopped Right,
resumed it with fresh evidence, redirected Tab to Left, closed the socket
before another Right and delivered a synthetic spoken Tab. No timeout,
held key or duplicate dispatch was observed. Across all six final requests
terminal median / p95 was 2036 / 2638 ms, including the intentional stops.

At stop there was no prior input. At redirect the last input preceded the
stop by 1601 ms. Neither cancellation dispatched anything afterwards.
Cleanup took 250.7 and 250.9 ms, down from about 2003 ms with the initial
socket close budget. The prior successful trial measured 250.7 ms at
both stops. Controlled tests additionally interrupt an active held key,
reject delayed and duplicate responses, stop mid-batch and prevent
replaying an already delivered command on resume.

The final run sent 43,264 PNG bytes and 58,800 synthesized PCM bytes.
Usage for completed calls reported image input and text output only.
At $0.80 and $2.40 per million, that portion is about $0.00116 total,
or $0.00039 per delivery. Cancelled and disconnected usage, audio billing
and transcription fidelity are unknown. A matching key on a constrained
fixture cannot prove general speech understanding. **Defer production
Realtime and voice.** The 2× goal is unmeasured for a comparable live
workflow. Before promotion, test varied instructions, real applications,
end-to-end stop timing and full billing on authorized surfaces.

## Reproduction and rollback

Follow [the offline procedure](../RUNBOOK.md#reproduce-the-offline-comparison)
using the candidate harness in each checkout. Use a fresh output file per
configuration. Set `HAINDY_BENCH_OBSERVE=1` for both observed runs and add
`HAINDY_BENCH_LOCAL=1` only for the routed candidate. Unset both for fixed.
The comparison command pairs two files at a time. Intersect correct terminal
successes across all five files for the aggregate timing table.

Run the following separately in an activated development environment.
Only the commands with `--live` send generated content to OpenAI and can
incur charges. For the transport comparison, copy the candidate transport
and decision benchmark scripts into the second checkout's tests directory.

```bash
.venv/bin/pytest --no-cov tests/test_control.py tests/test_realtime_pilot.py
python -m tests.benchmark_decisions
python -m tests.benchmark_decisions --live
python -m tests.benchmark_transport --live
python -m tests.benchmark_navigation --live
python -m tests.realtime_pilot --live --demo --voice
python -m tests.realtime_pilot --live
```

The interactive pilot accepts `tab`, `left`, `right`, `stop`, `redirect KEY`,
`resume`, `disconnect` and `quit`. Ctrl+C stops the process. Add `--voice`
to enable `voice` with FFmpeg's flite filter saying “Press Tab once.”
It never opens the microphone or reads the host screen. Omit the live
commands to disable all experiments. Ordinary sessions run none of them.

For rollback start a new session with both local flags false. This
reproduced the second fixed run's outcomes, request count and image volume.
To keep observation alone disable only `HAINDY_CU_LOCAL_PRIMITIVES`.
Select `HAINDY_OPENAI_CU_TRANSPORT=responses_http` to avoid WebSockets.
Keep checking returned images and independent assertions on every path.
