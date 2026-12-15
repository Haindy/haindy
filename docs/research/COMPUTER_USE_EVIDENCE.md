# Computer Use evidence comparison

The caller now receives the same full post-click image as the final turn.
A failed capture stops the run and reports the executed input. The fixtures
show fewer captures and less requested delay, with higher local processing
time. These results do not establish a twofold end-to-end speedup.

## Reproduce

Use the [runbook](../RUNBOOK.md#reproduce-the-offline-comparison) with base
`0dc1167a896ad1140737fa0f4b189848a5050d79` and candidate
`9075e14bc997df39c6570f1c31d5722b9688c8aa`. The harness alone is
`5771726910be6b8cfdac8e007c2aa591cf2aa11a`. Both runs used Linux,
Python 3.12.3, a 1024 × 768 fake desktop, five fresh attempts per case,
2,000 ms stabilization, and empty caches except the seeded replay.
OpenAI used Responses HTTP with task-only startup. Google used Interactions.
The model names below also identify the scripted fixtures.

## Offline results

Each entry is base → candidate, or one value when unchanged. Times are
median/p95 ms from handler or runner entry to persisted evidence and terminal
result. They exclude simulated sleeps and network latency. Each timed pair
has five matching correct successes. An asterisk marks candidate-only times
where all five baseline outcomes were wrong. Calls count Computer Use requests.
Planning, assessment and verification use scripted verdicts.

| Flow | Correct / 5 | Captures | Calls | Requested wait (s) | Evidence (ms) | Terminal (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAI act, toggle | 5 | 3 → 2 | 1 | 2 | 12.9/13.5 → 14.0/14.8 | 13.3/13.9 → 14.4/15.3 |
| Google act, toggle | 5 | 3 → 2 | 1 | 2 | 34.3/34.5 → 36.2/36.7 | 34.7/34.9 → 36.7/37.1 |
| Anthropic act, toggle | 5 | 4 → 2 | 2 | 2 | 51.8/53.7 → 55.7/56.6 | 52.2/54.1 → 56.1/57.0 |
| OpenAI act, screenshot then click | 0 → 5 | 4 → 3 | 2 | 4 → 2 | 23.0/23.1* | 23.4/23.6* |
| OpenAI explore, screenshot then click | 0 → 5 | 5 → 4 | 2 | 4 → 2 | 24.4/24.8* | 26.0/26.4* |
| OpenAI test, toggle | 5 | 5 → 4 | 2 | 4 | 32.9/37.5 → 36.5/40.6 | 34.4/39.0 → 38.1/42.1 |
| OpenAI batch, toggle | 5 | 4 → 3 | 2 | 4 | 20.5/20.6 → 23.2/24.9 | 23.2/23.3 → 26.1/27.9 |
| Replay, delayed navigation | 5 | 4 | 0 | 6 | 3.7/5.1 → 4.3/4.4 | 4.3/5.6 → 4.9/4.9 |

The explicit screenshot receives its own tool response. Anthropic sends
a tool result back to the model. Replay waits for a second verdict.

- Correct outcomes rose from 60/80 to 75/80, including expected failures.
  In both screenshot-then-click paths the last turn showed B on both revisions.
  Promotion and exploration changed from A to B. On capture failure after a
  click, the path changed from A to null in all five attempts.
- Both builds handled unchanged pixels, text and save, an animated modal,
  cancellation, disconnect and a failed save correctly. No duplicate inputs
  or timeouts occurred. Both clicked the old target in all five cases where
  the target moved during planning. Local target reassessment, actual app
  response time and adaptive settling remain unmeasured.
- Across all attempts, captures fell from 275 to 205 and requested waits from
  230 to 200 seconds. Both sent 110 requests and 50 images (201,085 bytes).
  With 45 → 55 correct successful completions, this works out to 2.44 → 2.00
  requests per completion including failed attempts. Mock tokens and prices
  are unknown.
- Combined process CPU rose from 1.65 to 1.75 seconds. Peak traced Python
  allocations were 14.30 MB on each revision. Temporary fixture files totaled
  1.63 → 1.62 MB. Neither path adds an idle capture worker. The comparison
  command shows per-case first input, CPU, peak allocations and storage.

## Live observations

One Linux/X11 session per provider and build, each with a desktop inspection
then three harmless focus requests. The first request followed inspection,
the next two reused the session. Values use CLI `act` duration through evidence,
excluding process startup. All 18 returned success and an image. This checks
delivery only. The development build preceded final error and promotion
guard tests. Display setup overlapped teardown once on the baseline, so
these small samples are exploratory. Matched PNG dimensions were 1280 × 1024
for Google and 1920 × 1080 for the others. Nearest-rank p95 is the maximum.

| Model | First + two warm (ms), base → candidate | Median/p95 (ms) | Total input/output tokens | Calls per act |
| --- | --- | --- | --- | ---: |
| gemini-4-hydrogen | 10423, 10824, 10329 → 9195, 9745, 8971 | 10423/10824 → 9195/9745 | 12903/148 → 12903/146 | 1 |
| gpt-6.2-sol | 13187, 13208, 11641 → 9442, 8644, 8838 | 13187/13208 → 8838/9442 | 13155/201 → 13159/143 | 2 |
| claude-sonnet-5-5 | 10684, 9135, 9755 → 6339, 5668, 7101 | 9755/10684 → 6339/7101 | 37030/828 → 37023/483 | 2 |

Median candidate dispatch offsets were 6,995, 6,593 and 1,753 ms respectively.
The baseline lacks this timing. Candidate uploads totaled 556,291, 702,738
and 2,547,510 bytes respectively. Prices were unavailable.

In a separate OpenAI session with the optional first image enabled, three
focus requests still needed six model calls. The model requested another
screenshot each time. Median duration was 9,919 ms, with 27,849 input tokens
and six uploads totaling 1,542,861 bytes. The option remains off by default.

All three providers also completed a single inspection and focus check on
Android. There was no paired mobile baseline. macOS, Windows and iOS were
unavailable on this host.
