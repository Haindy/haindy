# Local observation measurements

Keep fixed waits as the default. Local observation avoided every wrong click
in the fixture and caught the late transition. It also stopped a valid
two-input sequence, used more CPU and took longer on every live focus check.
These measurements do not support a twofold end-to-end speedup.

## Reproduce

The paired offline runs use fixed waits at
`3ef0078348946fc42b14a1c3b16b1dce0673f085` and local observation at
`5fba58e92d07296e66ad64acf382a497edfb2f31`. Both used Linux, Python 3.12.3,
a 1024 × 768 synthetic desktop and five fresh attempts per case. The
[original 16 cases](COMPUTER_USE_EVIDENCE.md) on the fixed build reproduced
75/80 correct, 205 captures, 200 s of requested waits and five wrong clicks.
The extended harness adds a late load, a replay miss and a seeded replay hit.
It scripts the model and verifier, using the real command or runner path.

Run from the candidate checkout with its development dependencies installed.
Use a fresh output directory for each run. The two environments use the
same Python interpreter version and their own locked dependencies.

```bash
source .venv/bin/activate
work=$(mktemp -d)
git archive 3ef0078348946fc42b14a1c3b16b1dce0673f085 | tar -x -C "$work"
cp tests/benchmark_computer_use.py tests/benchmark_capture.py "$work/tests/"
(
  cd "$work"
  python3 -m venv .venv
  source .venv/bin/activate
  .venv/bin/pip install -r requirements.lock
  .venv/bin/pip install -e ".[dev]"
  HAINDY_BENCH_OBSERVE=0 HAINDY_BENCH_OUTPUT="$work/fixed.jsonl" .venv/bin/pytest --no-cov tests/benchmark_computer_use.py
)
HAINDY_BENCH_OBSERVE=1 HAINDY_BENCH_OUTPUT="$work/local.jsonl" .venv/bin/pytest --no-cov tests/benchmark_computer_use.py
python -m tests.benchmark_computer_use "$work/fixed.jsonl" "$work/local.jsonl"
```

## Scripted outcomes

Values are fixed → local. Each row has five attempts per build. Wait is
the total requested sleep per attempt on the fixture clock. First input,
evidence and terminal are measured median/p95 ms on paired correct successes
only, excluding simulated sleep and network latency. Do not add these times.
The default provider here is OpenAI Responses HTTP with task-only startup.

| Flow | Correct | Captures | Wait (ms) | First input (ms) | Evidence (ms) | Terminal (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Act, toggle | 5 | 2 → 7 | 2000 → 400 | 10.6/11.5 → 11.0/12.1 | 13.5/14.9 → 26.8/28.9 | 13.9/15.3 → 27.2/29.8 |
| Google act, toggle | 5 | 2 → 7 | 2000 → 400 | 33.4/107.4 → 32.8/104.5 | 36.5/110.6 → 49.0/120.4 | 36.9/111.3 → 49.4/121.3 |
| Anthropic act, toggle | 5 | 2 → 7 | 2000 → 400 | 15.0/15.1 → 15.2/15.3 | 56.2/57.9 → 68.2/69.1 | 56.7/58.3 → 68.9/70.0 |
| Act, screenshot then click | 5 | 3 → 8 | 2000 → 400 | 20.8/22.1 → 20.6/21.7 | 23.8/25.2 → 36.0/37.2 | 24.3/25.6 → 36.6/37.6 |
| Explore, screenshot then click | 5 | 4 → 9 | 2000 → 400 | 21.6/22.9 → 22.4/24.5 | 24.6/25.8 → 38.3/40.7 | 26.2/27.4 → 39.8/42.3 |
| Act, no change | 5 | 2 → 24 | 2000 → 5000 | 10.6/11.1 → 11.2/12.6 | 13.9/15.9 → 20.0/20.8 | 14.3/16.3 → 20.4/21.2 |
| Act, modal | 5 | 2 → 11 | 2000 → 800 | 10.6/11.2 → 10.7/10.9 | 14.5/15.2 → 39.2/41.1 | 14.9/15.7 → 39.6/41.5 |
| Act, load at 3500 ms | 0 → 5 | 2 → 23 | 2000 → 3950 | — | — | — |
| Act, type then save | 5 → 0 | 3 → 8 | 4000 → 400 | — | — | — |
| Act, moved target | 0 | 2 | 2000 → 0 | — | — | — |
| Test, toggle | 5 | 4 → 9 | 4000 → 400 | 17.2/23.4 → 17.3/22.2 | 35.4/43.8 → 48.3/53.5 | 37.0/45.4 → 49.9/55.2 |
| Batch, toggle | 5 | 3 → 8 | 4000 → 400 | 12.9/13.1 → 13.0/13.4 | 23.3/23.8 → 36.0/36.4 | 26.0/26.5 → 38.7/39.1 |
| Batch, save failed | 5 | 3 → 25 | 4000 → 5000 | — | — | — |
| Replay, cold miss | 5 | 3 → 8 | 4000 → 400 | 13.1/103.8 → 13.0/103.8 | 23.8/114.4 → 36.1/128.1 | 26.8/117.3 → 39.0/131.1 |
| Replay, warm hit | 5 | 3 → 8 | 4000 → 400 | 3.3/3.5 → 3.5/4.9 | 3.8/4.0 → 16.7/17.6 | 4.4/4.6 → 17.4/18.2 |
| Replay, delayed navigation | 5 | 4 → 10 | 6000 → 4400 | 3.3/3.4 → 3.5/4.7 | 4.4/4.6 → 18.0/18.4 | 4.9/5.2 → 18.6/19.0 |

- Each build had 85/95 correct outcomes including 20 expected failures
  (failed save, cancellation, disconnect and missing evidence). Each had
  65 correct successful completions. No duplicate inputs or command timeouts
  occurred. The separate continuous-motion test exercises a settling timeout.
- The fixed build clicked the obsolete target five times and returned an
  early screenshot on all five late loads. Local observation halted before
  those wrong clicks. It also halted after typing replaced the entire
  fixture screen. In both stopped cases a new plan is required to complete
  the action. The benchmark counts all ten as misses.
- Across all attempts, requested sleep fell from 250 to 115.75 s. Captures
  rose from 245 to 900. Process CPU rose from 2.17 to 3.25 s. Peak traced
  Python allocations were 14.30 MB on each build. Temporary fixture files
  totaled 1.89 → 1.91 MB.
- Each build sent 125 Computer Use requests and 55 images (221,190 bytes),
  or 1.92 requests and 0.85 images per correct successful completion including
  failed attempts. Cold replay needed two requests and warm replay zero.
  Separate scripted verdicts increased from 35 to 40. A static intermediate
  screen in delayed navigation required three checks instead of two. Both
  builds correctly failed the unsuccessful save. Mock tokens and prices are
  unknown.

## Real capture cost

On a Linux host with one X11 display or one connected Android target,
run the following for each available surface. This reads the visible screen
without input or resolution switching. The fixed X11 driver writes to a
temporary directory removed on exit. Output contains measurements only.

```bash
surface=x11  # or android
(cd "$work" && .venv/bin/python -m tests.benchmark_capture "$surface")
.venv/bin/python -m tests.benchmark_capture "$surface" --local
```

Each process took six full frames, one cold and five warm, with six valid
dimensions on each build. Local reads share one burst. Warm p95 is the
maximum. CPU sums the timed parent and child work in ms. Peak RSS includes
setup and gives separate high-water marks in KiB. No model was called.
These samples measure capture without a readiness comparison or input.

| Surface | Cold ms | Warm median/p95 ms | CPU ms | Parent peak KiB | Child peak KiB | PNG bytes on disk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| X11 3840 × 2160 | 347 → 280 | 229/237 → 222/239 | 1207 → 1353 | 52,732 → 203,916 | 131,424 → 55,692 | 3,518,203 → 0 |
| Android 1200 × 2640 | 1632 → 1656 | 1616/1625 → 1649/1667 | 378 → 764 | 66,776 → 80,504 | 66,776 → 80,444 | 0 |

## Installed CLI checks

One focus command after a successful inspection per provider and surface.
The fixed samples are the first focus requests from the earlier evidence
build. The local samples used the installed branch before final failure
reporting, device isolation and queue guard refinements. All twelve focus
requests returned success and an image. CLI duration includes selection.
Dispatch is the first non-screenshot dispatch offset. Each row shows a
single observation per build, too few for a latency distribution. App
contents and provider response times can differ between sessions.

| Surface and model | CLI ms | Dispatch ms | Calls / images | Upload bytes | Input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| X11 1280 × 1024, gemini-4-hydrogen | 9195 → 13705 | 6995 → 8542 | 1 / 1 | 184761 → 270612 | 4301/50 → 4301/51 |
| X11 1920 × 1080, gpt-6.2-sol | 9442 → 12596 | 7105 → 7365 | 2 / 1 | 234281 → 319594 | 4389/51 → 4385/47 |
| X11 1920 × 1080, claude-sonnet-5-5 | 6339 → 14040 | 1986 → 2916 | 2 / 3 | 849747 → 1031550 | 12340/132 → 12343/380 |
| Android 1200 × 2640, gemini-4-hydrogen | 17673 → 23197 | 13609 → 17712 | 1 / 1 | 5261291 → 5262251 | 3383/50 → 3383/48 |
| Android 1200 × 2640, gpt-6.2-sol | 19778 → 22749 | 15656 → 17255 | 2 / 1 | 5259752 → 5262689 | 6091/47 → 6096/53 |
| Android 1200 × 2640, claude-sonnet-5-5 | 19701 → 21462 | 6685 → 7835 | 2 / 3 | 3063567 → 3075261 | 11951/409 → 11920/313 |

Each local focus check used the full five seconds and reported unchanged.
X11 returned 16 post-input samples per command and Android returned two.
A successful dispatch provides no independent evidence of a focus change.
Prices, SDK-internal retries and host load during live provider calls are
unknown. macOS and Windows lacked hosts. iOS startup failed without idb.
See the [capability matrix and rollback](../RUNBOOK.md#local-observation).
