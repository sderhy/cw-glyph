# Session handoff - 2026-07-03 (streaming decoder + cw-glyph CLI)

Follows [`HANDOFF_SESSION_2026-07-02.md`](./HANDOFF_SESSION_2026-07-02.md).

## Headline

Decision: the project stays in Python (the beam decoder runs 100-480x faster
than real time on the labelled corpora, so Rust would buy nothing), and the
first deliverable is a CLI. This session shipped:

- `morse_char_recognizer/stream.py`: a real-time `StreamingDecoder`;
- `morse_char_recognizer/cli.py`: a `cw-glyph` entry point with
  `decode` / `replay` / `live` / `devices` subcommands;
- packaging: `torch` moved to an optional `cnn` extra, `sounddevice` added as
  a `live` extra, `[project.scripts] cw-glyph` installed by `uv sync`.

## Streaming architecture

Strategy: *re-decode the uncommitted window* rather than incremental DSP.

- Audio accumulates in a buffer holding only not-yet-committed samples.
- Every `update_interval_s` (0.5 s) the whole buffer runs through the standard
  carrier estimate + hysteresis detection + beam decode.
- Text is committed only at word gaps (>= 5 units) older than `tail_guard_s`
  (0.8 s), then the committed audio is dropped. Cutting at word gaps keeps the
  DP's choices identical to the offline decode of each span.
- Trailing silence >= a word gap commits the final words of a transmission.

Three stability mechanisms were needed (all found via corpus regression):

1. **Warm-up** (`warmup_updates=12`): early unit estimates come from few
   elements; committing with them baked errors into the first words
   (g3ses stream was 0.132 vs 0.120 offline before this).
2. **History medians** (`unit_history=15`, `carrier_history=15`): unit and
   carrier are medians over recent active-buffer estimates; idle noise never
   updates them.
3. **Squelch** (`squelch_ratio=6.0`): p90/p20 contrast of the un-normalized
   envelope. Keying is bimodal (ratio >= 20 even at low SNR), stationary noise
   sits near 3. Without it, QSB fade-outs left a weak-signal-only buffer whose
   peak-normalized envelope promoted noise to elements (G14 went 0.34 -> 0.56).
   With it, ambient-mic `cw-glyph live` prints nothing instead of garbage.

## Measurements (streaming replay vs offline, same knobs)

```text
g3ses:  offline CER=0.120   stream CER=0.120   (parity)
g6pz:   offline CER=0.244   stream CER=0.189   (stream wins: local adaptation)
FAV22:  offline CER=0.009   stream CER=0.009   (parity)
WebSDR: stream CER=0.301 vs 0.263 for eval_websdr_beam.py with tracking
```

WebSDR stays the domain of `scripts/eval_websdr_beam.py` (plateau splitting).
The streaming carrier median (15 x 0.5 s) adapts within ~7 s of a QSY, which
costs a little on that corpus.

Real-time factor measured this session (offline path, M-series laptop):
FAV22 484x, g3ses 258x, g6pz 99x.

## CLI quick reference

```bash
uv run cw-glyph decode livetests/g3ses/C1.wav        # offline + CER
uv run cw-glyph replay livetests/g3ses/C8.wav --compare-offline
uv run cw-glyph live --device blackhole              # WebSDR via BlackHole
uv run cw-glyph devices
```

`live` shows committed text plus a dim revisable pending tail and a
`[592 Hz, 18 wpm]` status. Finalization latency is one word gap + tail guard
(~1.5 s); the pending tail updates every 0.5 s.

## Validation

- `uv run pytest`: 103 passed (94 existing + 9 new in `tests/test_stream.py`:
  offline equivalence, block-size invariance, early commit, silence, squelch
  keep/reject, idle buffer bound).
- `ruff check` on new files: clean.
- `cw-glyph live` smoke test on the MacBook mic: starts, stays silent on
  ambient noise, exits cleanly on Ctrl-C.

## Packaging notes

- `torch` is no longer a base dependency. On the RunPod A40 pod, after syncing
  this commit run `uv sync --extra dev` (or `--extra cnn`) to keep torch.
- `uv tool install .` would give a global `cw-glyph`; not done this session.

## Recommended next steps

1. Route a WebSDR into `cw-glyph live` via BlackHole and copy a real QSO
   end to end; tune `--squelch-ratio` / band limits on that experience.
2. The 2026-07-02 recommendation stands: collect new 20-60 s labelled samples
   with transcripts checked while listening; g6pz stays a stress test.
3. `scripts/report_beam_errors.py` (per-error PNG report) is still unbuilt and
   still the right tool for the remaining substitution errors.
4. GUI later, per user decision; CLI first.
