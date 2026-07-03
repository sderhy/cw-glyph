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

## Addendum (same day): G15 migration, IC-7300 live copy, boundary fix

The session continued past the CLI work:

### Migration to the G15 PC (WSL2) — the new dev machine

- RunPod pod dropped (no GPU workload remains; delete the /workspace volume
  in the RunPod console too, it bills even when stopped).
- G15 clone synced to origin/main; 572 MB of git-ignored data transferred by
  rsync (`livetests/` 456 MB, `outputs/` 91 MB, `HANDOFF.md`).
- Validation on G15: 103 tests pass, `replay C8.wav --compare-offline` CER
  identical to the Mac (0.080).
- WSL2 audio for `cw-glyph live` needed two user-level fixes (documented for
  when they break): `~/.asoundrc` with `pcm.!default pulse`, and symlinks of
  `/usr/lib/x86_64-linux-gnu/alsa-lib/libasound_module_{pcm,ctl,conf}_pulse.so`
  into `~/mambaforge/lib/alsa-lib/` (the venv loads mambaforge's libasound,
  which looks for plugins in its own prefix).

### IC-7300 as live source — works end to end

- The rig enumerates on Windows as `USB Audio CODEC` (VID 08BB/PID 2901) plus
  a CP210x CAT serial on COM3 (`IC-7300_03011265`). Set the codec as the
  Windows *default* recording device: WSLg's `RDPSource` follows it.
- Live pileup copy at 29 wpm decoded real traffic. First real sample kept at
  `livetests/ic7300/pileup1.wav` on G15 (no transcript yet).
- Narrowing `--bandpass-width-hz` below 100 did not help pileup copy (filter
  ringing merges elements and breaks the unit histogram at 60 Hz).

### boundary_threshold 2.0 -> 1.7 (`66b21c2`) — found by ear

Serge heard `PG4M 5NN` where the decoder wrote `PG4M5C`: at contest spacing
the two `N`s of `5NN` (`-. -.`) merged into `C` (`-.-.`). Operators compress
inter-character gaps relative to their unit, so the nominal 2.0 midpoint was
too high. 1.7 fixes it and measurably improves the corpora:

```text
g3ses:  0.120 -> 0.086 offline (0.087 streamed)
g6pz:   0.183 streamed (0.251 offline; stress corpus, acceptable)
FAV22:  flat 0.009
```

`--boundary-threshold` is exposed in the CLI. At 1.5, g6pz degrades (0.278):
do not go lower without a sweep.

## Recommended next steps

1. Work happens on G15 now. Record more IC-7300 samples (fast ops are gold)
   and transcribe while listening — `livetests/ic7300/` is started.
2. `scripts/report_beam_errors.py` (per-error PNG report) is still unbuilt and
   is the right tool for residual substitutions like `PG5M` vs `PG4M`.
3. Pileup handling is a multi-carrier problem: detect N spectral peaks, run
   one StreamingDecoder per peak. Good future session.
4. CAT on COM3 opens frequency readout (e.g. `14.017 MHz` in the live status).
5. GUI later, per user decision; CLI first.
