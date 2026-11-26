# Decoding HOWTO

This document lists the practical decoding commands for CW Glyph.

Current recommendation: use the checkpoint-free **beam/timing** decoder first,
through the `cw-glyph` CLI. Use the CNN commands only for comparison or older
glyph-classifier experiments.

## 0. The `cw-glyph` CLI (start here)

The packaged entry point covers the common cases without any script path. It
is installed by `uv sync` (see Setup below); for a machine-global install use
`uv tool install .` from the repo root.

### Decode one WAV file (offline, most accurate)

```bash
uv run cw-glyph decode path/to/audio.wav
```

Auto-estimates the carrier, prints center/element count/speed, the decoded
text, and the CER when a sibling `path/to/audio.txt` transcript exists:

```text
center_hz=592.2 elements=21 unit=68.5ms (~18 wpm)
decoded: R QRL?
reference: R QRL?
CER=0.000 subs=0 ins=0 del=0 dist=0/5
```

### Replay a WAV through the streaming path

```bash
uv run cw-glyph replay path/to/audio.wav
uv run cw-glyph replay path/to/audio.wav --compare-offline
```

Feeds the file block by block through the same decoder `live` uses. This is
the regression tool for the streaming path: `--compare-offline` prints both
CERs side by side.

### Decode live from the sound card

```bash
uv run cw-glyph devices                   # list inputs; * marks the default
uv run cw-glyph live                      # default input device
uv run cw-glyph live --device blackhole   # device by index or name substring
```

`live` shows committed text plus a dim, still-revisable pending tail and a
`[592 Hz, 18 wpm]` status; Ctrl-C stops and finalizes. Finalization latency is
about one word gap + 0.8 s tail guard. To copy a WebSDR from the browser,
route its audio into an input with BlackHole and pass `--device blackhole`.
`live`/`devices` need the `sounddevice` extra (`uv sync --extra live`,
included in `--extra dev`).

### Record one labelled corpus snippet

```bash
uv run cw-glyph record livetests/ic7300 --device "USB Audio CODEC"
```

The command starts an interactive recording session:

```text
idle: Space/Enter starts a snippet
recording: Space/Enter stops it
review: S saves, D discards
Q or Ctrl-C leaves the app
```

Nothing is written until you press `S`, which keeps bad samples out of the
corpus. Saved snippets get a timestamped `*.wav`/`*.txt` pair in the output
directory. The `.txt` file is one line, suitable for `cat *.txt >> allfiles.txt`:

```text
20260708-223910 : Q CQ TOR DE EA2EXF EA2EXF TEST PSE K
```

Useful options:

```bash
--max-duration-s 60          safety cap for one snippet
--transcript empty           write an empty .txt instead of auto decode
--center-hz 700              force decoder carrier when known
```

### Common options

Signal knobs are shared by all subcommands:

```bash
--center-hz 700               force the tone frequency (default: auto)
--freq-min 400 --freq-max 900 carrier search band
--bandpass-width-hz 100       receiver bandpass before the envelope
--threshold 0.22              hysteresis high threshold
--hysteresis-low 0.12         hysteresis low threshold
--dot-dash-split 1.8          dah threshold in dot units
--boundary-threshold 1.7      compressed inter-character gap threshold
--word-gap-units 4.0          lower values insert more word spaces
--local-unit                  re-estimate dot unit after long gaps
--local-unit-split-gap-units 5.0
--allowed-class-preset NAME   output vocabulary (default qso: no É/À/&/@..., keeps ',
                              which a squeezed letter gap would create from
                              U+I, W+A...; 'full' = whole Morse table)
--json-out out.json           (decode) save text and metrics
```

For IC-7300 contest-style copy with compressed character spacing and occasional
speed changes, start with:

```bash
uv run cw-glyph decode path/to/audio.wav \
  --boundary-threshold 1.4 \
  --word-gap-units 4.0 \
  --local-unit
```

On the first 20 labelled IC-7300 snippets, this timing-only profile is much
better than the parked CNN paths:

```text
beam, boundary=1.7                 CER=0.325
beam, boundary=1.4                 CER=0.285
beam, boundary=1.4 + local-unit    CER=0.113
CNN-in-beam, best checked weight   CER=0.284
old segmented glyph CNN            CER=0.693-0.704
```

Interpretation: the current IC-7300 errors are dominated by timing, compressed
operator spacing, segmentation, and local speed changes. Retraining or folding
in the current CNN does not address those failure modes yet.

Streaming knobs apply to `replay` and `live`:

```bash
--block-ms 250                audio block size
--update-interval-s 0.5       re-decode cadence
--tail-guard-s 0.8            never commit this close to "now"
--commit-gap-units 5.0        word gap that finalizes text
--squelch-ratio 6.0           noise gate (p90/p20 envelope contrast); 0 = off
```

Streaming vs offline on the labelled corpora (2026-07-03): g3ses and FAV22 are
at parity, g6pz is *better* streamed (0.189 vs 0.244) because the carrier and
unit adapt locally. Only WebSDR still favors the dedicated
`eval_websdr_beam.py` benchmark (plateau splitting).

Note: `torch` is now an optional extra (`uv sync --extra cnn`) — the beam/CLI
path is numpy+scipy only.

## Setup

From the repository root:

```bash
uv sync --extra dev
```

Run commands through `uv run` so they use the project environment:

```bash
uv run python scripts/decode_beam.py --help
```

## 1. Single WAV, Beam/Timing Decoder

This is the main decoder today. It needs no model checkpoint.

```bash
uv run python scripts/decode_beam.py path/to/audio.wav --auto-center
```

With a sibling transcript `path/to/audio.txt`, it also prints CER:

```bash
uv run python scripts/decode_beam.py livetests/g3ses/C1.wav --auto-center
```

Typical output includes:

```text
center_hz=592.2 elements=21 unit=3022smp (68.5ms)
decoded: R QRL?
reference: R QRL?
CER=0.000 ...
```

Useful options:

```bash
--auto-center                 estimate the dominant tone frequency
--bandpass-center-hz 700      force a known tone frequency
--bandpass-width-hz 100       narrow receiver bandpass used before envelope
--threshold 0.22              high threshold for keydown detection
--hysteresis-low 0.12         low threshold for hysteresis body recovery
--dot-dash-split 1.8          dah threshold in dot units
--allowed-class-preset NAME   restrict output vocabulary, e.g. ham-copy
--json-out outputs/file.json  save decoded text and metrics
```

## 2. Single WAV With PNG Spectrogram

For visual inspection, add `--preview-out`. The PNG is a grayscale spectrogram:
time on x, frequency on y, signal intensity in gray, and center frequency in
blue.

```bash
uv run python scripts/decode_beam.py livetests/g6pz/G12.wav \
  --auto-center \
  --preview-out outputs/beam_previews/G12.png \
  --preview-min-hz 400 \
  --preview-max-hz 900
```

Use this whenever a decoded line looks suspicious. It gives a quick view of
whether the recording is centered, drifting, noisy, or multi-station.

## 3. WebSDR Benchmark With Carrier Tracking

Use this for `livetests/websdr/*.wav`. It is the best path for WebSDR because
it estimates a local carrier track and splits files when the dominant station
frequency changes.

```bash
uv run python scripts/eval_websdr_beam.py livetests/websdr
```

Write JSON:

```bash
uv run python scripts/eval_websdr_beam.py livetests/websdr \
  --json-out outputs/websdr_beam_eval.json
```

Write grayscale previews:

```bash
uv run python scripts/eval_websdr_beam.py livetests/websdr \
  --preview-dir outputs/websdr_previews_gray
```

Compare against one global carrier estimate:

```bash
uv run python scripts/eval_websdr_beam.py livetests/websdr --no-track
```

Default WebSDR behavior:

- uses `--allowed-class-preset ham-copy`;
- tracks the carrier in short windows;
- emits per-file CER, decoded text, element count, unit estimate, centers, and
  top alignment errors.

The `ham-copy` profile allows:

```text
A-Z 0-9 / . , ? = + <SK> <SN>
```

It intentionally excludes noisy/polluting glyphs such as `É`, `<UR>`, `:`, and
`&`.

## 4. WebSDR Single File, Manual Beam Decode

For quick manual checks on a WebSDR file:

```bash
uv run python scripts/decode_beam.py \
  livetests/websdr/websdr_recording_start_2026-07-01T08_10_36Z_14011.9kHz.wav \
  --auto-center \
  --bandpass-width-hz 70 \
  --allowed-class-preset ham-copy
```

If the spectrogram shows two frequency plateaus, prefer
`scripts/eval_websdr_beam.py`; `decode_beam.py` uses only one center frequency
per invocation.

## 5. Batch Check A Labelled Directory

There is not yet a dedicated generic beam batch script. For now, use this small
inline runner to evaluate every sibling-labelled WAV in a directory:

```bash
uv run python - <<'PY'
from pathlib import Path
from morse_char_recognizer.audio_io import read_wav_mono
from morse_char_recognizer.beam_decode import BeamConfig, beam_decode_audio
from morse_char_recognizer.live import compare_text, default_label_path, estimate_carrier_hz, read_label
from morse_char_recognizer.segment import SegmentConfig

root = Path("livetests/g3ses")
rows = []
for wav in sorted(root.glob("*.wav")):
    label = default_label_path(wav)
    if label is None:
        print(f"{wav.name}: skip, missing .txt")
        continue
    sr, audio = read_wav_mono(wav)
    center = estimate_carrier_hz(audio, sr, 400.0, 900.0)
    segment_config = SegmentConfig(
        threshold_mode="hysteresis",
        threshold=0.22,
        hysteresis_low=0.12,
        bandpass_center_hz=center,
        bandpass_width_hz=100.0,
        min_keydown_ms=10.0,
        merge_gap_ms=8.0,
        min_unit_ms=35.0,
        max_unit_ms=140.0,
    )
    decoded, regions, unit = beam_decode_audio(
        audio,
        sr,
        segment_config=segment_config,
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    cmp = compare_text(read_label(label), decoded)
    rows.append((wav.name, cmp.cer, cmp.distance, cmp.reference_length))
    print(f"{wav.name:12} CER={cmp.cer:.3f} dist={cmp.distance}/{cmp.reference_length}")

dist = sum(row[2] for row in rows)
ref = sum(row[3] for row in rows)
print(f"global CER={dist / ref:.3f} dist={dist}/{ref}")
PY
```

Change `root = Path("livetests/g3ses")` to `livetests/g6pz`,
`livetests/FAV22`, or another labelled corpus.

## 6. CNN Single-WAV Decode

This is the older glyph-classifier path. It needs a trained checkpoint.

```bash
uv run python scripts/decode_wav.py \
  outputs/glyph52_real_unit32_cnn_snr5_25.pt \
  path/to/audio.wav \
  --auto-center \
  --allowed-class-preset real \
  --verbose
```

Use this mainly for comparison. Current evidence says the beam/timing decoder is
stronger on noisy real recordings.

## 7. CNN Labelled Livetest Evaluation

For labelled real-audio evaluation with a CNN checkpoint:

```bash
uv run python scripts/eval_livetest.py \
  outputs/glyph52_real_unit32_cnn_snr5_25.pt \
  livetests/g3ses \
  --auto-center \
  --allowed-class-preset copy \
  --threshold 0.18 \
  --char-gap-units 2.3 \
  --min-segment-units 1.4 \
  --max-character-units 19 \
  --word-gap-mode unit \
  --word-gap-units 4.5 \
  --duration 0 \
  --json-out outputs/livetest_eval.json
```

For short labelled fragments, prefer `--duration 0` so fixed windows do not add
boundary artifacts.

## 8. CNN Visual Preview

For the CNN segmentation/classification path:

```bash
uv run python scripts/preview_wav_decode.py \
  outputs/glyph52_real_unit32_cnn_snr5_25.pt \
  path/to/audio.wav \
  --auto-center \
  --duration 30 \
  --out outputs/preview.png
```

This preview includes waveform/envelope/segments/CNN labels. For beam/timing
debugging, prefer `decode_beam.py --preview-out`.

## 9. Which Command Should I Use?

Use this decision table:

```text
One normal WAV, no checkpoint:      cw-glyph decode file.wav
Real-time from the sound card:      cw-glyph live
Streaming-path regression check:    cw-glyph replay file.wav --compare-offline
List audio inputs:                  cw-glyph devices
One WAV plus visual inspection:     decode_beam.py --preview-out ...
WebSDR corpus:                      eval_websdr_beam.py livetests/websdr
WebSDR visuals:                     eval_websdr_beam.py --preview-dir ...
Old CNN checkpoint comparison:      decode_wav.py checkpoint.pt wav
Old CNN labelled evaluation:        eval_livetest.py checkpoint.pt corpus
Old CNN visual segmentation view:   preview_wav_decode.py checkpoint.pt wav
```

`cw-glyph decode` and `scripts/decode_beam.py --auto-center` run the same
pipeline with the same defaults; the script remains for the preview/JSON
options it carries, the CLI is the everyday form.

## 10. Current Corpus Baselines

Recent local beam/timing measurements (offline | streaming replay, 2026-07-03,
after `boundary_threshold=1.7` landed in `66b21c2`):

```text
FAV22:  CER 0.009 | 0.010
g3ses:  CER 0.086 | 0.087
g6pz:   CER 0.251 | 0.183
WebSDR: CER 0.263 (eval_websdr_beam.py with tracking) | 0.301 streamed
```

Interpretation:

- FAV22 is almost solved and is an anti-regression set.
- g3ses is reasonably clean and useful for anti-regression.
- g6pz is difficult; use it as a stress test, not as the main tuning truth.
  Streaming beats offline here because carrier and unit adapt locally.
- WebSDR requires carrier tracking; a single global center is not enough, and
  the plateau-splitting benchmark still beats the streaming carrier median.

## 11. Recommended Next Data

For progress, collect new labelled samples:

- 20-60 seconds each;
- one dominant station;
- transcript checked while listening;
- keep WAV/TXT sibling files;
- include a few difficult cases only after the easy baseline is stable.

Good new samples will move the project faster than more CNN training right now.
