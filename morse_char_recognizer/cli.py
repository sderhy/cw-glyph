"""cw-glyph: command line Morse decoder (offline files and live audio).

Subcommands:

- ``decode``  one WAV file through the offline beam/timing decoder;
- ``replay``  one WAV file through the streaming decoder, block by block;
- ``live``    real-time decode from a sound card input (needs sounddevice);
- ``record``  interactively capture WAV + transcript pairs;
- ``devices`` list audio input devices.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import queue
import select
import shutil
import sys
import termios
import tty
from pathlib import Path

import numpy as np

from .audio_io import read_wav_mono, write_wav_mono
from .beam_decode import BeamConfig, beam_decode_audio
from .classes import CLASS_PRESETS, parse_class_spec
from .live import compare_text, default_label_path, estimate_carrier_hz, read_label
from .segment import SegmentConfig
from .stream import StreamConfig, StreamingDecoder, replay_wav


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "decode":
        return _cmd_decode(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "live":
        return _cmd_live(args)
    if args.command == "record":
        return _cmd_record(args)
    if args.command == "devices":
        return _cmd_devices()
    raise AssertionError(f"unhandled command {args.command!r}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="cw-glyph", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    decode = sub.add_parser("decode", help="decode a WAV file (offline, most accurate)")
    decode.add_argument("wav")
    decode.add_argument("--label", default=None, help="truth .txt (default: sibling file)")
    decode.add_argument("--json-out", default=None)
    _add_signal_args(decode)

    replay = sub.add_parser("replay", help="decode a WAV through the streaming path")
    replay.add_argument("wav")
    replay.add_argument("--label", default=None, help="truth .txt (default: sibling file)")
    replay.add_argument("--compare-offline", action="store_true")
    _add_signal_args(replay)
    _add_stream_args(replay)

    live = sub.add_parser("live", help="decode from the sound card in real time")
    live.add_argument("--device", default=None, help="input device index or name substring")
    live.add_argument("--sample-rate", type=int, default=None, help="default: device rate")
    _add_signal_args(live)
    _add_stream_args(live)

    record = sub.add_parser("record", help="interactively record WAV + TXT pairs")
    record.add_argument("out_dir", nargs="?", default="livetests/ic7300")
    record.add_argument("--device", default=None, help="input device index or name substring")
    record.add_argument("--sample-rate", type=int, default=None, help="default: device rate")
    record.add_argument("--prefix", default=None, help="default: timestamp, e.g. 20260708-153000")
    record.add_argument("--transcript", choices=["auto", "empty"], default="auto")
    record.add_argument("--max-duration-s", type=float, default=60.0)
    _add_signal_args(record)
    _add_stream_args(record)

    sub.add_parser("devices", help="list audio input devices")
    return parser.parse_args(argv)


def _add_signal_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("signal")
    group.add_argument("--center-hz", type=float, default=None, help="default: auto-estimate")
    group.add_argument("--freq-min", type=float, default=400.0)
    group.add_argument("--freq-max", type=float, default=900.0)
    group.add_argument("--bandpass-width-hz", type=float, default=100.0)
    group.add_argument("--threshold", type=float, default=0.22)
    group.add_argument("--hysteresis-low", type=float, default=0.12)
    group.add_argument("--dot-dash-split", type=float, default=1.8)
    group.add_argument("--boundary-threshold", type=float, default=1.7)
    group.add_argument("--word-gap-units", type=float, default=4.0)
    group.add_argument("--local-unit", action="store_true")
    group.add_argument("--local-unit-split-gap-units", type=float, default=5.0)
    group.add_argument(
        "--allowed-class-preset",
        choices=(*CLASS_PRESETS, "full"),
        default="qso",
        help="output vocabulary (default: qso; 'full' = whole Morse table, incl. É/À)",
    )
    group.add_argument("--allowed-classes", default=None)


def _add_stream_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("streaming")
    group.add_argument("--block-ms", type=float, default=250.0)
    group.add_argument("--update-interval-s", type=float, default=0.5)
    group.add_argument("--tail-guard-s", type=float, default=0.8)
    group.add_argument("--commit-gap-units", type=float, default=5.0)
    group.add_argument("--squelch-ratio", type=float, default=6.0, help="0 disables squelch")


def _segment_config(args: argparse.Namespace, center: float) -> SegmentConfig:
    return SegmentConfig(
        threshold_mode="hysteresis",
        threshold=args.threshold,
        hysteresis_low=args.hysteresis_low,
        bandpass_center_hz=center,
        bandpass_width_hz=args.bandpass_width_hz,
        min_keydown_ms=10.0,
        merge_gap_ms=8.0,
        min_unit_ms=35.0,
        max_unit_ms=140.0,
    )


def _beam_config(args: argparse.Namespace) -> BeamConfig:
    allowed = None
    preset = args.allowed_class_preset
    if args.allowed_classes is not None or preset not in (None, "full"):
        allowed = parse_class_spec(
            args.allowed_classes, preset=preset if preset in CLASS_PRESETS else "basic"
        )
    return BeamConfig(
        dot_dash_split=args.dot_dash_split,
        boundary_threshold=args.boundary_threshold,
        word_gap_units=args.word_gap_units,
        local_unit_split_gap_units=args.local_unit_split_gap_units if args.local_unit else 0.0,
        allowed_tokens=allowed,
    )


def _stream_config(args: argparse.Namespace) -> StreamConfig:
    return StreamConfig(
        update_interval_s=args.update_interval_s,
        tail_guard_s=args.tail_guard_s,
        commit_gap_units=args.commit_gap_units,
        squelch_ratio=args.squelch_ratio,
        carrier_f_min=args.freq_min,
        carrier_f_max=args.freq_max,
    )


def _report(reference: str, decoded: str, prefix: str = "") -> dict:
    print(f"{prefix}decoded: {decoded}")
    if not reference:
        return {"decoded": decoded}
    cmp = compare_text(reference, decoded)
    print(f"{prefix}reference: {reference}")
    print(
        f"{prefix}CER={cmp.cer:.3f} subs={cmp.substitutions} ins={cmp.insertions} "
        f"del={cmp.deletions} dist={cmp.distance}/{cmp.reference_length}"
    )
    return {
        "decoded": decoded,
        "reference": reference,
        "cer": cmp.cer,
        "substitutions": cmp.substitutions,
        "insertions": cmp.insertions,
        "deletions": cmp.deletions,
    }


def _cmd_decode(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav)
    sample_rate, audio = read_wav_mono(wav_path)
    center = args.center_hz
    if center is None:
        center = estimate_carrier_hz(audio, sample_rate, args.freq_min, args.freq_max)

    decoded, regions, unit_samples = beam_decode_audio(
        audio,
        sample_rate,
        segment_config=_segment_config(args, center),
        beam_config=_beam_config(args),
    )
    unit_ms = 1000.0 * unit_samples / sample_rate
    print(
        f"center_hz={center:.1f} elements={len(regions)} "
        f"unit={unit_ms:.1f}ms (~{_wpm(unit_ms):.0f} wpm)"
    )
    reference = read_label(Path(args.label) if args.label else default_label_path(wav_path))
    summary = _report(reference, decoded)
    if args.json_out:
        summary.update(wav=str(wav_path), center_hz=center, unit_ms=unit_ms)
        Path(args.json_out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"wrote {args.json_out}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav)
    sample_rate, audio = read_wav_mono(wav_path)
    segment_config = _segment_config(args, 600.0)
    beam_config = _beam_config(args)

    decoded = replay_wav(
        audio,
        sample_rate,
        block_ms=args.block_ms,
        stream_config=_stream_config(args),
        segment_config=segment_config,
        beam_config=beam_config,
    )
    reference = read_label(Path(args.label) if args.label else default_label_path(wav_path))
    _report(reference, decoded, prefix="stream ")

    if args.compare_offline:
        center = args.center_hz
        if center is None:
            center = estimate_carrier_hz(audio, sample_rate, args.freq_min, args.freq_max)
        offline, _regions, _unit = beam_decode_audio(
            audio,
            sample_rate,
            segment_config=_segment_config(args, center),
            beam_config=beam_config,
        )
        _report(reference, offline, prefix="offline ")
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    try:
        import sounddevice
    except ImportError:
        print(
            "sounddevice is required for live decoding.\n"
            "Install it with: uv sync --extra live  (or: pip install 'cw-glyph[live]')",
            file=sys.stderr,
        )
        return 1

    import queue

    device = _resolve_device(sounddevice, args.device)
    device_info = sounddevice.query_devices(device, "input")
    sample_rate = args.sample_rate or int(device_info["default_samplerate"])

    decoder = StreamingDecoder(
        sample_rate,
        stream_config=_stream_config(args),
        segment_config=_segment_config(args, 600.0),
        beam_config=_beam_config(args),
    )
    blocks: queue.Queue = queue.Queue()

    def _callback(indata, _frames, _time, status) -> None:
        if status:
            print(f"\n[audio] {status}", file=sys.stderr)
        blocks.put(indata[:, 0].copy())

    renderer = _LineRenderer()
    print(
        f"listening on '{device_info['name']}' at {sample_rate} Hz "
        f"(band {args.freq_min:.0f}-{args.freq_max:.0f} Hz) — press q or Ctrl-C to stop"
    )
    blocksize = max(1, int(args.block_ms / 1000.0 * sample_rate))
    try:
        with (
            _KeyboardQuitter() as keyboard,
            sounddevice.InputStream(
                device=device,
                channels=1,
                samplerate=sample_rate,
                blocksize=blocksize,
                dtype="float32",
                callback=_callback,
            ),
        ):
            while True:
                decoder.feed(blocks.get())
                renderer.render(decoder)
                if keyboard.requested():
                    break
    except KeyboardInterrupt:
        pass
    decoder.flush()
    renderer.finish(decoder)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    try:
        import sounddevice
    except ImportError:
        print(
            "sounddevice is required for recording.\n"
            "Install it with: uv sync --extra live  (or: pip install 'cw-glyph[live]')",
            file=sys.stderr,
        )
        return 1

    device = _resolve_device(sounddevice, args.device)
    device_info = sounddevice.query_devices(device, "input")
    sample_rate = args.sample_rate or int(device_info["default_samplerate"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks: queue.Queue = queue.Queue()

    def _callback(indata, _frames, _time, status) -> None:
        if status:
            print(f"\n[audio] {status}", file=sys.stderr)
        blocks.put(indata[:, 0].copy())

    blocksize = max(1, int(args.block_ms / 1000.0 * sample_rate))
    print(
        f"recording session on '{device_info['name']}' at {sample_rate} Hz\n"
        "idle: press Space/Enter to start; q or Ctrl-C to quit"
    )

    chunks: list = []
    recorded_samples = 0
    state = "idle"
    sample_index = 0
    try:
        with (
            _KeyboardQuitter() as keyboard,
            sounddevice.InputStream(
                device=device,
                channels=1,
                samplerate=sample_rate,
                blocksize=blocksize,
                dtype="float32",
                callback=_callback,
            ),
        ):
            while True:
                block = blocks.get()
                key = keyboard.read_key()

                if state == "idle":
                    if key in {"q", "\x03"}:
                        print("bye")
                        return 0
                    if key in {" ", "\r", "\n"}:
                        _drain_queue(blocks)
                        chunks = []
                        recorded_samples = 0
                        state = "recording"
                        sample_index += 1
                        print(f"recording #{sample_index}; Space/Enter to stop, q to quit")
                    continue

                if state == "recording":
                    chunks.append(block.copy())
                    recorded_samples += block.size
                    duration_s = recorded_samples / sample_rate
                    _render_recording_status(duration_s, args.max_duration_s)
                    stop = key in {" ", "\r", "\n"}
                    quit_after = key in {"q", "\x03"}
                    if duration_s >= args.max_duration_s:
                        stop = True
                        print("\nmax duration reached")
                    if not stop and not quit_after:
                        continue

                    audio = _concat_chunks(chunks)
                    print("\ndecoding...")
                    decoded = ""
                    if args.transcript == "auto":
                        decoded = _decode_recorded_snippet(args, audio, sample_rate)
                    print(f"decoded: {decoded}" if decoded else "decoded: <empty>")
                    state = "review"

                if state == "review":
                    if key in {"q", "\x03"}:
                        print("discarded; bye")
                        return 0
                    choice = key
                    while choice not in {"s", "S", "d", "D", "q", "Q", "\x03"}:
                        print("[S] save / [D] discard / [Q] quit")
                        choice = keyboard.wait_key()
                    if choice in {"q", "Q", "\x03"}:
                        print("discarded; bye")
                        return 0
                    if choice in {"s", "S"}:
                        wav_path, txt_path = _recording_paths(
                            out_dir, _recording_prefix(args.prefix, sample_index)
                        )
                        write_wav_mono(wav_path, sample_rate, audio)
                        transcript = decoded if args.transcript == "auto" else ""
                        txt_path.write_text(
                            _format_recording_label(wav_path.stem, transcript),
                            encoding="utf-8",
                        )
                        print(
                            f"saved {wav_path} ({len(audio) / sample_rate:.1f}s)\n"
                            f"saved {txt_path}"
                        )
                    else:
                        print("discarded")
                    _drain_queue(blocks)
                    chunks = []
                    recorded_samples = 0
                    state = "idle"
                    print("idle: press Space/Enter to start; q or Ctrl-C to quit")
    except KeyboardInterrupt:
        print("\nbye")
        return 130


def _cmd_devices() -> int:
    try:
        import sounddevice
    except ImportError:
        print(
            "sounddevice is required to list devices.\n"
            "Install it with: uv sync --extra live  (or: pip install 'cw-glyph[live]')",
            file=sys.stderr,
        )
        return 1
    default_input = sounddevice.default.device[0]
    for index, info in enumerate(sounddevice.query_devices()):
        if info["max_input_channels"] <= 0:
            continue
        marker = "*" if index == default_input else " "
        print(
            f"{marker} [{index}] {info['name']} "
            f"({info['max_input_channels']} ch, {info['default_samplerate']:.0f} Hz)"
        )
    return 0


def _resolve_device(sounddevice, spec: str | None):
    if spec is None:
        return None
    if spec.isdigit():
        return int(spec)
    matches = [
        index
        for index, info in enumerate(sounddevice.query_devices())
        if info["max_input_channels"] > 0 and spec.lower() in info["name"].lower()
    ]
    if not matches:
        raise SystemExit(f"no input device matching {spec!r}; run: cw-glyph devices")
    return matches[0]


def _recording_paths(out_dir: Path, prefix: str | None) -> tuple[Path, Path]:
    stem = prefix or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    wav_path = out_dir / f"{stem}.wav"
    txt_path = out_dir / f"{stem}.txt"
    if not wav_path.exists() and not txt_path.exists():
        return wav_path, txt_path
    for index in range(2, 1000):
        candidate = f"{stem}-{index:03d}"
        wav_path = out_dir / f"{candidate}.wav"
        txt_path = out_dir / f"{candidate}.txt"
        if not wav_path.exists() and not txt_path.exists():
            return wav_path, txt_path
    raise SystemExit(f"could not find an unused filename under {out_dir}")


def _recording_prefix(prefix: str | None, sample_index: int) -> str | None:
    if prefix is None:
        return None
    return f"{prefix}-{sample_index:03d}"


def _format_recording_label(stem: str, transcript: str) -> str:
    return f"{stem} : {transcript.strip()}\n"


def _concat_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def _drain_queue(blocks: queue.Queue) -> None:
    while True:
        try:
            blocks.get_nowait()
        except queue.Empty:
            return


def _render_recording_status(duration_s: float, max_duration_s: float) -> None:
    sys.stdout.write(f"\rrecording... {duration_s:5.1f}s / {max_duration_s:.0f}s")
    sys.stdout.flush()


def _decode_recorded_snippet(args: argparse.Namespace, audio, sample_rate: int) -> str:
    if audio.size == 0:
        return ""
    center = args.center_hz
    if center is None:
        center = estimate_carrier_hz(audio, sample_rate, args.freq_min, args.freq_max)
    decoded, _regions, _unit = beam_decode_audio(
        audio,
        sample_rate,
        segment_config=_segment_config(args, center),
        beam_config=_beam_config(args),
    )
    return decoded


class _KeyboardQuitter:
    """Non-blocking single-key reader for interactive commands."""

    def __init__(self) -> None:
        self._enabled = False
        self._old_attrs = None

    def __enter__(self):
        if not sys.stdin.isatty():
            return self
        try:
            self._old_attrs = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
            self._enabled = True
        except termios.error:
            self._enabled = False
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if self._enabled and self._old_attrs is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_attrs)

    def read_key(self) -> str | None:
        if not self._enabled:
            return None
        ready, _writable, _errors = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        return sys.stdin.read(1)

    def wait_key(self) -> str:
        if not self._enabled:
            return sys.stdin.read(1)
        select.select([sys.stdin], [], [])
        return sys.stdin.read(1)

    def requested(self) -> bool:
        key = self.read_key()
        return key is not None and key.lower() == "q"


def _wpm(unit_ms: float) -> float:
    """PARIS convention: one dit unit is 1200/wpm milliseconds."""
    return 1200.0 / unit_ms if unit_ms > 0 else 0.0


class _LineRenderer:
    """Redraw committed + pending text on one terminal line, wrapping as needed."""

    def __init__(self, width: int | None = None) -> None:
        self._fixed_width = width  # None: follow the terminal size on every redraw
        self._flushed = 0  # committed chars already printed on finished lines
        self._tty = sys.stdout.isatty()

    def _budget(self) -> int:
        """Visible columns the live line may use without wrapping.

        "\\r\\x1b[K" only rewinds/clears the *last* physical row: if the live
        line wraps, every redraw leaves the earlier rows behind, which floods
        the terminal with copies of the same line. So the live line must
        always stay strictly narrower than the terminal.
        """
        cols = self._fixed_width or shutil.get_terminal_size((80, 24)).columns
        return max(20, cols - 1)

    def render(self, decoder: StreamingDecoder) -> None:
        committed = decoder.state.committed
        if not self._tty:
            if len(committed) > self._flushed:
                sys.stdout.write(committed[self._flushed :])
                sys.stdout.flush()
                self._flushed = len(committed)
            return

        budget = self._budget()
        pending = decoder.state.pending
        status = self._status(decoder)

        # Pending text is not committed yet and may grow without bound (an
        # operator who never leaves a word gap): show only its newest chars.
        pending_room = max(0, budget - len(status) - 1)
        if len(pending) > pending_room:
            pending = "…" + pending[len(pending) - pending_room + 1 :] if pending_room > 1 else ""
        extra = len(status) + (len(pending) + 1 if pending else 0)

        # Flush finished committed lines until the live line fits the budget.
        while len(committed) - self._flushed > max(0, budget - extra):
            chunk = committed[self._flushed : self._flushed + budget]
            split = chunk.rfind(" ")
            split = split + 1 if split > 0 else len(chunk)
            sys.stdout.write("\r\x1b[K" + committed[self._flushed : self._flushed + split] + "\n")
            self._flushed += split

        tail = committed[self._flushed :]
        line = tail
        if pending:
            line += ("\x1b[2m " if tail else "\x1b[2m") + pending + "\x1b[0m"
        line += f"\x1b[2m{status}\x1b[0m"
        sys.stdout.write("\r\x1b[K" + line)
        sys.stdout.flush()

    def finish(self, decoder: StreamingDecoder) -> None:
        committed = decoder.state.committed
        if self._tty:
            sys.stdout.write("\r\x1b[K" + committed[self._flushed :] + "\n")
        else:
            sys.stdout.write(committed[self._flushed :] + "\n")
        sys.stdout.flush()

    @staticmethod
    def _status(decoder: StreamingDecoder) -> str:
        state = decoder.state
        if not state.active or state.unit_samples <= 0:
            return "  [listening...]"
        unit_ms = 1000.0 * state.unit_samples / decoder.sample_rate
        center = f"{state.center_hz:.0f} Hz" if state.center_hz else "?"
        return f"  [{center}, {_wpm(unit_ms):.0f} wpm]"


if __name__ == "__main__":
    raise SystemExit(main())
