"""Quiet-zone based audio snippet capture helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .features import amplitude_envelope


@dataclass(frozen=True)
class SnippetConfig:
    """State-machine knobs for collecting one Morse snippet."""

    start_immediately: bool = True
    pre_quiet_s: float = 0.0
    post_quiet_s: float = 1.5
    max_duration_s: float = 30.0
    min_duration_s: float = 1.0
    preroll_s: float = 0.5
    activity_level: float = 0.01
    activity_ratio: float = 4.0
    bandpass_center_hz: float | None = None
    bandpass_width_hz: float = 100.0


@dataclass(frozen=True)
class SnippetResult:
    """Completed snippet audio and stop reason."""

    audio: np.ndarray
    reason: str
    duration_s: float


class QuietZoneRecorder:
    """Collect one snippet, usually bounded only by a trailing quiet zone."""

    def __init__(self, sample_rate: int, config: SnippetConfig | None = None) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = sample_rate
        self.config = config or SnippetConfig()
        self.state = "recording" if self.config.start_immediately else "waiting_quiet"
        self.quiet_s = 0.0
        self.recorded_s = 0.0
        self.seen_activity = False
        self.last_active = False
        self._recorded: list[np.ndarray] = []
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_samples = 0
        self._max_preroll_samples = int(round(self.config.preroll_s * sample_rate))

    def feed(self, samples: np.ndarray) -> SnippetResult | None:
        """Append audio; return a result once the snippet is complete."""
        block = np.asarray(samples, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return None

        active = self.is_active(block)
        self.last_active = active
        block_s = block.size / self.sample_rate
        self._push_preroll(block)

        if self.state == "waiting_quiet":
            self.quiet_s = self.quiet_s + block_s if not active else 0.0
            if self.quiet_s >= self.config.pre_quiet_s:
                self.state = "armed"
            return None

        if self.state == "armed":
            if not active:
                self.quiet_s += block_s
                return None
            self.state = "recording"
            self.seen_activity = True
            self.quiet_s = 0.0
            for chunk in self._preroll:
                self._append_recording(chunk)
            self._append_recording(block)
            return self._maybe_finish()

        if self.state == "recording":
            self._append_recording(block)
            if active:
                self.seen_activity = True
                self.quiet_s = 0.0
            elif self.seen_activity:
                self.quiet_s += block_s
            return self._maybe_finish()

        return None

    def is_active(self, samples: np.ndarray) -> bool:
        """Return True when a block has enough narrow-band keying energy."""
        block = np.asarray(samples, dtype=np.float32).reshape(-1)
        if block.size == 0 or not np.any(block):
            return False
        envelope = amplitude_envelope(
            block,
            self.sample_rate,
            normalize="none",
            bandpass_center_hz=self.config.bandpass_center_hz,
            bandpass_width_hz=self.config.bandpass_width_hz,
            noise_floor_percentile=0.0,
        )
        if envelope.size == 0:
            return False
        p90 = float(np.percentile(envelope, 90))
        if p90 < self.config.activity_level:
            return False
        p50 = float(np.percentile(envelope, 50))
        if p50 >= self.config.activity_level:
            return True
        p20 = float(np.percentile(envelope, 20))
        return p90 >= self.config.activity_ratio * max(p20, 1e-9)

    def _push_preroll(self, block: np.ndarray) -> None:
        if self._max_preroll_samples <= 0:
            return
        saved = block.copy()
        self._preroll.append(saved)
        self._preroll_samples += saved.size
        while self._preroll_samples > self._max_preroll_samples and self._preroll:
            removed = self._preroll.popleft()
            self._preroll_samples -= removed.size

    def _append_recording(self, block: np.ndarray) -> None:
        self._recorded.append(block.copy())
        self.recorded_s += block.size / self.sample_rate

    def _maybe_finish(self) -> SnippetResult | None:
        if self.recorded_s >= self.config.max_duration_s:
            return self._finish("max-duration")
        if (
            self.seen_activity
            and
            self.recorded_s >= self.config.min_duration_s
            and self.quiet_s >= self.config.post_quiet_s
        ):
            return self._finish("trailing-quiet")
        return None

    def finish(self, reason: str = "manual-stop") -> SnippetResult:
        """Stop now and return the audio collected so far."""
        return self._finish(reason)

    def _finish(self, reason: str) -> SnippetResult:
        self.state = "done"
        if self._recorded:
            audio = np.concatenate(self._recorded).astype(np.float32, copy=False)
        else:
            audio = np.zeros(0, dtype=np.float32)
        return SnippetResult(audio=audio, reason=reason, duration_s=self.recorded_s)
