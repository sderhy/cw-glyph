"""Streaming Morse decoder built on the offline beam/timing pipeline.

The streaming strategy is *re-decode the uncommitted window*:

- audio is appended to a rolling buffer holding only not-yet-committed samples;
- every ``update_interval_s`` of new audio, the whole buffer goes through the
  same carrier estimate + hysteresis detection + beam decode as the offline
  path (the decoder runs orders of magnitude faster than real time, so
  re-decoding a bounded window is cheap);
- decoded characters are committed only up to the last confirmed word gap that
  is older than ``tail_guard_s``, then the committed audio is dropped from the
  buffer.

Committing only at word gaps keeps the streaming output equal to the offline
decode of each inter-gap span: the beam DP never regroups elements across a
gap that wide, so cutting there does not change its choices.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .beam_decode import BeamConfig, beam_decode_regions_local_units
from .features import amplitude_envelope
from .live import estimate_carrier_hz
from .segment import Region, SegmentConfig, detect_active_regions, estimate_unit_samples


@dataclass(frozen=True)
class StreamConfig:
    """Streaming-specific knobs; signal knobs live in SegmentConfig/BeamConfig."""

    update_interval_s: float = 0.5  # how much new audio triggers a re-decode
    tail_guard_s: float = 0.8  # never commit within this of the buffer end
    commit_gap_units: float = 5.0  # gap (dit units) treated as a safe cut point
    max_buffer_s: float = 30.0  # force a cut when the buffer grows past this
    min_buffer_s: float = 1.5  # do nothing until this much audio exists
    min_elements: int = 5  # need this many elements for a trustworthy unit
    carrier_f_min: float = 400.0
    carrier_f_max: float = 900.0
    carrier_history: int = 15  # median-smooth the carrier over recent updates
    unit_history: int = 15  # median-smooth the unit over recent updates
    squelch_ratio: float = 6.0  # p90/p20 envelope contrast gate; 0 disables
    idle_keep_s: float = 2.0  # audio kept when the buffer holds no elements
    warmup_updates: int = 12  # unit re-estimations required before committing


@dataclass
class StreamState:
    """Mutable per-stream state, exposed for display and diagnostics."""

    committed: str = ""
    pending: str = ""
    center_hz: float | None = None
    unit_samples: int = 0
    total_samples: int = 0
    active: bool = False
    chunks: list[str] = field(default_factory=list)


class StreamingDecoder:
    """Feed mono float audio in arbitrary block sizes; read committed text out."""

    def __init__(
        self,
        sample_rate: int,
        *,
        stream_config: StreamConfig | None = None,
        segment_config: SegmentConfig | None = None,
        beam_config: BeamConfig | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = sample_rate
        self.stream_config = stream_config or StreamConfig()
        self.segment_config = segment_config or SegmentConfig(
            threshold_mode="hysteresis",
            threshold=0.22,
            hysteresis_low=0.12,
            bandpass_width_hz=100.0,
            min_keydown_ms=10.0,
            merge_gap_ms=8.0,
            min_unit_ms=35.0,
            max_unit_ms=140.0,
        )
        self.beam_config = beam_config or BeamConfig(dot_dash_split=1.8)
        self.state = StreamState()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._since_update = 0
        self._centers: deque[float] = deque(maxlen=self.stream_config.carrier_history)
        self._units: deque[int] = deque(maxlen=self.stream_config.unit_history)
        self._next_separator = ""

    @property
    def text(self) -> str:
        """Full display text: committed plus the still-revisable pending tail."""
        if self.state.committed and self.state.pending:
            return f"{self.state.committed} {self.state.pending}"
        return self.state.committed or self.state.pending

    def feed(self, samples: np.ndarray) -> str:
        """Append audio; return text newly committed by this call (often "")."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""
        self._buffer = np.concatenate([self._buffer, samples])
        self._since_update += samples.size
        self.state.total_samples += samples.size

        interval = int(self.stream_config.update_interval_s * self.sample_rate)
        if self._since_update < max(1, interval):
            return ""
        self._since_update = 0
        return self._update(final=False)

    def flush(self) -> str:
        """End of stream: decode and commit everything left in the buffer."""
        committed = self._update(final=True)
        self._buffer = np.zeros(0, dtype=np.float32)
        self.state.pending = ""
        return committed

    def _update(self, *, final: bool) -> str:
        config = self.stream_config
        if self._buffer.size < int(config.min_buffer_s * self.sample_rate) and not final:
            return ""

        regions, unit = self._detect()
        if not regions or unit <= 0:
            self.state.pending = ""
            self.state.active = False
            if not final:
                self._trim_idle()
            return ""
        self.state.active = True

        cut = len(regions) if final else self._commit_index(regions, unit)
        newly = self._commit(regions[:cut], unit) if cut > 0 else ""
        if final:
            self.state.pending = ""
        else:
            # Region coordinates may predate the trim below, but the decode only
            # uses durations and gaps, so it stays valid.
            self.state.pending = beam_decode_regions_local_units(
                regions[cut:],
                unit,
                self.sample_rate,
                self.segment_config,
                self.beam_config,
            )
        if 0 < cut < len(regions):
            boundary_gap = regions[cut].start - regions[cut - 1].end
            self._next_separator = " " if boundary_gap >= config.commit_gap_units * unit else ""
            self._drop_before(regions[cut].start, keep_units=2, unit=unit)
        elif cut == len(regions) and not final:
            # End-of-transmission commit: everything decoded, keep only the tail.
            self._next_separator = " "
            self._drop_before(self._buffer.size, keep_units=0, unit=unit)
            self._trim_idle()
        return newly

    def _detect(self) -> tuple[list[Region], int]:
        """Run carrier estimate + element detection on the current buffer."""
        if self._buffer.size == 0:
            return [], 0
        center_now = estimate_carrier_hz(
            self._buffer,
            self.sample_rate,
            self.stream_config.carrier_f_min,
            self.stream_config.carrier_f_max,
        )
        center = float(np.median(np.asarray([*self._centers, center_now], dtype=np.float32)))
        self.state.center_hz = center

        if self.stream_config.squelch_ratio > 0 and not self._passes_squelch(center):
            return [], 0

        segment_config = dataclasses.replace(self.segment_config, bandpass_center_hz=center)
        regions = detect_active_regions(self._buffer, self.sample_rate, segment_config)
        if len(regions) < self.stream_config.min_elements and not self._units:
            return regions, 0

        if len(regions) >= self.stream_config.min_elements:
            # Only an active buffer refines the carrier and unit histories, so
            # idle noise cannot drag the medians away.
            self._centers.append(center_now)
            unit = estimate_unit_samples(
                regions,
                self.sample_rate,
                min_unit_ms=segment_config.min_unit_ms or 35.0,
                max_unit_ms=segment_config.max_unit_ms,
                histogram_bin_ms=segment_config.unit_histogram_bin_ms,
            )
            if unit > 0:
                self._units.append(unit)
        unit = int(np.median(np.asarray(self._units))) if self._units else 0
        self.state.unit_samples = unit
        return regions, unit

    def _passes_squelch(self, center: float) -> bool:
        """Reject buffers whose envelope looks like noise (no keying contrast).

        Keying makes the envelope bimodal: p90 sits on the keyed level, p20 in
        the inter-element gaps, so their ratio is large (>=20 even at low SNR)
        while stationary noise stays near 3. No noise-floor subtraction here —
        it would zero p20 for signal and noise alike.
        """
        envelope = amplitude_envelope(
            self._buffer,
            self.sample_rate,
            normalize="none",
            bandpass_center_hz=center,
            bandpass_width_hz=self.segment_config.bandpass_width_hz,
            noise_floor_percentile=0.0,
        )
        if envelope.size == 0:
            return False
        p90 = float(np.percentile(envelope, 90))
        if p90 <= 1e-8:
            return False
        p20 = float(np.percentile(envelope, 20))
        return p90 >= self.stream_config.squelch_ratio * max(p20, 1e-9)

    def _commit_index(self, regions: list[Region], unit: int) -> int:
        """Index of the first region NOT to commit yet (0 = commit nothing)."""
        config = self.stream_config
        if len(self._units) < config.warmup_updates:
            # Early unit estimates come from few elements; committing with them
            # bakes decode errors into the first words. Wait until stable.
            return 0
        guard_end = self._buffer.size - int(config.tail_guard_s * self.sample_rate)
        commit_gap = config.commit_gap_units * unit

        best = 0
        for k in range(len(regions) - 1):
            if regions[k].end >= guard_end:
                break
            if regions[k + 1].start - regions[k].end >= commit_gap:
                best = k + 1
        # Transmission over: silence after the last element is itself a word gap.
        if regions[-1].end < guard_end and self._buffer.size - regions[-1].end >= commit_gap:
            best = len(regions)
        if best > 0:
            return best

        # No word gap: force a cut at the largest old gap once the buffer is huge.
        if self._buffer.size > int(config.max_buffer_s * self.sample_rate):
            gaps = [
                (regions[k + 1].start - regions[k].end, k + 1)
                for k in range(len(regions) - 1)
                if regions[k].end < guard_end
            ]
            if gaps:
                _gap, index = max(gaps)
                return index
        return 0

    def _commit(self, regions: list[Region], unit: int) -> str:
        text = beam_decode_regions_local_units(
            regions,
            unit,
            self.sample_rate,
            self.segment_config,
            self.beam_config,
        )
        if not text:
            return ""
        if self.state.committed:
            self.state.committed = f"{self.state.committed}{self._next_separator}{text}"
        else:
            self.state.committed = text
        self.state.chunks.append(text)
        return text

    def _drop_before(self, cut_sample: int, *, keep_units: int, unit: int) -> None:
        """Drop committed audio, keeping a small margin before the next element."""
        start = max(0, cut_sample - keep_units * max(unit, 1))
        self._buffer = self._buffer[start:]

    def _trim_idle(self) -> None:
        keep = int(self.stream_config.idle_keep_s * self.sample_rate)
        if self._buffer.size > keep:
            self._buffer = self._buffer[-keep:]


def replay_wav(
    audio: np.ndarray,
    sample_rate: int,
    *,
    block_ms: float = 250.0,
    stream_config: StreamConfig | None = None,
    segment_config: SegmentConfig | None = None,
    beam_config: BeamConfig | None = None,
) -> str:
    """Feed a full recording through StreamingDecoder in small blocks."""
    decoder = StreamingDecoder(
        sample_rate,
        stream_config=stream_config,
        segment_config=segment_config,
        beam_config=beam_config,
    )
    block = max(1, int(block_ms / 1000.0 * sample_rate))
    for start in range(0, len(audio), block):
        decoder.feed(audio[start : start + block])
    decoder.flush()
    return decoder.state.committed
