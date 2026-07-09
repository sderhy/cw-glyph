"""Small CLI helper tests."""

from __future__ import annotations

from argparse import Namespace

from morse_char_recognizer.beam_decode import BeamConfig
from morse_char_recognizer.cli import _beam_config, _format_recording_label


def test_format_recording_label_is_one_cat_friendly_line():
    assert (
        _format_recording_label("20260708-223910", " Q CQ TOR DE EA2EXF ")
        == "20260708-223910 : Q CQ TOR DE EA2EXF\n"
    )


def test_beam_config_uses_cli_word_gap_units():
    args = Namespace(
        allowed_class_preset=None,
        allowed_classes=None,
        dot_dash_split=1.8,
        boundary_threshold=1.7,
        word_gap_units=4.0,
        local_unit=True,
        local_unit_split_gap_units=5.0,
    )

    config = _beam_config(args)

    assert isinstance(config, BeamConfig)
    assert config.word_gap_units == 4.0
    assert config.local_unit_split_gap_units == 5.0
