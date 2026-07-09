"""Small CLI helper tests."""

from __future__ import annotations

from morse_char_recognizer.cli import _format_recording_label


def test_format_recording_label_is_one_cat_friendly_line():
    assert (
        _format_recording_label("20260708-223910", " Q CQ TOR DE EA2EXF ")
        == "20260708-223910 : Q CQ TOR DE EA2EXF\n"
    )
