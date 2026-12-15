"""Coordinate-conversion tests.

These matter more than anything else in the project: a rounding bug here
silently corrupts every label file and every trained model.
"""

from __future__ import annotations

import pytest

from app.utils.yolo import (
    PixelBox,
    YoloBox,
    parse_label_file,
    parse_label_line,
    pixel_to_yolo,
    yolo_to_pixel,
)


def test_pixel_to_yolo_centre_and_size():
    box = PixelBox(100, 50, 300, 250)
    yolo = pixel_to_yolo(box, class_id=0, image_width=1000, image_height=500)

    assert yolo.class_id == 0
    assert yolo.center_x == pytest.approx(0.2)   # (100+300)/2 / 1000
    assert yolo.center_y == pytest.approx(0.3)   # (50+250)/2  / 500
    assert yolo.width == pytest.approx(0.2)      # 200 / 1000
    assert yolo.height == pytest.approx(0.4)     # 200 / 500


def test_round_trip_preserves_pixels():
    """Pixel -> YOLO -> pixel must return the original box."""
    original = PixelBox(123.4, 56.7, 890.1, 432.9)
    yolo = pixel_to_yolo(original, 2, 1920, 1080)
    restored = yolo_to_pixel(yolo, 1920, 1080)

    assert restored.x1 == pytest.approx(original.x1, abs=1e-6)
    assert restored.y1 == pytest.approx(original.y1, abs=1e-6)
    assert restored.x2 == pytest.approx(original.x2, abs=1e-6)
    assert restored.y2 == pytest.approx(original.y2, abs=1e-6)


def test_round_trip_through_label_file_precision():
    """Serialising to 6 decimals must stay sub-pixel accurate on a 4K image."""
    original = PixelBox(1234.5, 678.25, 3456.75, 1999.5)
    line = pixel_to_yolo(original, 0, 3840, 2160).to_line()
    restored = yolo_to_pixel(parse_label_line(line), 3840, 2160)

    assert restored.x1 == pytest.approx(original.x1, abs=0.01)
    assert restored.y2 == pytest.approx(original.y2, abs=0.01)


def test_normalised_values_stay_within_unit_range():
    yolo = pixel_to_yolo(PixelBox(0, 0, 640, 480), 0, 640, 480)
    for value in (yolo.center_x, yolo.center_y, yolo.width, yolo.height):
        assert 0.0 <= value <= 1.0


def test_box_drawn_backwards_is_normalised():
    """Dragging right-to-left must still produce a valid box."""
    box = PixelBox(300, 250, 100, 50).normalised()
    assert (box.x1, box.y1, box.x2, box.y2) == (100, 50, 300, 250)


def test_box_is_clipped_to_image_bounds():
    box = PixelBox(-50, -20, 700, 600).clipped(640, 480)
    assert (box.x1, box.y1, box.x2, box.y2) == (0, 0, 640, 480)


def test_label_line_format():
    line = YoloBox(0, 0.523, 0.481, 0.21, 0.15).to_line()
    assert line == "0 0.523000 0.481000 0.210000 0.150000"


@pytest.mark.parametrize(
    "line,expected_error",
    [
        ("0 0.5 0.5 0.2", "expected 5 fields"),
        ("x 0.5 0.5 0.2 0.2", "class id is not an integer"),
        ("0 a b c d", "coordinates are not valid numbers"),
        ("-1 0.5 0.5 0.2 0.2", "negative class id"),
    ],
)
def test_malformed_lines_are_rejected(line, expected_error):
    with pytest.raises(ValueError, match=expected_error):
        parse_label_line(line)


def test_parse_label_file_reports_the_failing_line():
    text = "0 0.5 0.5 0.2 0.2\n\nbroken line\n1 0.1 0.1 0.05 0.05\n"
    parsed = parse_label_file(text)

    assert len(parsed) == 3
    assert parsed[0][2] is None
    assert parsed[1][0] == 3 and parsed[1][2] is not None  # line number preserved
    assert parsed[2][1].class_id == 1


def test_zero_size_image_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        pixel_to_yolo(PixelBox(0, 0, 10, 10), 0, 0, 100)
