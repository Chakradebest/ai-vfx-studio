"""What a drone records about its flight, in the two formats that are common."""

import numpy as np
import pytest

from studio.calibration.autodetect import parse_record, real_scale
from studio.core.transforms import rotvec_to_matrix

T = np.arange(40.0)
TRACK = np.stack([60 * np.cos(T / 12), 45 * np.sin(T / 9), 30 + 8 * np.sin(T / 7)], 1)  # east, north, up in meters
LAT, LON = 10.0, 20.0  # an invented place


def degrees(track):
    r = 6371008.8
    return LAT + np.degrees(track[:, 1] / r), LON + np.degrees(track[:, 0] / (r * np.cos(np.radians(LAT))))


def record(style):
    la, lo = degrees(TRACK)
    out = []
    for i in range(len(T)):
        clock = f"{i + 1}\n00:00:{i:02d},000 --> 00:00:{i:02d},999\n"
        out.append(clock + (f"F/2.8, SS 320.00, ISO 100, EV 0, GPS ({lo[i]:.7f}, {la[i]:.7f}, 18), D 47.17m, H {TRACK[i, 2]:.2f}m, H.S 0.00m/s" if style == "old" else
                            f"<font size=\"28\">[iso : 100] [shutter : 1/320.0] [fnum : 280] [focal_len : 240] [latitude: {la[i]:.7f}] [longitude: {lo[i]:.7f}] [rel_alt: {TRACK[i, 2]:.3f} abs_alt: 90.0]</font>"))
    return "\n\n".join(out)


@pytest.mark.parametrize("style", ["old", "new"])
def test_flight_records_are_read_without_keeping_coordinates(style):
    r = parse_record(record(style))
    assert (r["iso"], r["aperture"], r["shutter"]) == (100, 2.8, 320)
    np.testing.assert_allclose(r["track"] - r["track"][0], (TRACK - TRACK[0]) , atol=0.05)
    assert np.abs(r["track"][:, :2]).max() < 200, "meters from the start, not a place on earth"
    assert parse_record("1\n00:00:00,000 --> 00:00:01,000\nHello") is None


def test_the_scene_gets_its_real_size_from_the_flight():
    rng = np.random.default_rng(1)
    times = np.arange(0, 39, 1 / 30)
    path = np.stack([np.interp(times, T, TRACK[:, k]) for k in range(3)], 1)
    rot = rotvec_to_matrix(np.array([[0.2, -0.4, 1.1]]))[0]
    solved = path @ rot / 7.3 + [4, 5, 6]
    r = real_scale(solved, times, {"time": T + 0.5, "track": TRACK + rng.normal(0, 1.0, TRACK.shape)})
    assert r["scale"] == pytest.approx(7.3, rel=0.03) and r["error_m"] < 3
    assert real_scale(solved, times, {"time": T, "track": rng.normal(0, 40, TRACK.shape)}) is None, "a record of another flight is refused"
    assert real_scale(solved, times, {"time": T, "track": TRACK * 0.01}) is None, "too little movement for satellites"
