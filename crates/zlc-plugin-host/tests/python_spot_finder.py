"""The core's spot finder (``zlc_plugin.fit.find_spots``) on a sweep rebuilt from a real waveguide run.

``waveguide_sweep_spots.npz`` holds what run waveguide_frequency_calibration-8 measured of its 23
distinct spots: each one's centre and widths refitted on the run's response image (sites 7 and 8
of that run were one spot found twice, 1.4 px apart: here one spot at their refitted centre) and
its coarse curve, the summed counts at each of the 801 sweep frequencies (frame 345 is the frame
the card played a wrong tone in). The sweep is drawn from them as the bench's Mono8 camera reads
it: read noise of 1.5 counts round a black level below zero, rounded and clipped at 0 and 255, so
most background pixels read exactly 0. The native helper (``ZLC_NATIVE_EXECUTABLE`` or a built
``zlc-desktop.exe``) answers the search.
"""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_plugin.fit import find_spots  # noqa: E402

FIXTURE = Path(__file__).with_name("waveguide_sweep_spots.npz")
#: Sites of the run whose peak flux is small: 45, 83 and 142 summed counts.
DIM_SITES = (17, 21, 22)
#: The run's sites 7 and 8: one spot, at its refitted centre in the frame's pixels.
DOUBLED_XY = (1293.15 - 1132, 698.23 - 579)


def _pixel_profile(centre, sigma, reach):
    """A unit-flux Gaussian averaged over each pixel of the ``(2 reach + 1)``-square patch round
    ``centre`` ``(x, y)``, and the patch's first pixel."""
    x0, y0 = int(round(centre[0])) - reach, int(round(centre[1])) - reach
    edges = lambda first, c, s: 0.5 * np.diff([math.erf((first + k - 0.5 - c) / (math.sqrt(2) * s)) for k in range(2 * reach + 2)])  # noqa: E731
    return np.outer(edges(y0, centre[1], sigma[1]), edges(x0, centre[0], sigma[0])), (x0, y0)


def sweep(*, spots=True, read=1.5, black=-1.0, seed=8):
    """The Mono8 sweep ``(801, 256, 312)`` and the fixture."""
    fixture = np.load(FIXTURE, allow_pickle=False)
    height, width = (int(v) for v in fixture["shape"])
    flux = np.maximum(fixture["flux"].astype(float), 0.0)
    profiles = [_pixel_profile(c, s, 7) for c, s in zip(fixture["centers_xy"], fixture["sigmas_xy"])]
    rng = np.random.default_rng(seed)
    frames = np.empty((len(flux), height, width), dtype=np.uint8)
    for t in range(len(flux)):
        light = np.full((height, width), black)
        if spots:
            for (profile, (x0, y0)), f in zip(profiles, flux[t]):
                light[y0:y0 + profile.shape[0], x0:x0 + profile.shape[1]] += f * profile
        light += rng.normal(0.0, read, light.shape)
        frames[t] = np.clip(np.round(light), 0, 255).astype(np.uint8)
    return frames, fixture


class SweepOfOneRun(unittest.TestCase):
    def test_each_of_the_23_spots_is_one_site_and_the_dim_ones_are_kept(self):
        frames, fixture = sweep()
        self.assertGreater(np.mean(frames == 0), 0.8)
        found = find_spots(frames, count_step=1, spot_sigma=1.2, detection_sigma=5.0)
        truth = fixture["centers_xy"]
        distance = np.hypot(*(found.centers_xy[:, None, :] - truth[None, :, :]).transpose(2, 0, 1))
        nearest = distance.argmin(axis=1)
        self.assertEqual(len(found.centers_xy), 23, f"{len(found.centers_xy)} sites: {found.centers_xy.round(2).tolist()}")
        self.assertEqual(sorted(nearest.tolist()), list(range(23)), "each spot is one site")
        self.assertLess(distance.min(axis=1).max(), 0.35)
        doubled = np.hypot(*(found.centers_xy - DOUBLED_XY).T)
        self.assertEqual(int(np.sum(doubled < 3.0)), 1, "the run's sites 7 and 8 are one site")
        sites = fixture["site"]
        for site in DIM_SITES:
            spot = int(np.flatnonzero(sites == site)[0])
            self.assertIn(spot, nearest.tolist(), f"dim site {site}")
        # Each site's brightest frame is its curve's peak (within the curve's own flat top).
        curves = fixture["flux"].astype(float)
        for site, spot in enumerate(nearest):
            frame = int(found.brightest_frame[site])
            self.assertGreaterEqual(curves[frame, spot], 0.8 * curves[:, spot].max(), f"site {sites[spot]}: frame {frame}")

    def test_noise_alone_is_no_site(self):
        frames, _ = sweep(spots=False)
        found = find_spots(frames, count_step=1, spot_sigma=1.2, detection_sigma=5.0)
        self.assertEqual(len(found.centers_xy), 0, found.centers_xy.round(2).tolist())

    def test_a_camera_quieter_than_one_count_reads_no_noise_as_a_site(self):
        # The bench's own black level: almost every background pixel is 0 in every frame.
        frames, _ = sweep(spots=False, read=0.3, black=0.0)
        self.assertGreater(np.mean(frames == 0), 0.9)
        found = find_spots(frames, count_step=1, spot_sigma=1.2, detection_sigma=5.0)
        self.assertEqual(len(found.centers_xy), 0, found.centers_xy.round(2).tolist())


if __name__ == "__main__":
    unittest.main()
