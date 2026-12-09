"""A waveguide's resonance is its fitted line's centre, confirmed to the operator's goal by the fit's interval."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.nodes.waveguide_frequency_calibration.adaptive import MAX_EXPOSURES, Neighbours, refine_peak


CENTER, WIDTH = 133.4, 7.


def line(f, offset=0.):
    return offset + 1000*np.exp(-.5*((np.asarray(f, dtype=float)-CENTER)/WIDTH)**2)


class AdaptiveRefinement(unittest.TestCase):
    def run_peak(self, mode, tol, *, offset=0., noise=4., quantum=1, coarse=None, broken=()):
        frequencies = np.arange(100, 191, 2)
        rng = np.random.default_rng(42)
        visited = []
        def expose(f):
            visited.append(f)
            return 0. if f in broken else line(f, offset) + rng.normal(0, noise)
        result = refine_peak(frequencies, line(frequencies, offset) if coarse is None else coarse, expose, mode=mode,
                             tolerance=tol, quantum_hz=quantum)
        self.assertEqual(result["exposures"], len(visited))
        self.assertLessEqual(len(visited), MAX_EXPOSURES)
        self.assertTrue(all(f % quantum == 0 for f in visited))
        if result["measured_peak_hz"] is not None:
            self.assertEqual(result["measured_peak_hz"] % quantum, 0)
        return result

    def test_frequency_radius_includes_true_peak(self):
        result = self.run_peak("frequency", 3)
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(abs(result["measured_peak_hz"]-CENTER), result["frequency_error_bound_hz"])
        self.assertLessEqual(result["frequency_error_bound_hz"], 3)

    def test_brightness_loss_is_relative_to_the_lines_height_not_its_offset(self):
        result = self.run_peak("intensity", 3)
        self.assertTrue(result["converged"], result)
        true_loss = 100*(1-np.exp(-.5*((result["measured_peak_hz"]-CENTER)/WIDTH)**2))
        self.assertLessEqual(true_loss, result["loss_bound_percent"])
        self.assertLessEqual(result["loss_bound_percent"], 3)
        with_glare = self.run_peak("intensity", 3, offset=1e5)
        self.assertAlmostEqual(result["loss_bound_percent"], with_glare["loss_bound_percent"], places=6)
        self.assertEqual(result["exposures"], with_glare["exposures"])

    def test_a_bright_asymmetric_line_is_fitted_about_its_top_and_meets_the_goal(self):
        # A steep side and a long tail, bright over its noise: the Gaussian misses the readings across the
        # design by far more than they scatter (a real run took the limit, 240, on 14 such sites).
        def skewed(f):
            f = np.asarray(f, dtype=float)
            return 1000*np.exp(-.5*((f-CENTER)/np.where(f < CENTER, 3., 12.))**2)
        frequencies = np.arange(100, 191, 2)
        top = np.arange(CENTER-3, CENTER+3, .001)
        peak = top[np.argmax(skewed(top))]
        for seed in range(3):
            rng = np.random.default_rng(seed)
            result = refine_peak(frequencies, skewed(frequencies), lambda f: float(skewed(f)) + rng.normal(0, 2),
                                 mode="intensity", tolerance=5)
            self.assertTrue(result["converged"], result)
            self.assertIn("not Gaussian", str(result["review"]))
            self.assertLessEqual(result["exposures"], MAX_EXPOSURES // 2)
            true_loss = 100*(1-float(skewed(result["measured_peak_hz"]))/float(skewed(peak)))
            self.assertLessEqual(true_loss, result["loss_bound_percent"])

    def test_a_clear_line_is_confirmed_on_the_first_look(self):
        result = self.run_peak("intensity", 20)
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(result["exposures"], 40)

    def test_a_goal_beyond_the_noise_takes_more_repeats_and_never_claims_success(self):
        noisy = self.run_peak("frequency", .01, noise=70)
        self.assertFalse(noisy["converged"])
        self.assertIn("Exposure limit", str(noisy["review"]))
        self.assertGreater(noisy["exposures"], len(noisy["frequencies_hz"]) * 4)
        self.assertGreater(noisy["frequency_error_bound_hz"], .01)
        self.assertIsNotNone(noisy["measured_peak_hz"])

    def test_a_setting_off_the_line_is_left_out_and_named(self):
        clean = self.run_peak("frequency", 3)
        broken = clean["frequencies_hz"][len(clean["frequencies_hz"]) // 2 + 1]
        result = self.run_peak("frequency", 3, broken=(broken,))
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(abs(result["measured_peak_hz"]-CENTER), result["frequency_error_bound_hz"])
        self.assertIn(f"{broken} Hz", str(result["review"]))

    def test_one_coarse_frame_of_another_tone_does_not_move_the_design(self):
        frequencies = np.arange(100, 191, 2)
        coarse = line(frequencies)
        coarse[np.searchsorted(frequencies, 136)] = 0.
        result = self.run_peak("frequency", 3, coarse=coarse)
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(abs(result["measured_peak_hz"]-CENTER), 3)

    def test_a_line_broader_than_the_coarse_sweep_shows_is_still_found(self):
        # One noisy coarse sample makes the half maximum one step wide; the first fine settings then read
        # the flat top of a line twenty steps broad, and the design widens until it holds the line.
        frequencies = np.arange(1000, 3001, 20)
        broad = lambda f: 1000*np.exp(-.5*((np.asarray(f, dtype=float)-2003.)/200.)**2)
        coarse = broad(frequencies)
        coarse[50] += 800
        rng = np.random.default_rng(3)
        result = refine_peak(frequencies, coarse, lambda f: broad(f) + rng.normal(0, 4), mode="frequency", tolerance=10)
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(abs(result["measured_peak_hz"] - 2003), result["frequency_error_bound_hz"])

    def crosstalk_peak(self, centres, tolerance=10.):
        """Minimal cross-talk for the line at CENTER with other waveguides' lines (same height and width) at
        ``centres``: every exposure reads them all, with noise."""
        frequencies = np.arange(100, 191, 2)
        rng = np.random.default_rng(42)
        others = {}

        def expose(f):
            others.setdefault(f, []).append([line(f + CENTER - centre) + rng.normal(0, 4) for centre in centres])
            return line(f) + rng.normal(0, 4)
        neighbours = Neighbours(np.column_stack([line(frequencies + CENTER - centre) + rng.normal(0, 4, len(frequencies))
                                                 for centre in centres]), (1.,) * len(centres),
                                lambda hz, count: np.asarray(others[hz][:count]))
        return refine_peak(frequencies, line(frequencies), expose, mode="crosstalk", tolerance=tolerance,
                           crosstalk=neighbours)

    def test_minimal_crosstalk_finds_the_setting_where_the_others_light_least_for_this_ones(self):
        centres = (120., 150.)
        result = self.crosstalk_peak(centres)
        self.assertTrue(result["converged"], result)
        crosstalk = lambda f: max(line(f + CENTER - centre) for centre in centres) / line(f)
        # Equal lines either side: the least is midway between them, off this line's own centre.
        least = min(crosstalk(f) for f in np.arange(120., 150., .01))
        self.assertAlmostEqual(result["measured_peak_hz"], 135, delta=1)
        excess = 100 * (crosstalk(result["measured_peak_hz"]) / least - 1)
        self.assertLessEqual(excess, result["crosstalk_excess_bound_percent"])
        self.assertLessEqual(result["crosstalk_excess_bound_percent"], 10)

    def test_asymmetric_lines_meet_minimal_crosstalk_by_their_readings_within_few_exposures(self):
        # This site's line and its neighbours' have a steep side and a long tail: a Gaussian line for each put the
        # least short of where it is and never met the bound (a real run took the limit, 240, on most of 49 sites
        # and set them ~100 kHz short of their least, 2026-12-09). In kHz, so that the 1 Hz command increment
        # is as fine against the lines as a real card's.
        def skewed(f, centre=CENTER):
            f = np.asarray(f, dtype=float) / 1000
            return 1000*np.exp(-.5*((f-centre)/np.where(f < centre, 4., 10.))**2)
        frequencies = np.arange(100, 191, 1) * 1000
        for centres in ((115., 155.), (120., 150.), (125., 145.)):
            crosstalk = lambda f: max(float(skewed(f, centre)) for centre in centres) / float(skewed(f))
            least = min(crosstalk(f) for f in np.arange(125000., 150000., 1.))
            for seed in range(2):
                rng = np.random.default_rng(seed)
                others = {}

                def expose(f):
                    others.setdefault(f, []).append([float(skewed(f, centre)) + rng.normal(0, 2) for centre in centres])
                    return float(skewed(f)) + rng.normal(0, 2)
                coarse = np.column_stack([skewed(frequencies, centre) + rng.normal(0, 2, len(frequencies)) for centre in centres])
                neighbours = Neighbours(coarse, (1.,) * len(centres), lambda hz, count: np.asarray(others[hz][:count]))
                result = refine_peak(frequencies, skewed(frequencies) + rng.normal(0, 2, len(frequencies)), expose,
                                     mode="crosstalk", tolerance=10., crosstalk=neighbours)
                self.assertTrue(result["converged"], (centres, seed, result["review"]))
                self.assertLessEqual(result["exposures"], MAX_EXPOSURES // 2, (centres, seed))
                excess = 100 * (crosstalk(result["measured_peak_hz"]) / least - 1)
                self.assertLessEqual(excess, result["crosstalk_excess_bound_percent"], (centres, seed))
                self.assertLessEqual(result["crosstalk_excess_bound_percent"], 10)

    def test_with_no_measurable_crosstalk_the_setting_is_the_brightest(self):
        result = self.crosstalk_peak((30., 300.))
        self.assertTrue(result["converged"], result)
        self.assertAlmostEqual(result["measured_peak_hz"], CENTER, delta=2)

    def test_flat_and_boundary_responses_remain_unconfirmed(self):
        for curve in (lambda f: 1., lambda f: float(f)):
            grid = [100, 110, 120, 130, 140]
            result = refine_peak(grid, list(map(curve, grid)), curve, mode="frequency", tolerance=20)
            self.assertFalse(result["converged"])
            self.assertTrue(result["review"])


if __name__ == "__main__":
    unittest.main()
