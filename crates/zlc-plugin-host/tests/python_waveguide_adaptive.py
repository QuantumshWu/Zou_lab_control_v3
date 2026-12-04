"""The two operator goals have different stopping conditions on real sampled curves."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.nodes.waveguide_frequency_calibration.adaptive import MAX_EXPOSURES, refine_peak


class AdaptiveRefinement(unittest.TestCase):
    def run_peak(self, mode, tol, *, offset=0., noise=0., quantum=1):
        frequencies = np.arange(100, 191, 10)
        signal = lambda f: 1000*np.exp(-.5*((f-133.4)/7)**2)
        rng = np.random.default_rng(42)
        visited = []
        def expose(f):
            visited.append(f)
            return offset + signal(f) + rng.normal(0, noise)
        result = refine_peak(frequencies, offset + signal(frequencies), expose, mode=mode,
                             tolerance=tol, quantum_hz=quantum)
        self.assertEqual(result["exposures"], len(visited))
        self.assertLessEqual(len(visited), MAX_EXPOSURES)
        self.assertIn(result["measured_peak_hz"], visited)
        self.assertTrue(all(f % quantum == 0 for f in visited))
        return result

    def test_frequency_radius_includes_true_peak_and_no_unsampled_recommendation(self):
        result = self.run_peak("frequency", 3, noise=4)
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(abs(result["measured_peak_hz"]-133.4), result["frequency_error_bound_hz"])
        self.assertLessEqual(result["frequency_error_bound_hz"], 3)

    def test_brightness_is_relative_to_net_light_at_the_peak(self):
        result = self.run_peak("intensity", 3)
        self.assertTrue(result["converged"], result)
        true_loss = 100*(1-np.exp(-.5*((result["measured_peak_hz"]-133.4)/7)**2))
        self.assertLessEqual(true_loss, result["loss_bound_percent"])
        self.assertLessEqual(result["loss_bound_percent"], 3)
        with_glare = self.run_peak("intensity", 3, offset=1e5)
        self.assertAlmostEqual(result["loss_bound_percent"], with_glare["loss_bound_percent"])
        self.assertEqual(result["exposures"], with_glare["exposures"])

    def test_finite_grid_and_noisy_camera_do_not_claim_success(self):
        grid = self.run_peak("intensity", .01, quantum=10)
        self.assertFalse(grid["converged"])
        self.assertIn("grid", str(grid["review"]))
        narrow = self.run_peak("frequency", .1)
        self.assertFalse(narrow["converged"])
        self.assertGreater(narrow["frequency_error_bound_hz"], .1)
        noisy = self.run_peak("intensity", .1, noise=70)
        self.assertFalse(noisy["converged"])
        self.assertGreater(noisy["exposures"], len(noisy["frequencies_hz"]))

    def test_flat_and_boundary_responses_remain_unconfirmed(self):
        for curve in (lambda f: 1., lambda f: float(f)):
            grid = [100, 110, 120, 130, 140]
            result = refine_peak(grid, list(map(curve, grid)), curve, mode="frequency", tolerance=20)
            self.assertFalse(result["converged"])
            self.assertTrue(result["review"])

    def test_a_bright_plateau_can_meet_the_intensity_goal_without_a_unique_peak_frequency(self):
        def plateau(f):
            return max(0., 1000 - 2*max(0, abs(f-130)-10)**2)
        x = list(range(90, 171, 10))
        counts = list(map(plateau, x))
        intensity = refine_peak(x, counts, plateau, mode="intensity", tolerance=2)
        frequency = refine_peak(x, counts, plateau, mode="frequency", tolerance=2)
        self.assertTrue(intensity["converged"])
        self.assertEqual(plateau(intensity["measured_peak_hz"]), 1000)
        self.assertFalse(frequency["converged"])

    def test_stepped_optical_response_does_not_pass_tight_loss_from_identical_nearby_commands(self):
        # Simulate an actuator that silently rounds commands to a coarser frequency.
        # The continuous peak falls between its settings and the target is unattainable.
        def signal(command):
            physical_hz = round(command/10)*10
            return 1000*np.exp(-.5*((physical_hz-133.4)/7)**2)
        x = list(range(100, 191, 10))
        result = refine_peak(x, list(map(signal, x)), signal, mode="intensity", tolerance=1.)
        self.assertFalse(result["converged"])


if __name__ == "__main__":
    unittest.main()
