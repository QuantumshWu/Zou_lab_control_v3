"""Optical calibration against fixed spots with distinct frequency responses."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.nodes.waveguide_frequency_calibration.analysis import discover_sites, fit_scan_sites, measured_peak, site_signals


class WaveguideAnalysis(unittest.TestCase):
    def test_close_subpixel_centres_resolved_by_frequency_and_joint_frame_extraction(self):
        y, x = np.mgrid[:74, :116]
        hz = np.arange(27)
        centers = np.array([[44.3, 40.2], [46.4, 40.8], [48.3, 41.2]])
        psfs = [np.exp(-.5*(((x-cx)/1.45)**2 + ((y-cy)/1.3)**2)) for cx, cy in centers]
        peaks = np.array([5, 13, 21])
        traces = np.exp(-.5*((hz[:, None]-peaks)/1.4)**2) * [120, 90, 65]
        frames = (30 + sum(trace[:, None, None] * psf for trace, psf in zip(traces.T, psfs))
                  + np.random.default_rng(82).normal(0, .35, (len(hz), *x.shape)))
        # Waveguides about 2 px apart: the minimum spot separation says so.
        model = fit_scan_sites(np.ptp(frames, axis=0), frames.min(axis=0), hz, iter(frames),
                               min_distance_px=1, threshold_sigma=6, radius_px=2)
        self.assertEqual(model.review, [])
        np.testing.assert_allclose(model.sites, centers, atol=.18)
        recovered = np.stack([model.signals(frame) for frame in frames])
        np.testing.assert_equal(np.argmax(recovered, axis=0), peaks)
        # At another site's maximum the joint extraction has little cross-talk.
        normalized = recovered[peaks] / recovered.max(axis=0)
        np.testing.assert_allclose(normalized, np.eye(len(peaks)), atol=.04)

    def test_spatially_coincident_optical_profiles_are_one_site(self):
        yy, xx = np.mgrid[:39, :53]
        hz = np.arange(19)
        psf = np.exp(-((xx - 21.4)**2 + (yy - 18.5)**2)/4.)
        two = np.exp(-.5*((hz-4)/1.2)**2) + .78*np.exp(-.5*((hz-14)/1.2)**2)
        frames = 30 + 90 * two[:, None, None] * psf
        fit = fit_scan_sites(np.ptp(frames, axis=0), frames.min(axis=0), hz, frames,
                             min_distance_px=4, threshold_sigma=5, radius_px=2)
        # One optical centre is one site, measured like any other: its curve holds both lines.
        np.testing.assert_allclose(fit.sites, [(21.4, 18.5)], atol=.01)
        self.assertEqual(fit.site_review, [[]])
        curve = np.array([fit.signals(frame)[0] for frame in frames])
        self.assertEqual(measured_peak(hz, curve)[0], 4)

    def test_raw_mono8_saturation_blocks_only_the_modulating_spot_core(self):
        yy, xx = np.mgrid[:40, :56]
        hz = np.arange(18)
        left = np.exp(-((xx-23.)**2 + (yy-20.)**2)/3.)
        right = np.exp(-((xx-28.)**2 + (yy-21.)**2)/3.)
        traces = [np.exp(-.5*((hz-center)/1.3)**2)[:, None, None] for center in (4, 12)]
        frames = np.clip(20 + 340*traces[0]*left + 170*traces[1]*right, 0, 255).astype(np.uint8)
        frames[:, 3, 3] = 255  # static bright reflection outside the fitted region
        frames[:, 20, 28] = 255  # fixed defective pixel INSIDE the healthy spot's core
        fit = fit_scan_sites(np.ptp(frames, axis=0), frames.min(axis=0), hz, frames,
                             min_distance_px=5, threshold_sigma=5, radius_px=2)
        self.assertEqual(len(fit.sites), 2)
        self.assertIn('digital ceiling 255', ' '.join(fit.site_review[0]))
        self.assertEqual(fit.site_review[1], [])
        for frame in frames:
            fit.signals(frame)
        self.assertEqual(len(fit.site_review[0]), 1)
        self.assertEqual(fit.site_review[1], [])
        fine_frame = frames[12].copy()
        fine_frame[21, 28] = 255
        fit.signals(fine_frame)
        self.assertIn('digital ceiling 255', ' '.join(fit.site_review[1]))

    def test_dense_waveguide_facet_in_a_much_larger_field(self):
        y, x = np.mgrid[:110, :170]
        hz = np.arange(77)
        centers = [(73+.8*(j % 2)+2.5*i, 48.5+2.9*j) for j in range(3) for i in range(5)]
        frames = np.random.default_rng(227).normal(87., .85, (len(hz), *x.shape))
        for i, (cx, cy) in enumerate(centers):
            spatial = np.exp(-((x-cx)**2+(y-cy)**2)/(2*1.4**2))
            spectral = (55+4*(i % 9))*np.exp(-.5*((hz-3-5*i)/2.)**2)
            frames += spectral[:, None, None]*spatial
        fit = fit_scan_sites(np.ptp(frames, axis=0), frames.min(axis=0), hz, frames,
                             min_distance_px=2, threshold_sigma=5, radius_px=2)
        self.assertEqual(len(fit.sites), len(centers))
        self.assertFalse(fit.review)
        peaks = np.argmax([fit.signals(frame) for frame in frames], axis=0)
        for i, expected in enumerate(centers):
            differences = np.linalg.norm(np.asarray(fit.sites)-expected, axis=1)
            self.assertLess(differences.min(), .2)
            self.assertEqual(peaks[np.argmin(differences)], 3+5*i)

    def test_finds_dim_and_bright_modes_and_their_own_frequencies(self):
        rng = np.random.default_rng(1308)
        y, x = np.mgrid[:64, :80]
        frequencies = np.arange(41)
        sites = [(18, 31), (42, 38)]
        # A bright stationary reflection does not change as the tone sweeps past either site.
        frames = np.broadcast_to(15 + 100 * np.exp(-((x-60)**2 + (y-20)**2)/8),
                                 (len(frequencies), *x.shape)).copy()
        for (cx, cy), peak, counts in zip(sites, (8, 33), (80, 14)):
            spectrum = counts * np.exp(-0.5 * ((frequencies - peak) / 2)**2)
            frames += spectrum[:, None, None] * np.exp(-((x-cx)**2 + (y-cy)**2)/4)
        frames += rng.normal(0, 0.8, frames.shape)
        found = discover_sites(np.ptp(frames, axis=0), min_distance_px=6, threshold_sigma=6, radius_px=2)
        self.assertEqual(found, sites)
        spectra = np.stack([site_signals(frame, found, radius_px=2) for frame in frames])
        self.assertEqual([measured_peak(frequencies, curve) for curve in spectra.T], [(8, ""), (33, "")])

    def test_uniform_background_and_empty_discovery(self):
        frame = np.full((20, 22), 30, dtype=np.uint8)
        self.assertEqual(discover_sites(frame, min_distance_px=4, threshold_sigma=4), [])
        frame[8:11, 9:12] += 5
        np.testing.assert_equal(site_signals(frame, [(10, 9)], radius_px=1), [45])
        np.testing.assert_equal(site_signals(frame, [], radius_px=1), [])

    def test_only_measured_peak_frequencies_and_ambiguous_results(self):
        def peak(trace):
            return measured_peak(np.arange(len(trace)), trace)
        self.assertIn("boundary", peak([4, 2, 1])[1])
        self.assertIn("contrast", peak([20] * 3)[1])
        self.assertEqual(peak([2, 5, 5, 5, 3]), (2, "Flat maximum"))
        self.assertEqual(peak([1, 5, 2, 5, 1]), (1, "Multiple comparable peaks"))
        self.assertIn("Low contrast", peak([30, 31, 29, 32, 28, 30, 32, 29, 31, 30, 29])[1])
        with self.assertRaises(ValueError):
            peak([2, np.nan, 2])


if __name__ == "__main__":
    unittest.main()
