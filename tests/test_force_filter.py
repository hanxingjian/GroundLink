import unittest

import numpy as np
from scipy.signal import butter, filtfilt

from GRF.scripts.data_processing_utility import extractData


class ForceFilterTests(unittest.TestCase):
    @staticmethod
    def plate(fs):
        time = np.arange(fs * 2) / fs
        return {
            'Force_X': np.sin(2 * np.pi * 15 * time),
            'Force_Y': np.sin(2 * np.pi * 32 * time),
            'Force_Z': np.full_like(time, 700.0),
        }

    def test_default_preserves_original_filter(self):
        channels = self.plate(2000)
        b, a = butter(6, 20 / 1000, btype='low')
        expected = np.column_stack([filtfilt(b, a, x) for x in channels.values()])
        np.testing.assert_allclose(extractData(channels, 'Force'), expected)

    def test_same_physical_cutoff_at_different_sample_rates(self):
        for fs in (1000, 2000):
            with self.subTest(fs=fs):
                channels = self.plate(fs)
                result = extractData(channels, 'Force', fs=fs, cutoff=20)
                middle = slice(fs // 2, -fs // 2)
                # At 1000 Hz, reusing the 2000 Hz coefficients would suppress 15 Hz.
                self.assertGreater(np.abs(result[middle, 0]).max(), 0.95)
                self.assertLess(np.abs(result[middle, 1]).max(), 0.01)
                np.testing.assert_allclose(result[middle, 2], 700, rtol=1e-5)

    def test_invalid_rates(self):
        for fs, cutoff in [(0, 20), (40, 20), (1000, -1), (1000, np.nan)]:
            with self.subTest(fs=fs, cutoff=cutoff):
                with self.assertRaisesRegex(ValueError, 'cutoff'):
                    extractData(self.plate(1000), 'Force', fs=fs, cutoff=cutoff)
