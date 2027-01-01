import unittest

import numpy as np
from scipy.signal import butter, filtfilt

from GRF.scripts.data_processing_utility import butter_lowpass_filter, extractData


class PlateFilterInputTests(unittest.TestCase):
    def test_missing_sample_is_reported_before_it_contaminates_the_signal(self):
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                signal = np.zeros(128)
                signal[42] = invalid
                with self.assertRaisesRegex(ValueError, "sample 42"):
                    butter_lowpass_filter(signal, 20, 2000, order=6)

    def test_plate_column_is_identified(self):
        for group in ("Force", "COP"):
            with self.subTest(group=group):
                plate = {group + "_" + axis: np.zeros(128) for axis in "XYZ"}
                plate[group + "_Y"][42] = np.nan
                with self.assertRaisesRegex(ValueError, group + "_Y at sample 42"):
                    extractData(plate, group)

    def test_index_is_relative_to_the_sample_axis(self):
        signal = np.zeros((3, 128))
        signal[2, 23] = np.inf
        with self.assertRaisesRegex(ValueError, r"sample 23\b"):
            butter_lowpass_filter(signal, 20, 2000)

    def test_scalar_has_no_sample_axis(self):
        with self.assertRaisesRegex(ValueError, "sample axis"):
            butter_lowpass_filter(1.0, 20, 2000)

    def test_short_trial_mentions_required_length(self):
        with self.assertRaisesRegex(ValueError, "at least 22"):
            butter_lowpass_filter([0.] * 21, 20, 2000, order=6)

    def test_valid_samples_match_scipy(self):
        b, a = butter(6, 20 / 1000, btype='low')
        for count in (22, 512):
            with self.subTest(count=count):
                signal = np.linspace(-1, 1, count)
                expected = filtfilt(b, a, signal)
                actual = butter_lowpass_filter(signal.tolist(), 20, 2000, order=6)
                np.testing.assert_allclose(actual, expected)
