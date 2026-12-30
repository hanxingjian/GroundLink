import unittest

import torch

from GRF.train_smpl import Dataset, split


def trial(start, frames):
    values = torch.arange(start, start + frames).reshape(frames, 1, 1)
    return {"poses": values, "CoP": values + 100, "GRF": values + 200}


class ShortTrialTests(unittest.TestCase):
    def test_mixed_trial_lengths(self):
        dataset = Dataset([trial(0, 3), trial(10, 4), trial(20, 8)])
        train, valid = split(dataset, ratio=0.9, window_length=4)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["poses"].flatten().tolist(), [20, 21, 22, 23])
        self.assertEqual([t["poses"].flatten().tolist() for t in train],
                         [[10, 11, 12, 13], [24, 25, 26, 27]])
        for sample in list(train) + list(valid):
            self.assertTrue(torch.equal(sample["CoP"], sample["poses"] + 100))
            self.assertTrue(torch.equal(sample["GRF"], sample["poses"] + 200))

    def test_short_tail_is_only_used_in_full_training_windows(self):
        train, valid = split(Dataset([trial(0, 6), trial(10, 9)]), 0.9, 4)
        windows = train.windowed(4, overlap=2)
        self.assertTrue(all(item["poses"].shape[0] == 4 for item in windows))
        held_out = set(valid[0]["poses"].flatten().tolist())
        self.assertTrue(all(held_out.isdisjoint(w["poses"].flatten().tolist()) for w in windows))

    def test_no_validation_window(self):
        for lengths in ([], [3], [4, 7]):
            with self.subTest(lengths=lengths):
                dataset = Dataset([trial(0, n) for n in lengths])
                with self.assertRaisesRegex(ValueError, "validation"):
                    split(dataset, 0.9, 4)
