import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from GRF.train_smpl import Trainer, models, validation_loss


class ValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(validation_loss.clear)
        self.trainer = trainer = Trainer.__new__(Trainer)
        trainer.device = "cpu"
        trainer._iter_idx = 0
        trainer.ckp = Path(tmp.name) / "model.tar"
        trainer.model = models.DeepNetwork()
        trainer.validset = dict(poses=torch.randn(2, 8, 23, 3),
                                cop=torch.zeros(2, 8, 2, 3),
                                grf=torch.zeros(2, 8, 2, 3))

    def test_validation_uses_eval_and_preserves_frozen_weights(self):
        model = self.trainer.model
        frozen = next(model.parameters())
        frozen.requires_grad_(False)
        calls = []
        hook = model.register_forward_hook(
            lambda net, inputs, output: calls.append((net.training, torch.is_grad_enabled())))
        self.addCleanup(hook.remove)
        self.trainer._validation()
        self.assertEqual(calls, [(False, False)])
        self.assertTrue(model.training)
        self.assertFalse(frozen.requires_grad)
        self.assertTrue(self.trainer.ckp.exists())

    def test_restore_mode_on_error(self):
        model = self.trainer.model
        with patch.object(model, "GRFs", side_effect=RuntimeError("bad batch")):
            for mode in (True, False):
                model.train(mode)
                with self.assertRaisesRegex(RuntimeError, "bad batch"):
                    self.trainer._validation()
                self.assertEqual(model.training, mode)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
