import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from music_attribution.attacks.budgeted import same_length_conv, project_budget, frequency_peak_db


class FIRContractTest(unittest.TestCase):
    def test_centered_identity_preserves_waveform_and_gradients(self):
        x = torch.linspace(-.7, .7, 64, requires_grad=True)
        kernel = torch.zeros(17); kernel[8] = 1
        output = same_length_conv(x, kernel)
        torch.testing.assert_close(output, x)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_final_grid_projection_enforces_each_budget(self):
        impulse = torch.zeros(17); impulse[8] = 1
        for budget in (0, 6, 12):
            delta = torch.linspace(-2, 2, 17)
            project_budget(delta, impulse, budget, n_fft=4096)
            self.assertLessEqual(frequency_peak_db((impulse + delta).numpy()), budget + 1e-5)
            self.assertTrue(np.isfinite(delta.numpy()).all())
