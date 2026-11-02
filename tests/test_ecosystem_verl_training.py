"""Opt-in real registered VERL components, full gradients and three-step training."""

import os
from pathlib import Path
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/training'))
from protocol_runtime import REAL_TORCH_PYTHON
EcosystemComparison = unittest.TestCase
SPEED_RATIO = False

def _enabled(name):
    return os.environ.get(name) == '1'

def _candidate_is_configured():
    # Runtime identity is verified inside each independent worker, before computation.
    return bool(os.environ.get('JITTOR_CANDIDATE_PYTHON'))

from _ecosystem_verl_training_harness import compare_training


@unittest.skipUnless(_enabled('JITTOR_ECOSYSTEM_VERL_TRAINING'), 'opt-in source-bound VERL training gate')
class EcosystemVERLTraining(EcosystemComparison):
    def setUp(self):
        super().setUp()
        self.assertTrue(REAL_TORCH_PYTHON, 'VERL requires an independent binary Torch interpreter')
        self.assertTrue(_candidate_is_configured(), 'VERL candidate interpreter must be configured; worker verifies the shim')
        self.device = os.environ.get('JITTOR_TEST_DEVICES', 'cpu')
        self.assertIn(self.device, ('cpu', 'cuda'))
        checkout, wheel = (os.environ.get(name, '') for name in ('JITTOR_VERL_UPSTREAM', 'JITTOR_VERL_WHEEL'))
        self.assertTrue(checkout and Path(checkout).is_dir(), 'JITTOR_VERL_UPSTREAM must name the clean pin')
        self.assertTrue(wheel and Path(wheel).is_file(), 'JITTOR_VERL_WHEEL must name the actual installed wheel')
        self.checkout, self.wheel = Path(checkout).resolve(), Path(wheel).resolve()

    def test_verl_ppo_gae_vanilla(self):
        compare_training(self, 'verl_ppo_gae_vanilla', self.checkout, self.wheel)

    def test_verl_distillation_k3(self):
        compare_training(self, 'verl_distillation_k3', self.checkout, self.wheel)
