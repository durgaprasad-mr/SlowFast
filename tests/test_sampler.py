#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Regression tests for distributed sampler construction."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from torch.utils.data.distributed import DistributedSampler

from slowfast.datasets.utils import create_sampler


class CreateSamplerTest(unittest.TestCase):
    def test_distributed_sampler_respects_shuffle(self):
        dataset = list(range(8))
        cfg = SimpleNamespace(NUM_GPUS=2)
        # Use a real DistributedSampler without starting a process group.
        sampler_factory = partial(DistributedSampler, num_replicas=2, rank=0)
        with patch(
            "slowfast.datasets.utils.DistributedSampler", sampler_factory
        ):
            ordered = create_sampler(dataset, False, cfg)
            shuffled = create_sampler(dataset, True, cfg)

        self.assertFalse(ordered.shuffle)
        self.assertEqual(list(ordered), [0, 2, 4, 6])
        self.assertTrue(shuffled.shuffle)

    def test_single_gpu_uses_no_distributed_sampler(self):
        cfg = SimpleNamespace(NUM_GPUS=1)
        with patch("slowfast.datasets.utils.DistributedSampler") as sampler:
            self.assertIsNone(create_sampler([0, 1], False, cfg))
            sampler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
