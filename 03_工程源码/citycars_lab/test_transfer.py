# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Citycars course extension, December 2026. See README for provenance.
"""Check the actual trainable model, not just a separate inference object."""

import unittest

import torch
from rfdetr.config import SegmentationTrainConfig

from .models import MAIN, WEIGHTS, make_module


class TestTransfer(unittest.TestCase):
    """Only the exact COCO car classifier rows should be transferred."""

    @classmethod
    def setUpClass(cls) -> None:
        """Construct a model in the one-group training configuration."""
        cls.net = make_module(SegmentationTrainConfig(dataset_dir=str(MAIN)), "car").model
        cls.source = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"]

    def test_classifier_rows(self) -> None:
        """Foreground weight and bias must equal COCO row 3 in both classifiers."""
        for head in ("class_embed", "transformer.enc_out_class_embed.0"):
            for field in ("weight", "bias"):
                key = f"{head}.{field}"
                with self.subTest(key=key):
                    head_rows = self.net.state_dict()[key].cpu()
                    self.assertEqual(len(head_rows), 2)
                    self.assertTrue(torch.equal(head_rows[0], self.source[key][3]), key)

    def test_untouched_row(self) -> None:
        """Keep row 1 unchanged to reproduce the original controlled diagnosis."""
        for key in ("class_embed.weight", "class_embed.bias", "transformer.enc_out_class_embed.0.weight",
                    "transformer.enc_out_class_embed.0.bias"):
            with self.subTest(key=key):
                self.assertTrue(torch.equal(self.net.state_dict()[key][1].cpu(), self.source[key][1]))

