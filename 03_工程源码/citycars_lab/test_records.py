"""Protect reported unit conversions and language about uncertain results."""
import unittest
from .records import curve, conclusion, percentages


class TestRecords(unittest.TestCase):
    """All experiment files use fractions. Only displays convert to points."""

    def test_curve(self) -> None:
        rs=[{"epoch":1,"val/mAP_50_95":.4,"val/segm_mAP_50_95":.23,"step":150,"elapsed_s":30},
            {"epoch":2,"val/mAP_50_95":.5,"val/segm_mAP_50_95":.225,"step":300,"elapsed_s":60}]
        result=curve(rs)
        self.assertEqual(result["mask"],[23,22.5])
        self.assertEqual(result["box"],[40,50])
        self.assertIsNone(result["fraction"])

    def test_reference_scale(self) -> None:
        self.assertEqual(percentages({"AP":.12345,"TP":5}),{"AP":12.345,"TP":5})

    def test_includes_zero(self) -> None:
        text=conclusion({"interval":[-.015,.012],"estimate":.003})
        self.assertIn("覆盖",text)
        self.assertNotIn("显著",text)
        self.assertIn("高",conclusion({"interval":[.001,.013],"estimate":.008}))
        self.assertIn("低",conclusion({"interval":[-.003,-.0001],"estimate":-.001}))

