"""Preconditions for opening the holdout. No weights needed."""
import unittest

from .integrity import verify_history, check_coverage, KEY


class IntegrityTest(unittest.TestCase):
    """Earliest ties, missing records, wrong weights and wrong image sets."""

    def setUp(self) -> None:
        self.hist = [{"epoch":n,"step":150*n,KEY:v,"images_seen":600,"images_unique":600,
                      "order_sha256":"abc","weighted_points":2,"sampled_points":100}
                     for n,v in enumerate([.35,.4,.4],start=1)]

    def test_earliest(self) -> None:
        self.assertEqual(verify_history(self.hist,3,"all")["epoch"],2)

    def test_missing(self) -> None:
        with self.assertRaises(ValueError):
            verify_history(self.hist[1:],3,"base")
        self.hist[-1]["images_unique"]=599
        with self.assertRaises(ValueError):
            verify_history(self.hist,3,"base")

    def test_effect(self) -> None:
        self.hist[-1]["weighted_points"]=0
        with self.assertRaises(ValueError):
            verify_history(self.hist,3,"near")

    def test_coverage(self) -> None:
        check_coverage([701,702],[701,702])
        for bad in [[701,701],[601,602],[701],[]]:
            with self.assertRaises(ValueError):
                check_coverage(bad,[701,702])

