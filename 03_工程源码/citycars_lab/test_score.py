"""Verify saved inference integrity without inspecting scores."""
import json
from pathlib import Path
import tempfile
import unittest

from .protocol import sha256
from .score import load_cache


class TestCache(unittest.TestCase):
    """The manifest must account for blank images too."""

    def test_blank_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"A.jsonl"
            row={"image_id":701,"predictions":[]}
            p.write_text(json.dumps(row)+"\n",encoding="utf-8")
            info={"image_ids":[701],"count":0,"predictions_sha256":sha256(p)}
            self.assertEqual(load_cache(p,info,[701]),[])
            with self.assertRaises(ValueError):
                load_cache(p,info,[601])
            p.write_text(json.dumps(row)*2,encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cache(p,info,[701])

    def test_wrong_car(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"A.jsonl"
            row={"image_id":701,"predictions":[{"image_id":701,"category_id":3}]}
            p.write_text(json.dumps(row)+"\n",encoding="utf-8")
            info={"image_ids":[701],"count":1,"predictions_sha256":sha256(p)}
            with self.assertRaises(ValueError):
                load_cache(p,info,[701])

