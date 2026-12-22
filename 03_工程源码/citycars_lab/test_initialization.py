"""Fail if an initialization comparison changes any unrelated weight."""
import unittest
import torch

from .initialization import affected_rows, ALLOWED


class InitializationTest(unittest.TestCase):
    """A controlled four-tensor intervention."""

    def test_rows_only(self) -> None:
        state={k:torch.tensor([[0.,0.],[2.,2.]]) for k in ALLOWED}
        before={k:v.clone() for k,v in state.items()}
        for row in state.values():
            row[0].fill_(5.)
        self.assertEqual(set(affected_rows(before,state)),set(ALLOWED))
        state["class_embed.weight"][1].zero_()
        with self.assertRaises(ValueError):
            affected_rows(before,state)

    def test_unexpected(self) -> None:
        x={k:torch.ones(2) for k in ALLOWED}
        x["other"]=torch.zeros(3)
        with self.assertRaises(ValueError):
            affected_rows(x,{k:2*v if k!="other" else v+1 for k,v in x.items()})

