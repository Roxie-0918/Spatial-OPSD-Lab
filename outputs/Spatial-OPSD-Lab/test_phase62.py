"""CPU-only checks of weighted token loss, gradient accumulation and static selectors."""
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import train_opsd_pilot as pilot
from phase62_gate import select


class GateTests(unittest.TestCase):
    def test_selection(self):
        root=Path(__file__).resolve().parent/"runs"
        train=(root/"nyu-128/train.jsonl").read_bytes()
        samples=[json.loads(s) for s in train.splitlines()]
        probe=root/"phase61-nyu-01"
        model=Path(json.loads((probe/"run.json").read_text(encoding="utf-8"))["model"])
        digest=hashlib.sha256(train).hexdigest()
        masks={gate:select(samples,digest,model,gate) for gate in ("uniform","depth","kl")}
        self.assertEqual([sum(w==4 for w in mask.values()) for mask in masks.values()],[0,25,25])
        self.assertNotEqual(masks["depth"],masks["kl"])
        self.assertRaises(ValueError,select,samples,"wrong",model,"kl")

    def test_accumulation(self):
        # 第一题两个 token，第二题一个 token。预期只提高第一题的首位置。
        for weights in (None,[1,1],[4,1]):
            model=torch.nn.Linear(1,1,bias=False,dtype=torch.float64)
            with torch.no_grad():
                model.weight.fill_(0.35)
            opt=torch.optim.SGD(model.parameters(),lr=0.01)
            teacher=torch.tensor([[0.0,0.0]],dtype=torch.float64).log_softmax(-1)
            def forward(model,x,trajectory):
                z=model.weight*x
                return torch.cat((z,-z),dim=-1).log_softmax(-1)
            x=torch.tensor([[0.1],[0.3],[0.2]],dtype=torch.float64)
            batch=[(s,None,torch.ones((1,len(s)),dtype=torch.long),{"response_ids":[1]*len(s)}) for s in (x[:2],x[2:])]
            token_loss=pilot.reverse_kl(forward(model,x,None),teacher)
            coeff=torch.tensor([weights[0] if weights else 1,1,1],dtype=torch.float64)
            expected=(coeff@token_loss)/coeff.sum()
            grad,=torch.autograd.grad(expected,model.weight)
            with patch.object(pilot,"teacher_score",return_value=teacher),patch.object(pilot,"token_log_distributions",forward):
                loss,norm,n,_=pilot.optimize_batch(batch,model,{},dict(model.named_parameters()),opt,(),weights)
            self.assertEqual(n,3)
            self.assertAlmostEqual(loss,expected.item(),places=10)
            self.assertAlmostEqual(norm,grad.abs().item(),places=10)
            self.assertAlmostEqual(model.weight.item(),0.35-.01*grad.item(),places=10)


if __name__=="__main__":
    unittest.main()
