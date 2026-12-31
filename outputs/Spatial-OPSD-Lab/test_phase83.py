"""KL direction and gradient checks on small distributions, CPU only."""
import unittest

import torch
from phase83_train import objective


class KLTests(unittest.TestCase):
    def test_direction_and_gradient(self):
        logits = torch.tensor([[2.,-1.,0.],[-4.,3.,1.]],dtype=torch.double,requires_grad=True)
        teacher = torch.tensor([[.4,.5,.1],[.7,.1,.2]],dtype=torch.double)
        s, t = logits.log_softmax(-1), teacher.log()
        fwd = objective(s,t,"forward")[0]
        rev = objective(s,t,"ordinary")[0]
        mixed = objective(s,t,"mixed")[0]
        self.assertEqual(fwd.shape, (2,))
        torch.testing.assert_close(fwd, (teacher*(t-s)).sum(-1))
        torch.testing.assert_close(rev, (s.exp()*(s-t)).sum(-1))
        torch.testing.assert_close(mixed, (fwd+rev)/2)
        def grad(x):
            return torch.autograd.grad(x.sum(),logits,retain_graph=True)[0]
        torch.testing.assert_close(grad(fwd), s.exp()-teacher)
        torch.testing.assert_close(grad(mixed), .5*(grad(fwd)+grad(rev)))

    def test_frozen_teacher_and_equality(self):
        logits = torch.tensor([[3.,-1.]],requires_grad=True).log_softmax(-1)
        for arm in ("ordinary","forward","mixed"):
            with self.assertRaises(ValueError):
                objective(logits,logits,arm)
            value = objective(logits,logits.detach(),arm)[0]
            self.assertEqual(value.item(),0.)


if __name__ == "__main__":
    unittest.main()
