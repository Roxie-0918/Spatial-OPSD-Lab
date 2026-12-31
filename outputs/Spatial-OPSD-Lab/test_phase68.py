import unittest
import torch
from phase68_train import cosine, project_pair


class ProjectionTests(unittest.TestCase):
    def test_originals_used_on_both_sides(self):
        a=torch.tensor([1.,0.],dtype=torch.double)
        b=torch.tensor([-2.,1.],dtype=torch.double)
        u,v=project_pair(a,b)
        torch.testing.assert_close(u,torch.tensor([.2,.4],dtype=torch.double))
        torch.testing.assert_close(v,torch.tensor([0.,1.],dtype=torch.double))
        self.assertAlmostEqual(u.dot(b).item(),0)
        self.assertAlmostEqual(v.dot(a).item(),0)
        self.assertAlmostEqual(cosine(u,v),-cosine(a,b))
        self.assertGreater((u+v).dot(a).item(),0)
        self.assertGreater((u+v).dot(b).item(),0)

    def test_unchanged_and_zero(self):
        a=torch.tensor([1.,0.])
        for b in (torch.tensor([1.,2.]),torch.tensor([0.,1.]),torch.zeros(2)):
            u,v=project_pair(a,b)
            self.assertTrue(torch.equal(a,u) and torch.equal(b,v))
        self.assertIsNone(cosine(a,torch.zeros(2)))
        u,v=project_pair(a,-3*a)
        self.assertEqual((u.norm()+v.norm()).item(),0.)

    def test_symmetry_and_local_descent(self):
        rng=torch.Generator().manual_seed(42)
        for _ in range(100):
            a,b=torch.randn(2,13,generator=rng,dtype=torch.double)
            u,v=project_pair(a,b)
            w,z=project_pair(b,a)
            torch.testing.assert_close(u,z)
            torch.testing.assert_close(v,w)
            self.assertGreaterEqual(u.dot(v).item(),-1e-10)
            self.assertGreaterEqual((u+v).dot(a).item(),-1e-10)
            self.assertGreaterEqual((u+v).dot(b).item(),-1e-10)


if __name__=="__main__":
    unittest.main()
