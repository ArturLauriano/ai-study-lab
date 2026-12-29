"""Testes de regressão dos exemplos da lousa."""
import unittest
from quantization import affine, symmetric, nonuniform, storage_bytes, X4, X3

class QuantizationTests(unittest.TestCase):
    def test_affine(self):
        s,z,q,h=affine(X4)
        self.assertAlmostEqual(s,.4)
        self.assertEqual(z,5)
        self.assertEqual(q,[0,3,6,8,15,6,3,10])
        for actual,expected in zip(h,[-2,-.8,.4,1.2,4,.4,-.8,2]):
            self.assertAlmostEqual(actual,expected)

    def test_symmetric(self):
        s,z,q,h=symmetric(X4)
        self.assertAlmostEqual(s,4/7)
        self.assertEqual(z,0)
        self.assertEqual(q,[-4,-1,1,2,7,1,-2,4])
        self.assertTrue(all(abs(a-b)<=s/2+1e-12 for a,b in zip(X4,h)))

    def test_codebook(self):
        a,u,d,q,h=nonuniform(X3)
        self.assertEqual(a,4)
        self.assertEqual(q,[1,2,5,7])
        self.assertEqual([len(row) for row in d],[8]*4)
        for actual,expected in zip(h,[-2,-.8,.6,4]):
            self.assertAlmostEqual(actual,expected)

    def test_storage(self):
        self.assertEqual(storage_bytes(32768,group_size=8)["total"],28*1024)
        self.assertEqual(storage_bytes(32768,group_size=64)["total"],int(17.5*1024))

    def test_zero_and_positive(self):
        for fn in (affine,symmetric):
            _,_,_,h=fn([0,0])
            self.assertEqual(h,[0,0])
            _,_,_,h=fn([2,4])
            self.assertAlmostEqual(h[-1],4)
        self.assertEqual(nonuniform([0,0])[-1],[0,0])
        for fn in (affine,symmetric,nonuniform):
            with self.assertRaises(ValueError):
                fn([])
if __name__ == "__main__":
    unittest.main()

