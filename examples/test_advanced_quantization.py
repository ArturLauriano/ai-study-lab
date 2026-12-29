import unittest
from advanced_quantization import gptq_toy, awq_toy, qat_toy, dot

class AdvancedTests(unittest.TestCase):
    def test_gptq(self):
        w,x,q1,e,h12,h22,w2,q2=gptq_toy()
        ref=[dot(w,a) for a in x]
        loss=lambda ws: sum((dot(ws,a)-r)**2 for a,r in zip(x,ref))
        self.assertAlmostEqual(w2,1.52)
        self.assertLess(loss([q1,w2]),loss([q1,w[1]]))

    def test_awq(self):
        original,rows=awq_toy()
        for _,wp,ap,*rest in rows:
            self.assertAlmostEqual(dot(wp,ap),original)
        self.assertLess(min(row[-1] for row in rows[1:]), rows[0][-1])

    def test_qat(self):
        *_,loss,grad,updated,after,newloss=qat_toy()
        self.assertLess(newloss,loss)

