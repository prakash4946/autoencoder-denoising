import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from ae.data import make_patterns, add_noise
from ae.model import DenoisingAutoencoder, auroc
class TestAE(unittest.TestCase):
    def test_shapes_and_latent(self):
        ae=DenoisingAutoencoder(latent=8); X=np.random.default_rng(0).random((5,64))
        self.assertEqual(ae.encode(X).shape,(5,8)); self.assertEqual(ae.forward(X).shape,(5,64))
        self.assertTrue(np.all((ae.forward(X)>=0)&(ae.forward(X)<=1)))
    def test_training_reduces_denoising_mse(self):
        X,_=make_patterns(500,seed=1); rng=np.random.default_rng(0)
        Xn=add_noise(X,rng)
        ae=DenoisingAutoencoder(latent=12).fit(Xn,X,epochs=60)
        self.assertLess(np.mean((ae.forward(Xn)-X)**2),np.mean((Xn-X)**2))
    def test_auroc_extremes(self):
        self.assertEqual(auroc([2,3],[0,1]),1.0); self.assertEqual(auroc([0,1],[2,3]),0.0)
        self.assertAlmostEqual(auroc([1,1],[1,1]),0.5)
    def test_noise_changes_input(self):
        X,_=make_patterns(20,seed=0); Xn=add_noise(X,np.random.default_rng(0))
        self.assertFalse(np.allclose(X,Xn))
if __name__=="__main__": unittest.main()
