import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from gan.data import make_dataset, nearest_mode, TEMPLATES
from gan.model import Generator, Discriminator, GAN
class TestGAN(unittest.TestCase):
    def test_generator_output_range_shape(self):
        g=Generator(); out=g.forward(np.random.default_rng(0).normal(size=(7,8)))
        self.assertEqual(out.shape,(7,64)); self.assertTrue(np.all((out>0)&(out<1)))
    def test_discriminator_probability(self):
        d=Discriminator(); p=d.forward(np.random.default_rng(0).random((5,64)))
        self.assertEqual(p.shape,(5,1)); self.assertTrue(np.all((p>0)&(p<1)))
    def test_nearest_mode_recovers_templates(self):
        modes,dist=nearest_mode(TEMPLATES)
        self.assertEqual(modes.tolist(),[0,1,2,3]); self.assertTrue(np.all(dist<1e-9))
    def test_short_training_runs_and_samples(self):
        X,_=make_dataset(256,seed=0)
        gan=GAN().train(X,epochs=5,batch=64)
        self.assertEqual(gan.sample(10,np.random.default_rng(0)).shape,(10,64))
        self.assertTrue(all(np.isfinite(h["d_loss"]) for h in gan.history))
if __name__=="__main__": unittest.main()
