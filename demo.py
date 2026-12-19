"""Train numpy GAN on 4-mode 8x8 patterns; report sample statistics,
discriminator accuracy and mode coverage. No image-quality claims."""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from gan.data import make_dataset, nearest_mode, MODES
from gan.model import GAN

def main():
    X,modes=make_dataset(1600,seed=1)
    gan=GAN(latent=8,hidden=64).train(X,epochs=600,batch=64,lr=0.001,instance_noise=0.1,loss='wasserstein')
    rng=np.random.default_rng(7)
    gen=gan.sample(1000,rng); real=X[:1000]
    gen_modes,gen_dist=nearest_mode(gen); real_modes,real_dist=nearest_mode(real)
    coverage={MODES[i]:round(float(np.mean(gen_modes==i)),4) for i in range(4)}
    d_real=gan.D.forward(real).ravel(); d_fake=gan.D.forward(gen).ravel()
    thr=(d_real.mean()+d_fake.mean())/2  # critic scores are unbounded
    d_acc=float((np.sum(d_real>thr)+np.sum(d_fake<thr))/(len(real)+len(gen)))
    results={"dataset":"SYNTHETIC 8x8 patterns, 4 bar-position modes, no real images",
      "train_samples":len(X),"generated_samples":len(gen),
      "loss_history":gan.history,
      "real_pixel_mean":round(float(real.mean()),4),"gen_pixel_mean":round(float(gen.mean()),4),
      "real_pixel_std":round(float(real.std()),4),"gen_pixel_std":round(float(gen.std()),4),
      "mean_nearest_template_mse_real":round(float(real_dist.mean()),5),
      "mean_nearest_template_mse_generated":round(float(gen_dist.mean()),5),
      "mode_coverage_generated":coverage,
      "modes_covered_over_5pct":int(sum(v>0.05 for v in coverage.values())),
      "critic_accuracy_real_vs_gen_midpoint_threshold":round(d_acc,4),
      "training":"Wasserstein GAN (linear critic, weight clipping, 5 critic steps); plain BCE collapsed to 1 mode in our runs",
      "note":"0.5 critic accuracy = indistinguishable; metrics are distributional, not image quality"}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); return results
if __name__=="__main__": main()
