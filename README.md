# GAN — generating 8×8 patterns in NumPy

## Problem
Implement adversarial training (generator vs discriminator) from
scratch and measure — distributionally, not by eyeballing — whether
the generator covers the data distribution's modes.

## Approach
- `src/gan/data.py`: **synthetic** 8×8 patterns with 4 known modes
  (top/bottom/left/right bar) + noise, so mode coverage is measurable.
- `src/gan/model.py`: MLP generator (latent 8→64→64→64, sigmoid) and
  discriminator/critic (64→64→64→1), hand-derived backprop through
  both networks, Adam, leaky ReLU, instance noise. The demo trains a
  **Wasserstein GAN** (linear critic, weight clipping, 5 critic steps
  per generator step): plain BCE adversarial training collapsed to a
  single mode in our runs, which the coverage metric exposed. BCE
  mode remains available via `loss="bce"`.
- Metrics: pixel mean/std (real vs generated), nearest-template MSE,
  per-mode coverage of 1000 samples, critic accuracy at the midpoint
  threshold (0.5 = indistinguishable).
- `src/gan/torch_model.py`: optional DCGAN skeleton, guarded, **not run**.

## How to run
```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "SYNTHETIC 8x8 patterns, 4 bar-position modes, no real images",
  "train_samples": 1600,
  "generated_samples": 1000,
  "loss_history": [
    {
      "epoch": 0,
      "d_loss": 0.0421,
      "g_loss": 0.0033
    },
    {
      "epoch": 50,
      "d_loss": -0.0198,
      "g_loss": 0.0081
    },
    {
      "epoch": 100,
      "d_loss": -0.0683,
      "g_loss": -0.0194
    },
    {
      "epoch": 150,
      "d_loss": -0.0616,
      "g_loss": -0.0193
    },
    {
      "epoch": 200,
      "d_loss": -0.0388,
      "g_loss": -0.0222
    },
    {
      "epoch": 250,
      "d_loss": -0.0353,
      "g_loss": -0.0216
    },
    {
      "epoch": 300,
      "d_loss": -0.044,
      "g_loss": -0.0234
    },
    {
      "epoch": 350,
      "d_loss": -0.0257,
      "g_loss": -0.0266
    },
    {
      "epoch": 400,
      "d_loss": -0.0271,
      "g_loss": -0.0213
    },
    {
      "epoch": 450,
      "d_loss": -0.0246,
      "g_loss": -0.0217
    },
    {
      "epoch": 500,
      "d_loss": -0.0272,
      "g_loss": -0.0377
    },
    {
      "epoch": 550,
      "d_loss": -0.03,
      "g_loss": -0.048
    },
    {
      "epoch": 599,
      "d_loss": -0.0122,
      "g_loss": -0.061
    }
  ],
  "real_pixel_mean": 0.278,
  "gen_pixel_mean": 0.281,
  "real_pixel_std": 0.3871,
  "gen_pixel_std": 0.3758,
  "mean_nearest_template_mse_real": 0.00251,
  "mean_nearest_template_mse_generated": 0.03628,
  "mode_coverage_generated": {
    "top_bar": 0.236,
    "bottom_bar": 0.272,
    "left_bar": 0.175,
    "right_bar": 0.317
  },
  "modes_covered_over_5pct": 4,
  "critic_accuracy_real_vs_gen_midpoint_threshold": 0.6255,
  "training": "Wasserstein GAN (linear critic, weight clipping, 5 critic steps); plain BCE collapsed to 1 mode in our runs",
  "note": "0.5 critic accuracy = indistinguishable; metrics are distributional, not image quality"
}
```

## Limitations
- 8×8 synthetic bars are not images; **no image-quality claim** is made.
- MLP GANs are prone to mode collapse — coverage metrics above show
  exactly how much of the 4-mode distribution was captured in this run.
- No FID/Inception score (meaningless at this scale).

## Scale-up requirements
PyTorch DCGAN/StyleGAN-class model, a real image dataset, GPU
training, and FID + human evaluation on held-out data.
