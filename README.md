# GAN — generating 8×8 patterns in NumPy

## Problem
Implement adversarial training (generator vs discriminator) from
scratch and measure — distributionally, not by eyeballing — whether
the generator covers the data distribution's modes.

## Approach
- `src/gan/data.py`: **synthetic** 8×8 patterns with 4 known modes
  (top/bottom/left/right bar) + noise, so mode coverage is measurable.
- `src/gan/model.py`: MLP generator (latent 8→64→64→64, sigmoid) and
  discriminator (64→64→64→1), hand-derived backprop through both
  networks, Adam, label smoothing, alternating updates.
- Metrics: pixel mean/std (real vs generated), nearest-template MSE,
  per-mode coverage of 1000 samples, discriminator accuracy
  (0.5 = indistinguishable).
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
      "d_loss": 1.4831,
      "g_loss": 0.6275
    },
    {
      "epoch": 50,
      "d_loss": 0.4455,
      "g_loss": 2.5532
    },
    {
      "epoch": 100,
      "d_loss": 0.3723,
      "g_loss": 3.8708
    },
    {
      "epoch": 150,
      "d_loss": 0.3409,
      "g_loss": 5.0627
    },
    {
      "epoch": 200,
      "d_loss": 0.3379,
      "g_loss": 5.7291
    },
    {
      "epoch": 250,
      "d_loss": 0.3457,
      "g_loss": 5.4559
    },
    {
      "epoch": 300,
      "d_loss": 0.3323,
      "g_loss": 6.8658
    },
    {
      "epoch": 350,
      "d_loss": 0.3358,
      "g_loss": 6.1223
    },
    {
      "epoch": 400,
      "d_loss": 0.3329,
      "g_loss": 7.1613
    },
    {
      "epoch": 450,
      "d_loss": 0.3306,
      "g_loss": 8.1511
    },
    {
      "epoch": 500,
      "d_loss": 0.334,
      "g_loss": 5.9737
    },
    {
      "epoch": 550,
      "d_loss": 0.3282,
      "g_loss": 7.7561
    },
    {
      "epoch": 599,
      "d_loss": 0.3289,
      "g_loss": 7.7379
    }
  ],
  "real_pixel_mean": 0.278,
  "gen_pixel_mean": 0.3012,
  "real_pixel_std": 0.3871,
  "gen_pixel_std": 0.4542,
  "mean_nearest_template_mse_real": 0.00251,
  "mean_nearest_template_mse_generated": 0.15765,
  "mode_coverage_generated": {
    "top_bar": 0.0,
    "bottom_bar": 0.0,
    "left_bar": 0.0,
    "right_bar": 1.0
  },
  "modes_covered_over_5pct": 1,
  "discriminator_accuracy_real_vs_gen": 1.0,
  "note": "0.5 discriminator accuracy = indistinguishable; metrics are distributional, not image quality"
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
