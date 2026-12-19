# Denoising Autoencoder — manual backprop in NumPy

## Problem
Learn a compressed representation that reconstructs clean patterns
from noisy inputs, and check whether reconstruction error separates
normal patterns from anomalies.

## Approach
- `src/ae/data.py`: **synthetic** 8×8 patterns (bars, cross, ring,
  blobs) with shifts; Gaussian (σ=0.35) + salt noise.
- `src/ae/model.py`: MLP autoencoder 64→64→12 (latent)→64→64,
  ReLU/sigmoid, **hand-derived backprop** and Adam, trained to map
  noisy → clean. Anomaly score = reconstruction error; AUROC computed
  by the rank statistic.

## How to run
```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "SYNTHETIC 8x8 patterns (bars/cross/ring/blobs), Gaussian+salt noise",
  "n_train": 1100,
  "n_test": 300,
  "latent_dim": 12,
  "train_mse_history": [
    0.19463,
    0.0096,
    0.00552,
    0.00457,
    0.00399,
    0.00341,
    0.00288
  ],
  "test_mse_noisy_input": 0.07439,
  "test_mse_denoised": 0.00987,
  "mse_reduction_pct": 86.74,
  "anomaly_auroc_recon_error": 1.0,
  "mean_recon_error_normal": 0.00389,
  "mean_recon_error_anomaly": 0.33744,
  "denoised_mse_by_pattern_kind": {
    "vertical_bar": 0.0088,
    "horizontal_bar": 0.00949,
    "cross": 0.01085,
    "ring": 0.01302,
    "blobs": 0.00773
  },
  "compression_ratio": 5.33,
  "latent_statistics_test": {
    "latent_dim": 12,
    "mean_abs_activation": 2.2378,
    "per_dim_std": [
      2.3349,
      2.2181,
      2.2269,
      1.9869,
      3.2319,
      2.6613,
      2.8308,
      2.6095,
      2.0961,
      2.1332,
      2.8165,
      2.9818
    ],
    "dead_dimensions_std_below_0.01": 0
  },
  "denoising_by_noise_level": [
    {
      "sigma": 0.15,
      "salt": 0.02,
      "mse_noisy": 0.01881,
      "mse_denoised": 0.00426
    },
    {
      "sigma": 0.35,
      "salt": 0.05,
      "mse_noisy": 0.07339,
      "mse_denoised": 0.01123
    },
    {
      "sigma": 0.55,
      "salt": 0.1,
      "mse_noisy": 0.14835,
      "mse_denoised": 0.04378
    }
  ],
  "latent_interpolation_mean_pixel": [
    0.2377,
    0.2034,
    0.1891,
    0.2313,
    0.2459
  ]
}
```

## Limitations
- Tiny synthetic patterns; an MLP ignores spatial structure (a CNN
  autoencoder / U-Net would be the real architecture).
- Anomaly AUROC here reflects how different the synthetic anomalies
  are, not real-world detection performance.

## Scale-up requirements
Real image data, convolutional encoder/decoder in PyTorch, perceptual
or SSIM losses, and calibration of anomaly thresholds on validation data.
