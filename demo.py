"""Train denoising AE; report MSE before/after + anomaly AUROC."""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from ae.data import make_patterns, add_noise, make_anomalies, noise_sweep_levels
from ae.model import (DenoisingAutoencoder, auroc, interpolate_latent,
                      per_group_mse, denoising_by_noise_level, latent_statistics, compression_ratio)

def main():
    X,kinds=make_patterns(1400,seed=1); Xtr,Xte=X[:1100],X[1100:]; kinds_te=kinds[1100:]
    rng=np.random.default_rng(2)
    Xtr_noisy=add_noise(Xtr,rng); Xte_noisy=add_noise(Xte,rng)
    ae=DenoisingAutoencoder(latent=12).fit(Xtr_noisy,Xtr,epochs=120)
    recon=ae.forward(Xte_noisy)
    mse_noisy=float(np.mean((Xte_noisy-Xte)**2)); mse_denoised=float(np.mean((recon-Xte)**2))
    # anomaly score: reconstruction error on clean inputs
    err_normal=ae.reconstruction_error(Xte)
    err_anom=ae.reconstruction_error(make_anomalies(200,seed=9))
    results={"dataset":"SYNTHETIC 8x8 patterns (bars/cross/ring/blobs), Gaussian+salt noise",
      "n_train":len(Xtr),"n_test":len(Xte),"latent_dim":12,
      "train_mse_history":ae.history,
      "test_mse_noisy_input":round(mse_noisy,5),
      "test_mse_denoised":round(mse_denoised,5),
      "mse_reduction_pct":round(100*(1-mse_denoised/mse_noisy),2),
      "anomaly_auroc_recon_error":round(auroc(err_anom,err_normal),4),
      "mean_recon_error_normal":round(float(err_normal.mean()),5),
      "mean_recon_error_anomaly":round(float(err_anom.mean()),5),
      "denoised_mse_by_pattern_kind":per_group_mse(recon,Xte,kinds_te,
          ["vertical_bar","horizontal_bar","cross","ring","blobs"]),
      "compression_ratio":compression_ratio(64,12),
      "latent_statistics_test":latent_statistics(ae,Xte),
      "denoising_by_noise_level":denoising_by_noise_level(ae,Xte,add_noise,noise_sweep_levels()),
      "latent_interpolation_mean_pixel":[round(float(v),4) for v in
          interpolate_latent(ae,Xte[0],Xte[1])[1].mean(axis=1)]}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); return results
if __name__=="__main__": main()
