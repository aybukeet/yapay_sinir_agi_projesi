"""PANNs için Grad-CAM (son evrişim bloğu, conv_block6).

Grad-CAM (Selvaraju vd., 2017):
    1. Seçilen sınıfın skorunun son evrişim çıktısına göre gradyanı alınır.
    2. Her kanalın ağırlığı = gradyanların zaman-frekans ortalaması.
    3. CAM = ReLU(sum_k ağırlık_k * özellik_haritası_k), log-mel boyutuna büyütülür.

Not: CNN14'te conv_block6 çıktısı 5 sn için yaklaşık 15 (zaman) x 2 (frekans)
boyutunda. Yani harita zamanda ~0,33 sn, frekansta çok kaba çözünürlüklüdür;
raporda sınırlılık olarak belirtilmeli.
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def logmel(model, wave):
    """Modelin kendi log-mel'i (görselleştirme için). wave: (160000,) 32 kHz."""
    bb = model.bb
    with torch.no_grad():
        x = torch.from_numpy(wave[None]).float().to(next(model.parameters()).device)
        x = bb.logmel_extractor(bb.spectrogram_extractor(x))
    return x[0, 0].cpu().numpy()            # (T, 64)


def gradcam(model, wave, target=None):
    """Tek bir ses için Grad-CAM.

    target None ise modelin tahmin ettiği sınıf kullanılır.
    Dönen: (cam (T, 64) 0-1 arası, tahmin, olasılıklar)
    """
    model.eval()
    device = next(model.parameters()).device
    x = torch.from_numpy(wave[None]).float().to(device)
    with torch.enable_grad():
        logits, fmap = model(x, return_feature_map=True)
        fmap.retain_grad()
        probs = logits.softmax(1)[0].detach().cpu().numpy()
        cls = int(logits.argmax(1)) if target is None else int(target)
        model.zero_grad(set_to_none=True)
        logits[0, cls].backward()
    grads = fmap.grad[0]                     # (C, t, f)
    weights = grads.mean(dim=(1, 2))         # (C,)
    cam = F.relu((weights[:, None, None] * fmap[0].detach()).sum(0))   # (t, f)
    T = logmel(model, wave).shape[0]
    cam = F.interpolate(cam[None, None], size=(T, 64), mode="bilinear",
                        align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy(), int(probs.argmax()), probs


def plot_examples(model, items, class_names, title="", hop_s=320 / 32000):
    """items: [(wave32, gerçek_sınıf, dosya_adı), ...] -> her biri için 2 panel.

    Üst: log-mel. Alt: log-mel + Grad-CAM (tahmin edilen sınıf için).
    """
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.2), squeeze=False)
    for j, (wave, true, fname) in enumerate(items):
        mel = logmel(model, wave)
        cam, pred, probs = gradcam(model, wave)
        ext = [0, mel.shape[0] * hop_s, 0, 64]
        axes[0, j].imshow(mel.T, origin="lower", aspect="auto", cmap="magma", extent=ext)
        axes[0, j].set_title(f"{fname}\ngerçek: {class_names[true]}", fontsize=8)
        axes[1, j].imshow(mel.T, origin="lower", aspect="auto", cmap="gray", extent=ext)
        axes[1, j].imshow(cam.T, origin="lower", aspect="auto", cmap="jet",
                          alpha=0.45, extent=ext, vmin=0, vmax=1)
        ok = "✓" if pred == true else "✗"
        axes[1, j].set_title(f"{ok} tahmin: {class_names[pred]} ({probs[pred]:.2f})",
                             fontsize=8, color="green" if pred == true else "red")
        for r in range(2):
            axes[r, j].set_xlabel("zaman (sn)", fontsize=7)
            axes[r, j].tick_params(labelsize=6)
        axes[0, j].set_ylabel("mel bant", fontsize=7)
        axes[1, j].set_ylabel("mel bant", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
