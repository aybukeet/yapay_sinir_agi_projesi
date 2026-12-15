"""Sıfırdan CNN için Grad-CAM ve hata analizi yardımcıları.

Grad-CAM (Selvaraju vd., 2017), Gradio demosundaki ve PANNs tarafındaki (src/utils/gradcam.py)
yöntemle aynı:
    1. Seçilen sınıfın skorunun son evrişim bloğu çıktısına (features[-1]) göre gradyanı alınır.
    2. Her kanalın ağırlığı = gradyanların zaman-frekans ortalaması.
    3. CAM = ReLU(sum_k ağırlık_k * özellik_haritası_k), log-mel boyutuna büyütülür.

Not: features[-1] çıktısı 128x216 girdi için 8 (frekans) x 13 (zaman) hücredir; yani harita
zamanda ~0,37 sn, frekansta 16 mel bantlık çözünürlüktedir (PANNs'in 2 frekans hücresinden
daha ince, yine de kaba).
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.data.esc50 import get_split
from src.features.mel import HOP, SR
from src.models.cnn import SimpleCNN


def load_cnn(path, device="cpu"):
    m = SimpleCNN()
    m.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    return m.to(device).eval()


def fold_data(mels, meta, splits, tur):
    """Bir turun test kayıtlarını, o turun EĞİTİM istatistikleriyle normalize ederek döndürür."""
    pos = {f: i for i, f in enumerate(meta["filename"])}
    i_tr = np.array([pos[f] for f in get_split(splits, tur, "train")["filename"]])
    te = get_split(splits, tur, "test")
    i_te = np.array([pos[f] for f in te["filename"]])
    mean, std = float(mels[i_tr].mean()), float(mels[i_tr].std())
    X = torch.from_numpy((mels[i_te] - mean) / std).float().unsqueeze(1)
    return X, te["target"].to_numpy(), te["filename"].tolist(), mels[i_te]


@torch.no_grad()
def predict_probs(model, X, batch_size=128):
    device = next(model.parameters()).device
    return torch.cat([model(X[i:i + batch_size].to(device)).softmax(1).cpu()
                      for i in range(0, len(X), batch_size)]).numpy()


def cnn_gradcam(model, x, target=None):
    """x: (1, 1, F, T) normalize edilmiş girdi. Dönen: (cam (F, T) 0-1, tahmin, olasılıklar)."""
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    store = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: store.__setitem__("f", o))
    try:
        with torch.enable_grad():
            logits = model(x)
            f = store["f"]
            f.retain_grad()
            probs = logits.softmax(1)[0].detach().cpu().numpy()
            cls = int(logits.argmax(1)) if target is None else int(target)
            model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
    finally:
        h.remove()
    w = f.grad[0].mean(dim=(1, 2))
    cam = F.relu((w[:, None, None] * f[0].detach()).sum(0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    return cam, int(probs.argmax()), probs


def silence_share(cam, mel_db, thresh_db=-80.0):
    """CAM ağırlığının sessiz zaman dilimlerine düşen payı ve sessiz dilimlerin oranı.

    Sessiz dilim: o andaki en yüksek mel enerjisi thresh_db'nin altında (ESC-50'de
    5 sn'ye tamamlamak için eklenen dijital sessizlik -100 dB'dir).
    Model sessizliği kullanmıyorsa birinci değer ikinciden belirgin küçük olur.
    """
    silent = mel_db.max(axis=0) < thresh_db                 # (T,)
    col = cam.sum(axis=0)
    return float(col[silent].sum() / (col.sum() + 1e-8)), float(silent.mean())


def plot_cnn_examples(model, items, class_names, title=""):
    """items: [(x_norm (1,1,F,T), mel_db (F,T), gerçek_sınıf, dosya_adı), ...]

    Üst: log-mel. Alt: log-mel + Grad-CAM (tahmin edilen sınıf için).
    Düzen ve renkler PANNs görselleriyle (src/utils/gradcam.py) aynı.
    """
    import matplotlib.pyplot as plt
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.2), squeeze=False)
    for j, (x, mel, true, fname) in enumerate(items):
        cam, pred, probs = cnn_gradcam(model, x)
        ext = [0, mel.shape[1] * HOP / SR, 0, mel.shape[0]]
        axes[0, j].imshow(mel, origin="lower", aspect="auto", cmap="magma", extent=ext)
        axes[0, j].set_title(f"{fname}\ngerçek: {class_names[true]}", fontsize=8)
        axes[1, j].imshow(mel, origin="lower", aspect="auto", cmap="gray", extent=ext)
        axes[1, j].imshow(cam, origin="lower", aspect="auto", cmap="jet",
                          alpha=0.45, extent=ext, vmin=0, vmax=1)
        ok = "✓" if pred == true else "✗"
        axes[1, j].set_title(f"{ok} tahmin: {class_names[pred]} ({probs[pred]:.2f})",
                             fontsize=8, color="green" if pred == true else "red")
        for r in range(2):
            axes[r, j].set_xlabel("zaman (sn)", fontsize=7)
            axes[r, j].tick_params(labelsize=6)
            axes[r, j].set_ylabel("mel bant", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
