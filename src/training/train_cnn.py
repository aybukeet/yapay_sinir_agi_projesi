"""Sıfırdan CNN eğitim döngüsü (öneri formundaki ayarlar).

- Adam, lr 1e-3, weight decay 1e-4, batch 32, en fazla 60 epoch
- ReduceLROnPlateau (doğrulama kaybına göre), early stopping: doğrulama
  Macro F1'i 10 epoch iyileşmezse durur; en iyi epoch'un ağırlıkları kullanılır
- Normalizasyon (ortalama/std) yalnızca o turun EĞİTİM kayıtlarından hesaplanır
- aug=1: zaman kaydırma + SpecAugment (A1 ablasyonunda aug=0 ile karşılaştırılır)
- Kayıtlar Esma'nın ortak RunLogger'ı ile TensorBoard'a ve results.csv'ye yazılır

Kullanım (Colab):
    out = run_fold(mels, meta, splits, tur=1, seed=42, root=DRIVE, ckpt_dir=...,
                   noisy_mels={20: m20, 10: m10, 0: m0})
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn

from src.data.esc50 import get_split, train_subset
from src.models.cnn import SimpleCNN, count_params
from src.utils.logger import RunLogger
from src.utils.metrics import compute_metrics


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment(x, max_shift=40, time_mask=20, freq_mask=None):
    """Eğitim sırasında batch'e zaman kaydırma ve SpecAugment uygular.

    x: (B, 1, F, T), normalize edilmiş (maskeler 0 = ortalama ile doldurulur).
    freq_mask verilmezse bantların en fazla 1/8'i maskelenir (mel: 16/128, MFCC: 5/40);
    böylece A3'te artırmanın şiddeti özellik türüyle birlikte değişmez.
    """
    B, _, F, T = x.shape
    if freq_mask is None:
        freq_mask = F // 8
    x = x.clone()
    for i in range(B):
        x[i] = torch.roll(x[i], shifts=int(torch.randint(-max_shift, max_shift + 1, (1,))), dims=-1)
        t = int(torch.randint(0, time_mask + 1, (1,)))
        t0 = int(torch.randint(0, T - t + 1, (1,)))
        x[i, :, :, t0:t0 + t] = 0.0
        f = int(torch.randint(0, freq_mask + 1, (1,)))
        f0 = int(torch.randint(0, F - f + 1, (1,)))
        x[i, :, f0:f0 + f, :] = 0.0
    return x


def to_tensor(mels, idx, mean, std):
    """Seçilen kayıtları normalize edip (N, 1, F, T) tensöre çevirir.

    mean/std tek sayı (global) ya da (F, 1) dizisi (her bant/katsayı için ayrı) olabilir.
    """
    return torch.from_numpy((mels[idx] - mean) / std).float().unsqueeze(1)


@torch.no_grad()
def evaluate(model, X, y, device, loss_fn=None, batch_size=128):
    model.eval()
    logits = torch.cat([model(X[i:i + batch_size].to(device)).cpu()
                        for i in range(0, len(X), batch_size)])
    pred = logits.argmax(1).numpy()
    loss = loss_fn(logits, y).item() if loss_fn is not None else None
    return loss, compute_metrics(y.numpy(), pred), pred


def train_model(X_tr, y_tr, X_va, y_va, seed, device, logger=None, aug=1,
                batch_size=32, max_epochs=60, patience=10, lr=1e-3,
                weight_decay=1e-4, ckpt_path=None, X_tr_noisy=None, p_noise=0.5):
    """Modeli eğitir ve en iyi doğrulama epoch'unun ağırlıklarıyla döndürür.

    X_tr_noisy (A2): (K, N, 1, F, T) gürültülü kopyalar. Verilirse her örnek
    p_noise olasılıkla rastgele bir kopyayla değiştirilir.
    """
    set_seed(seed)
    model = SimpleCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    best_f1, best_state, wait = -1.0, None, 0
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(X_tr), generator=gen)
        tot_loss, correct = 0.0, 0
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            xb, yb = X_tr[b], y_tr[b]
            if X_tr_noisy is not None:
                use = torch.rand(len(b), generator=gen) < p_noise
                if use.any():
                    k = torch.randint(0, len(X_tr_noisy), (int(use.sum()),), generator=gen)
                    xb = xb.clone()
                    xb[use] = X_tr_noisy[k, b[use]]
            if aug:
                xb = augment(xb)
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(b)
            correct += (out.argmax(1) == yb).sum().item()
        train_loss, train_acc = tot_loss / len(X_tr), correct / len(X_tr)

        val_loss, m_val, _ = evaluate(model, X_va, y_va, device, loss_fn)
        sched.step(val_loss)
        cur_lr = opt.param_groups[0]["lr"]
        if logger is not None:
            logger.log_epoch(epoch, train_loss, val_loss, train_acc,
                             m_val["accuracy"], m_val["f1_macro"], cur_lr)

        if m_val["f1_macro"] > best_f1:
            best_f1, wait = m_val["f1_macro"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path:
                torch.save(best_state, ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, time.time() - t0, epoch + 1


def run_fold(mels, meta, splits, tur, seed, root, ckpt_dir=None, aug=1,
             ratio=1.0, noisy_mels=None, experiment="baseline", feature="mel",
             noise_aug=0, device=None, max_epochs=60, noise_aug_mels=None,
             norm="global"):
    """Bir turu baştan sona çalıştırır: eğit, temiz (+ gürültülü) test et, kaydet.

    mels: (2000, F, T) meta sırasıyla. noisy_mels: {20: dizi, 10: dizi, 0: dizi} (Deney 3).
    noise_aug_mels (A2): (K, 2000, F, T) eğitim için gürültülü kopyalar.
    norm: 'global' (tek ortalama/std, mel için) ya da 'per_band' (her satır ayrı, MFCC için).
    Dönen: {'clean': metrikler, 20: ..., 'epochs': n, 'train_time_s': sn, 'pred': test tahminleri}
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pos = {f: i for i, f in enumerate(meta["filename"])}
    idx = lambda df: np.array([pos[f] for f in df["filename"]])

    tr = train_subset(splits, tur, ratio, seed=42)      # Deney 2 listesi her zaman seed 42
    va, te = get_split(splits, tur, "val"), get_split(splits, tur, "test")
    i_tr, i_va, i_te = idx(tr), idx(va), idx(te)

    if norm == "per_band":                                            # sadece eğitim
        mean = mels[i_tr].mean(axis=(0, 2))[:, None]
        std = mels[i_tr].std(axis=(0, 2))[:, None]
    else:
        mean, std = float(mels[i_tr].mean()), float(mels[i_tr].std())
    X_tr, X_va, X_te = (to_tensor(mels, i, mean, std) for i in (i_tr, i_va, i_te))
    y_tr, y_va, y_te = (torch.from_numpy(meta["target"].to_numpy()[i]).long()
                        for i in (i_tr, i_va, i_te))

    logger = RunLogger(root=root, model="cnn", experiment=experiment, fold=tur,
                       seed=seed, ratio=ratio, aug=aug, noise_aug=noise_aug,
                       feature=feature)
    ckpt_path = None
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, os.path.basename(logger.log_dir) + "_best.pt")

    X_tr_noisy = None
    if noise_aug_mels is not None:
        X_tr_noisy = torch.stack([to_tensor(m, i_tr, mean, std) for m in noise_aug_mels])

    model, train_time, n_epochs = train_model(
        X_tr, y_tr, X_va, y_va, seed, device, logger=logger, aug=aug,
        max_epochs=max_epochs, ckpt_path=ckpt_path, X_tr_noisy=X_tr_noisy)

    _, m_clean, pred = evaluate(model, X_te, y_te, device)
    results = {None: m_clean}
    for snr, nm in (noisy_mels or {}).items():
        _, results[snr], _ = evaluate(model, to_tensor(nm, i_te, mean, std), y_te, device)

    names = meta.drop_duplicates("target").sort_values("target")["category"].tolist()
    logger.log_confusion_matrix(y_te.numpy(), pred, names)
    logger.finish(test_results=results, train_time_s=train_time,
                  n_params=count_params(model))

    out = {("clean" if k is None else k): v for k, v in results.items()}
    out.update(epochs=n_epochs, train_time_s=train_time, pred=pred,
               y_true=y_te.numpy(), test_files=te["filename"].tolist(),
               norm=(mean, std))
    return out
