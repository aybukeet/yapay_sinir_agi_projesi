"""PANNs ince ayar eğitim döngüsü (finetune / freeze_partial).

- Adam; yeni katman lr 0,001, ön eğitimli katmanlar lr 0,0001 (öneri formu)
- batch 32, en fazla 30 epoch, validation Macro F1 10 epoch artmazsa durur
- Karışık hassasiyet (AMP) ile T4'te hızlı eğitim
- Colab kesilirse kaldığı yerden devam: her SAVE_EVERY epoch'ta durum kaydı,
  en iyi model her iyileşmede ayrı dosyaya yazılır
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn

from src.models.panns import to_panns_sr
from src.training.linear_probe import set_seed
from src.utils.metrics import compute_metrics

SAVE_EVERY = 5


@torch.no_grad()
def predict(model, waves32, device, batch_size=64):
    """32 kHz dalga formlarından sınıf tahmini. Dönen: (tahminler, ortalama kayıp yok)."""
    model.eval()
    preds = []
    for i in range(0, len(waves32), batch_size):
        x = torch.from_numpy(waves32[i:i + batch_size]).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16,
                            enabled=device == "cuda"):
            preds.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def evaluate(model, waves32, y, device, loss_fn, batch_size=64):
    model.eval()
    losses, preds = [], []
    for i in range(0, len(waves32), batch_size):
        x = torch.from_numpy(waves32[i:i + batch_size]).to(device)
        t = torch.from_numpy(y[i:i + batch_size]).long().to(device)
        with torch.autocast(device_type=device, dtype=torch.float16,
                            enabled=device == "cuda"):
            logits = model(x)
        losses.append(loss_fn(logits.float(), t).item() * len(t))
        preds.append(logits.argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return sum(losses) / len(y), compute_metrics(y, pred)


def train_finetune(model, w_tr, y_tr, w_va, y_va, seed, device, ckpt_prefix,
                   logger=None, batch_size=32, max_epochs=30, patience=10):
    """Modeli eğitir, en iyi validation epoch'unun ağırlıklarıyla döner.

    w_tr, w_va: 32 kHz dalga formları (N, 160000) float32.
    ckpt_prefix: Drive'da '<klasör>/<koşu adı>' ; '_last.pt' ve '_best.pt' eklenir.
    Dönen: (model, eğitim süresi sn)
    """
    set_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.param_groups())
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    last_path, best_path = ckpt_prefix + "_last.pt", ckpt_prefix + "_best.pt"
    start_epoch, best_f1, wait, elapsed = 0, -1.0, 0, 0.0

    if os.path.exists(last_path):                     # Colab kesildiyse devam et
        s = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"])
        start_epoch, best_f1, wait, elapsed = s["epoch"] + 1, s["best_f1"], s["wait"], s["elapsed"]
        if logger is not None:
            logger.best_val_f1, logger.best_epoch = best_f1, s["best_epoch"]
        print(f"  Kaldığı yerden devam: epoch {start_epoch}, en iyi val F1 {best_f1:.3f}")

    t0 = time.time() - elapsed
    best_epoch = logger.best_epoch if logger is not None else -1
    for epoch in range(start_epoch, max_epochs):
        if wait >= patience:
            break
        model.train()
        perm = rng.permutation(len(w_tr))
        tr_loss, tr_correct = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = np.sort(perm[i:i + batch_size])
            x = torch.from_numpy(w_tr[idx]).to(device, non_blocking=True)
            t = torch.from_numpy(y_tr[idx]).long().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16,
                                enabled=device == "cuda"):
                logits = model(x)
                loss = loss_fn(logits.float(), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * len(idx)
            tr_correct += (logits.argmax(1) == t).sum().item()

        tr_loss /= len(w_tr)
        tr_acc = tr_correct / len(w_tr)
        va_loss, va_m = evaluate(model, w_va, y_va, device, loss_fn)
        if logger is not None:
            logger.log_epoch(epoch, tr_loss, va_loss, tr_acc, va_m["accuracy"],
                             va_m["f1_macro"], opt.param_groups[0]["lr"])
        if va_m["f1_macro"] > best_f1:
            best_f1, best_epoch, wait = va_m["f1_macro"], epoch, 0
            torch.save({k: v.half() if v.is_floating_point() else v
                        for k, v in model.state_dict().items()}, best_path)
        else:
            wait += 1
        print(f"  epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val F1 {va_m['f1_macro']:.3f} (en iyi {best_f1:.3f}) | "
              f"{time.time() - t0:.0f} sn")

        if (epoch + 1) % SAVE_EVERY == 0 and epoch + 1 < max_epochs and wait < patience:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "epoch": epoch,
                        "best_f1": best_f1, "best_epoch": best_epoch, "wait": wait,
                        "elapsed": time.time() - t0}, last_path)

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in best.items()})
    if os.path.exists(last_path):
        os.remove(last_path)
    return model, time.time() - t0


def predict_noisy(model, waves44, filenames, snr, device, add_test_noise):
    """Deney 3: gürültü 44,1 kHz sese eklenir, sonra 32 kHz'e çevrilir, sonra tahmin."""
    out = []
    for i in range(0, len(waves44), 64):
        batch = np.stack([add_test_noise(w, filenames[i + j], snr)
                          for j, w in enumerate(waves44[i:i + 64])])
        out.append(predict(model, to_panns_sr(batch).astype(np.float32), device))
    return np.concatenate(out)
