"""Donuk PANNs (freeze_full): sabit embedding'ler üzerinde 50 sınıflı katman eğitimi.

Omurga hiç güncellenmediği için embedding'ler bir kez çıkarılır; eğitim
yalnızca 2048 -> 50 doğrusal katmanda yapılır ve dakikalar sürer.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from src.utils.metrics import compute_metrics


def fold_split(folds, k):
    """Planın fold tablosu: test = k, validation = k % 5 + 1, eğitim = kalanlar.

    folds: her sesin ESC-50 fold numarası (1-5). Boolean maskeler döner.
    """
    folds = np.asarray(folds)
    val_fold = k % 5 + 1
    test = folds == k
    val = folds == val_fold
    train = ~(test | val)
    return train, val, test, val_fold


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _epoch_eval(head, X, y, loss_fn):
    head.eval()
    with torch.no_grad():
        logits = head(X)
        loss = loss_fn(logits, y).item()
        pred = logits.argmax(1).cpu().numpy()
    m = compute_metrics(y.cpu().numpy(), pred)
    return loss, m


def train_head(X_tr, y_tr, X_va, y_va, seed, device="cuda", lr=1e-3,
               batch_size=32, max_epochs=30, patience=10, logger=None):
    """Doğrusal katmanı eğitir; validation Macro F1'e göre early stopping.

    Normalizasyon (ortalama, std) yalnızca eğitim fold'larından hesaplanır.
    Dönen: (en iyi katman, mean, std, eğitim süresi sn)
    """
    set_seed(seed)
    mean = X_tr.mean(0, keepdims=True)
    std = X_tr.std(0, keepdims=True) + 1e-6

    def prep(X):
        return torch.from_numpy((X - mean) / std).float().to(device)

    Xtr, Xva = prep(X_tr), prep(X_va)
    ytr = torch.from_numpy(y_tr).long().to(device)
    yva = torch.from_numpy(y_va).long().to(device)

    head = nn.Linear(X_tr.shape[1], 50).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best_state, best_f1, wait = None, -1.0, 0
    t0 = time.time()
    for epoch in range(max_epochs):
        head.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(head(Xtr[idx]), ytr[idx]).backward()
            opt.step()

        tr_loss, tr_m = _epoch_eval(head, Xtr, ytr, loss_fn)
        va_loss, va_m = _epoch_eval(head, Xva, yva, loss_fn)
        if logger is not None:
            logger.log_epoch(epoch, tr_loss, va_loss, tr_m["accuracy"],
                             va_m["accuracy"], va_m["f1_macro"],
                             opt.param_groups[0]["lr"])
        if va_m["f1_macro"] > best_f1:
            best_f1, best_state, wait = va_m["f1_macro"], copy.deepcopy(head.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    head.load_state_dict(best_state)
    return head, mean, std, time.time() - t0


def predict(head, X, mean, std, device="cuda"):
    head.eval()
    with torch.no_grad():
        x = torch.from_numpy((X - mean) / std).float().to(device)
        return head(x).argmax(1).cpu().numpy()
