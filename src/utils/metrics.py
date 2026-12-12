"""Metrik fonksiyonları (iki model de aynı fonksiyonları kullanır).

Ana metrik: Macro F1. Yanında accuracy, macro precision, macro recall
ve confusion matrix raporlanır.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

N_CLASSES = 50


def compute_metrics(y_true, y_pred):
    """Gerçek ve tahmin edilen sınıf indekslerinden metrikleri hesaplar.

    Dönen sözlük: accuracy, precision_macro, recall_macro, f1_macro.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(N_CLASSES),
        average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
    }


def confusion_matrix_figure(y_true, y_pred, class_names=None, normalize=True,
                            title="Confusion matrix"):
    """50x50 confusion matrix'i matplotlib figürü olarak döndürür.

    normalize=True: her satır o sınıfın kendi içinde oranlanır (satır toplamı 1).
    TensorBoard'a logger.log_confusion_matrix ile eklenir.
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(N_CLASSES))
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(N_CLASSES)
    names = class_names if class_names is not None else [str(i) for i in ticks]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.tight_layout()
    return fig
