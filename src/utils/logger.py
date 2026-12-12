"""TensorBoard yardımcısı ve results.csv kaydı (iki model de bunu kullanır).

Ortak kurallar (Proje planı -> TensorBoard ortak kuralları):

Klasör: runs/{model}/{deney}/{ayarlar}_fold{k}_seed{s}
    runs/cnn/data_ratio/ratio0.25_aug0_fold1_seed42
    runs/panns/baseline/freeze_partial_ratio1.0_fold3_seed42

Her epoch: loss/train, loss/val, acc/train, acc/val, f1_macro/val, lr
Koşu sonunda: add_hparams (HPARAMS sekmesi), confusion matrix (add_figure),
results/results.csv'ye her test koşulu için bir satır.

Kullanım:
    from src.utils.logger import RunLogger
    log = RunLogger(root=DRIVE, model="panns", experiment="baseline",
                    fold=1, seed=42, freeze="freeze_full")
    for epoch in range(n_epochs):
        ...
        log.log_epoch(epoch, train_loss, val_loss, train_acc, val_acc, val_f1, lr)
    log.log_confusion_matrix(y_true, y_pred, class_names)
    log.finish(test_results={None: m_clean, 20: m20, 10: m10, 0: m0},
               train_time_s=sure, n_params=n)
    # m_* = src.utils.metrics.compute_metrics(...) çıktısı
"""
import csv
import os

import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from src.utils.metrics import confusion_matrix_figure

MODELS = {"cnn", "panns"}
EXPERIMENTS = {"baseline", "data_ratio", "noise_aug", "ablation_aug", "ablation_mfcc"}
FREEZES = {"freeze_full", "freeze_partial", "finetune"}

CSV_COLUMNS = ["model", "freeze", "experiment", "ratio", "aug", "noise_aug",
               "feature", "fold", "seed", "test_snr", "accuracy",
               "precision_macro", "recall_macro", "f1_macro",
               "train_time_s", "n_params"]


def run_name(model, fold, seed, ratio=1.0, aug=0, noise_aug=0, feature="mel",
             freeze=None):
    """Kurala uygun koşu adını üretir (klasörün son parçası)."""
    parts = []
    if model == "panns":
        parts.append(freeze)
    parts.append(f"ratio{ratio}")
    if model == "cnn":
        parts.append(f"aug{int(aug)}")
        if noise_aug:
            parts.append("noiseaug1")
        if feature != "mel":
            parts.append(feature)
    parts.append(f"fold{fold}_seed{seed}")
    return "_".join(parts)


class RunLogger:
    def __init__(self, root, model, experiment, fold, seed, ratio=1.0, aug=0,
                 noise_aug=0, feature="mel", freeze=None):
        assert model in MODELS, f"model {MODELS} içinden olmalı"
        assert experiment in EXPERIMENTS, f"deney {EXPERIMENTS} içinden olmalı"
        if model == "panns":
            assert freeze in FREEZES, f"PANNs için freeze {FREEZES} içinden olmalı"
        else:
            freeze = "none"

        self.root = root
        self.hparams = {
            "model": model, "freeze": freeze, "experiment": experiment,
            "ratio": float(ratio), "aug": int(aug), "noise_aug": int(noise_aug),
            "feature": feature, "fold": int(fold), "seed": int(seed),
        }
        name = run_name(model, fold, seed, ratio, aug, noise_aug, feature, freeze)
        self.log_dir = os.path.join(root, "runs", model, experiment, name)
        self.writer = SummaryWriter(self.log_dir)
        self.best_val_f1 = float("-inf")
        self.best_epoch = -1

    # ---- her epoch ----
    def log_epoch(self, epoch, train_loss, val_loss, train_acc, val_acc,
                  val_f1, lr):
        w = self.writer
        w.add_scalar("loss/train", train_loss, epoch)
        w.add_scalar("loss/val", val_loss, epoch)
        w.add_scalar("acc/train", train_acc, epoch)
        w.add_scalar("acc/val", val_acc, epoch)
        w.add_scalar("f1_macro/val", val_f1, epoch)
        w.add_scalar("lr", lr, epoch)
        w.flush()  # Colab kesilirse kayıt kaybolmasın
        improved = val_f1 > self.best_val_f1
        if improved:
            self.best_val_f1, self.best_epoch = val_f1, epoch
        return improved  # True ise checkpoint kaydedin (early stopping için)

    # ---- koşu sonu ----
    def log_confusion_matrix(self, y_true, y_pred, class_names=None,
                             tag="confusion_matrix/test"):
        fig = confusion_matrix_figure(y_true, y_pred, class_names,
                                      title=os.path.basename(self.log_dir))
        self.writer.add_figure(tag, fig)
        plt.close(fig)

    def finish(self, test_results, train_time_s, n_params):
        """test_results: {None: temiz, 20: ..., 10: ..., 0: ...} -> metrik sözlükleri.

        Deney 1/2 için yalnızca {None: m} vermek yeterli.
        """
        metrics = {"f1_macro/best_val": self.best_val_f1}
        for snr, m in test_results.items():
            key = "f1_macro/test" if snr is None else f"f1_macro/test_snr{snr}"
            metrics[key] = m["f1_macro"]
        self.writer.add_hparams(self.hparams, metrics, run_name=".")
        self.writer.close()

        rows = []
        for snr, m in test_results.items():
            row = dict(self.hparams)
            row.update({
                "test_snr": "clean" if snr is None else snr,
                "accuracy": round(m["accuracy"], 5),
                "precision_macro": round(m["precision_macro"], 5),
                "recall_macro": round(m["recall_macro"], 5),
                "f1_macro": round(m["f1_macro"], 5),
                "train_time_s": round(float(train_time_s), 1),
                "n_params": int(n_params),
            })
            rows.append(row)
        append_results(self.root, rows)
        return metrics


def append_results(root, rows):
    """results/results.csv'ye satır ekler; dosya yoksa başlıkla oluşturur."""
    path = os.path.join(root, "results", "results.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
