"""ESC-50 metadata okuma, kontrol ve fold bölünmesi.

Fold düzeni (her iki model için ortak):
    tur k:  test = fold k,  val = fold (k % 5) + 1,  train = kalan 3 fold
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_meta(esc_dir):
    """ESC-50 klasöründeki meta/esc50.csv dosyasını okur."""
    return pd.read_csv(Path(esc_dir) / "meta" / "esc50.csv")


def check_meta(meta):
    """Veri setinin beklenen yapıda olduğunu ve sınıf içi sızıntı olmadığını kontrol eder.

    Not: ESC-50'de 4 kaynak kayıt (src_file) farklı fold'lara dağılmıştır, ancak bunlar
    iki FARKLI sınıfa bölünmüştür (saat tik-takı/alarmı, tavuk/horoz). Aynı sınıf içinde
    sızıntı yoktur; bu yüzden kontrol (src_file, target) çifti üzerinden yapılır.
    """
    per_class = meta["target"].value_counts()
    per_fold = meta["fold"].value_counts().sort_index()
    leak = meta.groupby(["src_file", "target"])["fold"].nunique()
    cross_class = meta.groupby("src_file")["fold"].nunique()

    report = {
        "toplam_kayit": len(meta),
        "sinif_sayisi": meta["target"].nunique(),
        "sinif_basina_min": int(per_class.min()),
        "sinif_basina_max": int(per_class.max()),
        "fold_basina": per_fold.to_dict(),
        "sinif_ici_sizinti": int((leak > 1).sum()),
        "farkli_siniflarda_ortak_kaynak": int((cross_class > 1).sum()),
    }
    assert report["toplam_kayit"] == 2000, "Kayıt sayısı 2000 olmalı"
    assert report["sinif_sayisi"] == 50, "Sınıf sayısı 50 olmalı"
    assert report["sinif_basina_min"] == report["sinif_basina_max"] == 40, "Her sınıfta 40 kayıt olmalı"
    assert set(report["fold_basina"].values()) == {400}, "Her fold'da 400 kayıt olmalı"
    assert report["sinif_ici_sizinti"] == 0, "Sınıf içi sızıntı var!"
    return report


def make_splits(meta):
    """Her kaydın 5 turdaki rolünü (train/val/test) içeren tabloyu üretir."""
    splits = meta[["filename", "fold", "target", "category", "src_file"]].copy()
    for test_fold in range(1, 6):
        val_fold = test_fold % 5 + 1
        role = pd.Series("train", index=splits.index)
        role[splits["fold"] == test_fold] = "test"
        role[splits["fold"] == val_fold] = "val"
        splits[f"tur{test_fold}"] = role
    return splits


def get_split(splits, tur, role):
    """Bir turdaki train/val/test kayıtlarını döndürür. Örnek: get_split(splits, 1, 'train')."""
    if role not in ("train", "val", "test"):
        raise ValueError("role 'train', 'val' veya 'test' olmalı")
    return splits[splits[f"tur{tur}"] == role].reset_index(drop=True)


def train_subset(splits, tur, ratio, seed=42):
    """Deney 2: bir turun eğitim kayıtlarından sınıf başına tabakalı alt küme.

    - Her sınıftan aynı oranda kayıt seçilir (24 kayıttan %25 -> 6, %50 -> 12).
    - Alt kümeler İÇ İÇEDİR: %25'lik küme %50'nin, %50'lik küme %100'ün içindedir
      (her sınıf için tek bir karıştırma yapılır ve baştan kesilir).
    - Sonuç yalnızca (tur, seed) ile belirlenir; iki model aynı listeyi alır.
    - Doğrulama ve test kayıtlarına dokunulmaz.
    """
    if not 0 < ratio <= 1:
        raise ValueError("ratio 0 ile 1 arasında olmalı")
    train = get_split(splits, tur, "train")
    if ratio == 1:
        return train
    rng = np.random.default_rng([seed, tur])
    keep = []
    for target in sorted(train["target"].unique()):
        names = np.sort(train.loc[train["target"] == target, "filename"].to_numpy())
        names = rng.permutation(names)
        keep.extend(names[: int(round(len(names) * ratio))])
    return train[train["filename"].isin(keep)].reset_index(drop=True)
