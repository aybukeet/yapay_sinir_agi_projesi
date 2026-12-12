"""PANNs CNN14: modeli kurma, ESC-50 seslerini yükleme, embedding çıkarma.

PANNs'ten yalnızca mimari (Cnn14 sınıfı) ve ağırlıklar alınır; eğitim
döngüsü bizimdir (src/training/).
"""
import os
import sys

import librosa
import numpy as np
import torch

ESC_SR = 44100      # ESC-50 orijinal örnekleme hızı
PANNS_SR = 32000    # CNN14'ün beklediği örnekleme hızı
CLIP_LEN = 5 * ESC_SR
EMB_DIM = 2048


def build_cnn14(ckpt_path=None, repo_dir="audioset_tagging_cnn", device="cuda"):
    """AudioSet ayarlarıyla CNN14'ü kurar ve (verildiyse) ağırlıkları yükler."""
    code_dir = os.path.join(repo_dir, "pytorch")
    if code_dir not in sys.path:
        sys.path.append(code_dir)
    from models import Cnn14

    model = Cnn14(sample_rate=PANNS_SR, window_size=1024, hop_size=320,
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_waveforms(audio_dir, filenames):
    """ESC-50 seslerini orijinal 44,1 kHz'de yükler -> (N, 220500) float32.

    Gürültü bu orijinal sese eklenir, yeniden örnekleme sonra yapılır.
    """
    waves = np.zeros((len(filenames), CLIP_LEN), dtype=np.float32)
    for i, f in enumerate(filenames):
        w, _ = librosa.load(os.path.join(audio_dir, f), sr=ESC_SR, mono=True)
        w = w[:CLIP_LEN]
        waves[i, :len(w)] = w
    return waves


def to_panns_sr(batch):
    """(B, 220500) 44,1 kHz -> (B, 160000) 32 kHz."""
    return librosa.resample(batch, orig_sr=ESC_SR, target_sr=PANNS_SR, axis=-1)


@torch.no_grad()
def extract_embeddings(model, waves, device="cuda", batch_size=32,
                       transform=None):
    """Her ses için CNN14'ün 2048 boyutlu embedding'ini çıkarır.

    transform(i, wav) verilirse her sese yeniden örneklemeden önce uygulanır
    (örn. Deney 3 için gürültü ekleme). i: sesin waves içindeki sırası.
    """
    model.eval()
    out = []
    for start in range(0, len(waves), batch_size):
        batch = waves[start:start + batch_size]
        if transform is not None:
            batch = np.stack([transform(start + j, w) for j, w in enumerate(batch)])
        x = torch.from_numpy(to_panns_sr(batch)).float().to(device)
        out.append(model(x)["embedding"].float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# İnce ayar için: CNN14 omurgası + 50 sınıflı yeni çıkış katmanı
# ---------------------------------------------------------------------------
import torch.nn as nn
import torch.nn.functional as F

BLOCKS = ["conv_block1", "conv_block2", "conv_block3",
          "conv_block4", "conv_block5", "conv_block6"]
# Kısmi dondurma (öneri formu): 6 bloğun ilk 3'ü + giriş BatchNorm'u donuk
PARTIAL_FROZEN = ["bn0", "conv_block1", "conv_block2", "conv_block3"]


class PannsClassifier(nn.Module):
    """CNN14 omurgası + yeni 50 sınıflı katman.

    İleri geçiş CNN14'ün kendi forward'ıyla aynıdır; tek farklar:
    - Log-mel ön ucu karışık hassasiyet (AMP) açıkken bile float32'de çalışır
      (float16'da log(0) -> -inf -> NaN oluşur).
    - Donuk bloklardan gradyan hesaplanmaz (hız ve bellek kazancı).
    - 527 sınıflı AudioSet çıkışı yerine 50 sınıflı self.head kullanılır.
    """

    def __init__(self, backbone, freeze="finetune", n_classes=50):
        super().__init__()
        assert freeze in ("finetune", "freeze_partial")
        self.bb = backbone
        self.head = nn.Linear(EMB_DIM, n_classes)
        self.freeze = freeze
        self.frozen = PARTIAL_FROZEN if freeze == "freeze_partial" else []
        for name in self.frozen:
            for p in getattr(self.bb, name).parameters():
                p.requires_grad = False
        for p in self.bb.fc_audioset.parameters():   # kullanılmıyor
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        for name in self.frozen:                      # donuk BatchNorm'lar sabit kalır
            getattr(self.bb, name).eval()
        return self

    def forward(self, wave, return_feature_map=False):
        bb, tr = self.bb, self.training
        with torch.autocast(device_type=wave.device.type, enabled=False):
            x = bb.spectrogram_extractor(wave.float())
            x = bb.logmel_extractor(x)                # (B, 1, T, 64)

        n_frozen_blocks = sum(b in self.frozen for b in BLOCKS)
        with torch.set_grad_enabled(torch.is_grad_enabled() and "bn0" not in self.frozen):
            x = bb.bn0(x.transpose(1, 3)).transpose(1, 3)
        if tr:
            x = bb.spec_augmenter(x)                  # SpecAugment (yalnızca eğitimde)

        for i, name in enumerate(BLOCKS):
            frozen = i < n_frozen_blocks
            with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
                pool = (1, 1) if name == "conv_block6" else (2, 2)
                x = getattr(bb, name)(x, pool_size=pool, pool_type="avg")
            if name == "conv_block6":
                fmap = x                              # Grad-CAM için son evrişim çıktısı
            x = F.dropout(x, p=0.2, training=tr)

        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        x = F.dropout(x, p=0.5, training=tr)
        x = F.relu_(bb.fc1(x))
        emb = F.dropout(x, p=0.5, training=tr)
        logits = self.head(emb)
        return (logits, fmap) if return_feature_map else logits

    def param_groups(self, lr_head=1e-3, lr_backbone=1e-4):
        """Öneri formu: yeni katman 0,001; ön eğitimli katmanlar 0,0001."""
        bb_params = [p for p in self.bb.parameters() if p.requires_grad]
        return [{"params": self.head.parameters(), "lr": lr_head},
                {"params": bb_params, "lr": lr_backbone}]

    def n_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
