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
