"""Log-mel spektrogram çıkarımı (sıfırdan CNN için).

Ayarlar (öneri formundaki gibi):
    22.050 Hz, 5 sn, n_fft=1024, hop=512, 128 mel bant  ->  her kayıt (128, 216)

Spektrogramlar dB cinsinden, MUTLAK ölçekte (ref=1.0) kaydedilir. Normalizasyon
(ortalama/std) burada YAPILMAZ: veri sızıntısı olmasın diye her turda yalnızca o
turun eğitim fold'larından hesaplanır (bkz. normalization_stats).
"""
from pathlib import Path

import librosa
import numpy as np

SR = 22050
DURATION = 5.0
N_FFT = 1024
HOP = 512
N_MELS = 128
N_SAMPLES = int(SR * DURATION)                 # 110250
N_FRAMES = 1 + N_SAMPLES // HOP                # 216


def load_audio(path, sr=SR, snr_db=None):
    """Sesi mono olarak okur, sr'ye indirir ve tam 5 sn'ye sabitler.

    snr_db verilirse (Deney 3) gürültü ORİJİNAL 44,1 kHz sese src.data.noise.add_test_noise
    ile eklenir, SONRA yeniden örneklenir. Böylece CNN ve PANNs aynı gürültülü sesi görür.
    """
    if snr_db is None:
        y, _ = librosa.load(path, sr=sr, mono=True)
    else:
        from src.data.noise import add_test_noise
        y, orig_sr = librosa.load(path, sr=None, mono=True)
        y = add_test_noise(y, Path(path).name, snr_db)
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
    return librosa.util.fix_length(y, size=int(sr * DURATION))


def log_mel(y, sr=SR):
    """Dalga formundan (128, 216) boyutlu log-mel spektrogram (dB) üretir."""
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0
    )
    return librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def compute_all(meta, audio_dir, out_path, snr_db=None, verbose=True):
    """Tüm kayıtların log-mel'ini hesaplayıp tek bir .npz dosyasına yazar.

    Kayıtlar meta (esc50.csv) sırasıyla saklanır; dosyada 'mel' (2000, 128, 216)
    ve 'filename' (2000,) dizileri bulunur. snr_db verilirse (20, 10, 0) Deney 3
    için gürültülü sürüm hesaplanır.
    """
    audio_dir = Path(audio_dir)
    mels = np.zeros((len(meta), N_MELS, N_FRAMES), dtype=np.float32)
    for i, fname in enumerate(meta["filename"]):
        mels[i] = log_mel(load_audio(audio_dir / fname, snr_db=snr_db))
        if verbose and (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(meta)} kayıt işlendi")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mel=mels, filename=meta["filename"].to_numpy(dtype=str))
    return mels


def load_mels(path, meta=None):
    """compute_all ile kaydedilen dosyayı okur. meta verilirse sıranın aynı olduğunu kontrol eder."""
    data = np.load(path)
    mels, names = data["mel"], data["filename"]
    if meta is not None:
        assert (names == meta["filename"].to_numpy(dtype=str)).all(), "Kayıt sırası meta ile uyuşmuyor"
    return mels


def compute_noise_aug(meta, audio_dir, out_path, n_copies=3, snr_range=(0.0, 20.0),
                      seed=2026, verbose=True):
    """A2 için: her kaydın n_copies adet gürültülü log-mel kopyasını hesaplar.

    Gürültü test tarafındaki gibi ORİJİNAL 44,1 kHz sese eklenir, sonra 22,05 kHz'e
    inilir. SNR her kopya için 0-20 dB arasında rastgele seçilir (add_random_noise).
    Test gürültüsünden farklı bir seed kullanılır; böylece model test gürültüsünü
    eğitimde görmez. Dosyada 'mel' (n_copies, N, 128, 216) ve 'filename' bulunur.
    """
    import zlib
    from src.data.noise import add_random_noise
    audio_dir = Path(audio_dir)
    out = np.zeros((n_copies, len(meta), N_MELS, N_FRAMES), dtype=np.float32)
    for i, fname in enumerate(meta["filename"]):
        y, orig_sr = librosa.load(audio_dir / fname, sr=None, mono=True)
        rng = np.random.default_rng([seed, zlib.crc32(fname.encode())])
        for k in range(n_copies):
            yn = librosa.resample(add_random_noise(y, rng, snr_range), orig_sr=orig_sr, target_sr=SR)
            out[k, i] = log_mel(librosa.util.fix_length(yn, size=N_SAMPLES))
        if verbose and (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(meta)} kayıt işlendi")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mel=out, filename=meta["filename"].to_numpy(dtype=str))
    return out


def mfcc_from_mels(mels, n_mfcc=40):
    """A3 için: log-mel spektrogramlardan MFCC (librosa.feature.mfcc ile aynı DCT).

    mels: (..., 128, T) dB  ->  (..., n_mfcc, T)
    """
    from scipy.fft import dct
    return dct(mels, axis=-2, type=2, norm="ortho")[..., :n_mfcc, :].astype(np.float32)


def normalization_stats(train_mels):
    """Sadece EĞİTİM kayıtlarından tek bir ortalama ve standart sapma hesaplar."""
    return float(train_mels.mean()), float(train_mels.std())


def plot_example(y, mel, title="", sr=SR):
    """Bir kaydın dalga formunu ve log-mel spektrogramını yan yana çizer (rapor için)."""
    import librosa.display
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    librosa.display.waveshow(y, sr=sr, ax=axes[0])
    axes[0].set(title="Dalga formu", xlabel="Zaman (sn)")
    img = librosa.display.specshow(mel, sr=sr, hop_length=HOP, x_axis="time", y_axis="mel", ax=axes[1])
    axes[1].set(title="Log-mel spektrogram", xlabel="Zaman (sn)", ylabel="Frekans (Hz)")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
