"""Gürültü modülü: dalga formuna belirli SNR'da beyaz Gauss gürültüsü ekler.

    SNR_dB = 10 * log10(P_sinyal / P_gürültü)

Önemli kurallar (Deney protokolü):
- Deney 3 (test): her dosyanın gürültüsü sabit bir seed'le üretilir
  (add_test_noise). Böylece iki model tam olarak aynı gürültülü sesleri görür.
- Gürültüyü ORİJİNAL 44,1 kHz dalga formuna ekleyin, sonra yeniden örnekleyin
  (CNN için 22,05 kHz, PANNs için 32 kHz). Aksi halde iki modelin gördüğü
  gürültü aynı olmaz.
- A2 ablasyonu (eğitim): 0-20 dB arasında rastgele SNR, her çağrıda farklı
  (add_random_noise).
- ESC-50'nin kendi sesleri (yağmur, rüzgâr...) gürültü olarak kullanılmaz.
"""
import zlib
import numpy as np

TEST_SNRS = [20, 10, 0]  # dB; "temiz" koşulda gürültü eklenmez
TEST_NOISE_SEED = 42


def add_noise(wav, snr_db, rng):
    """wav'a snr_db seviyesinde beyaz Gauss gürültüsü ekler.

    wav: 1 boyutlu numpy dizisi. rng: np.random.Generator.
    Tamamen sessiz bir sinyalde (güç 0) sinyal değiştirilmeden döner.
    """
    wav = np.asarray(wav, dtype=np.float32)
    p_signal = float(np.mean(wav ** 2))
    if p_signal == 0.0:
        return wav.copy()
    p_noise = p_signal / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(p_noise), size=wav.shape).astype(np.float32)
    return wav + noise


def file_seed(filename, snr_db, base_seed=TEST_NOISE_SEED):
    """Dosya adı + SNR'dan her çalıştırmada aynı çıkan bir seed üretir.

    Python'un hash() fonksiyonu oturumdan oturuma değiştiği için crc32 kullanılır.
    """
    key = f"{filename}|{snr_db}|{base_seed}".encode()
    return zlib.crc32(key)


def add_test_noise(wav, filename, snr_db, base_seed=TEST_NOISE_SEED):
    """Deney 3 için: aynı dosya + aynı SNR her zaman aynı gürültüyü alır.

    filename olarak ESC-50 dosya adını verin (örn. '1-100032-A-0.wav').
    snr_db None ise (temiz koşul) wav aynen döner.
    """
    if snr_db is None:
        return np.asarray(wav, dtype=np.float32).copy()
    rng = np.random.default_rng(file_seed(filename, snr_db, base_seed))
    return add_noise(wav, snr_db, rng)


def add_random_noise(wav, rng, snr_range=(0.0, 20.0)):
    """A2 ablasyonu (noise augmentation): rastgele SNR ile gürültü ekler.

    rng: eğitimin başında bir kez oluşturulan np.random.default_rng(seed).
    Her çağrıda farklı SNR ve farklı gürültü üretilir.
    """
    snr_db = rng.uniform(*snr_range)
    return add_noise(wav, snr_db, rng)


def measured_snr(clean, noisy):
    """Kontrol için: eklenen gürültünün gerçek SNR'ını dB olarak hesaplar."""
    clean = np.asarray(clean, dtype=np.float64)
    noise = np.asarray(noisy, dtype=np.float64) - clean
    return 10.0 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
