# ESC-50 Çevresel Ses Sınıflandırma

YZM393 Yapay Sinir Ağları dönem projesi (2026–2027 Güz).

Mel-spektrogram tabanlı **sıfırdan eğitilen bir CNN** ile AudioSet üzerinde ön eğitimli
**PANNs CNN14** modelinin (transfer öğrenme) ESC-50 veri setinde karşılaştırılması;
az veri ve gürültü dayanıklılığı analizi.

**Ekip:** Aybüke Turgun (veri hattı, sıfırdan CNN, ablasyonlar) · Esma Otur (PANNs transfer öğrenme, deney altyapısı, Gradio)

## Klasör yapısı

```
src/
  data/         veri okuma, fold bölünmesi
  features/     mel-spektrogram, MFCC
  models/       CNN ve PANNs modelleri
  training/     eğitim ve değerlendirme döngüleri
  experiments/  veri oranı, gürültü, ablasyon deneyleri
  utils/        metrikler, TensorBoard yardımcıları, görselleştirme
notebooks/      Colab not defterleri
app/            Gradio demosu
docs/           proje önerisi ve plan
```

Veri seti, spektrogramlar, model ağırlıkları ve TensorBoard kayıtları Git'te değil,
ortak Google Drive klasöründe (`MyDrive/esc50_proje`) tutulur.

## Çalıştırma

Eğitimler Google Colab'da yapılır. Ayrıntılar proje ilerledikçe eklenecektir.

## Kaynaklar

- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia, 2015.
- Q. Kong vd., "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition", IEEE/ACM TASLP, 2020.
