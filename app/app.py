"""ESC-50 çevresel ses sınıflandırma – Gradio demosu (Esma).

Üç model seçilebilir ve yan yana karşılaştırılabilir:
    - PANNs CNN14, kısmi dondurma (Deney 1'de validation'a göre seçilen ayar)
    - Sıfırdan CNN (Aybüke)
    - Sıfırdan CNN + gürültü artırma (A2)
Her model için: en olası 5 sınıf + log-mel spektrogram + Grad-CAM ısı haritası.
Gürültü seçeneğiyle Deney 3 canlı gösterilir (gürültü 44,1 kHz sese eklenir).

Demo modelleri test fold 1 ile eğitilmemiş fold'lardan öğrendi; örnek sesler
test fold 1'den seçildiği için modeller bu sesleri eğitimde hiç görmedi.

Kullanım (Colab): notebooks/panns/08_gradio_demo.ipynb
"""
import inspect
import os
import time

import gradio as gr
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.noise import add_test_noise
from src.features.mel import log_mel, SR as CNN_SR, N_SAMPLES as CNN_SAMPLES
from src.models.cnn import SimpleCNN
from src.models.panns import (build_cnn14, PannsClassifier, ESC_SR, CLIP_LEN,
                              to_panns_sr)
from src.utils.gradcam import gradcam as panns_gradcam, logmel as panns_logmel

# ---------------------------------------------------------------------------
# Sınıf adları (ESC-50) ve Türkçeleri
# ---------------------------------------------------------------------------
TR = {
    "dog": "köpek", "rooster": "horoz", "pig": "domuz", "cow": "inek",
    "frog": "kurbağa", "cat": "kedi", "hen": "tavuk", "insects": "böcekler",
    "sheep": "koyun", "crow": "karga", "rain": "yağmur",
    "sea_waves": "deniz dalgaları", "crackling_fire": "çıtırdayan ateş",
    "crickets": "cırcır böceği", "chirping_birds": "cıvıldayan kuşlar",
    "water_drops": "su damlaları", "wind": "rüzgâr",
    "pouring_water": "su dökme", "toilet_flush": "sifon",
    "thunderstorm": "gök gürültüsü", "crying_baby": "bebek ağlaması",
    "sneezing": "hapşırma", "clapping": "alkış", "breathing": "nefes alma",
    "coughing": "öksürme", "footsteps": "ayak sesleri", "laughing": "gülme",
    "brushing_teeth": "diş fırçalama", "snoring": "horlama",
    "drinking_sipping": "yudumlama", "door_wood_knock": "kapı vurma",
    "mouse_click": "fare tıklaması", "keyboard_typing": "klavye",
    "door_wood_creaks": "kapı gıcırtısı", "can_opening": "kutu açma",
    "washing_machine": "çamaşır makinesi", "vacuum_cleaner": "elektrik süpürgesi",
    "clock_alarm": "çalar saat", "clock_tick": "saat tik-takı",
    "glass_breaking": "cam kırılması", "helicopter": "helikopter",
    "chainsaw": "motorlu testere", "siren": "siren", "car_horn": "korna",
    "engine": "motor", "train": "tren", "church_bells": "kilise çanları",
    "airplane": "uçak", "fireworks": "havai fişek", "hand_saw": "el testeresi",
}

NOISE_CHOICES = {
    "Gürültüsüz": None,
    "20 dB, hafif": 20,
    "10 dB, orta": 10,
    "0 dB, yoğun": 0,
}

MODEL_INFO = {
    "panns": ("PANNs (ön eğitimli)",
              "CNN14, AudioSet'te 2 milyon klipten öğrendi. İlk 3 bloğu sabit, kalanı ESC-50'ye uyarlandı. Yaklaşık 80 milyon parametre."),
    "cnn": ("CNN (sıfırdan)",
            "Yalnızca ESC-50'deki 1200 kayıtla eğitildi. 4 evrişim bloğu, yaklaşık 0,4 milyon parametre."),
    "cnn_a2": ("CNN, gürültüyle eğitilmiş",
               "Aynı CNN; eğitimde seslerin 0–20 dB gürültülü kopyalarını da gördü (A2 ablasyonu)."),
}
MODEL_ORDER = ["panns", "cnn", "cnn_a2"]


def buyuk_bas(s):
    """Türkçe kurala göre ilk harfi büyütür (i -> İ, ı -> I)."""
    if not s:
        return s
    ilk = {"i": "İ", "ı": "I"}.get(s[0], s[0].upper())
    return ilk + s[1:]

# ---------------------------------------------------------------------------
# Temalar: üç seçenek, hepsi lila-mor. build_ui(..., tema="akademik" | "studyo" | "pastel")
# Ortak kurallar: gölge yok, degrade yok, emoji yok; renkler koyu/açık modda sabit.
# ---------------------------------------------------------------------------
TEMALAR = {
    "akademik": dict(
        font_govde="Source Sans 3", font_baslik="Source Serif 4",
        zemin="#ffffff", yuzey="#ffffff", alan="#f7f4fb", cizgi="#e2d9f0",
        metin="#2a2140", soluk="#6e6386", vurgu="#7b55c4", vurgu_koyu="#5e3ea3",
        vurgu_acik="#efe8fa", dogru="#2f7d4f", yanlis="#b23a48", radius="4px",
        fig_zemin="#ffffff", fig_metin="#2a2140", fig_cizgi="#e2d9f0",
        m_panns="#5b3aa6", m_cnn="#c0609a", m_cnn_a2="#a68bd8",
    ),
    "studyo": dict(
        font_govde="IBM Plex Sans", font_baslik="IBM Plex Sans",
        zemin="#1d1624", yuzey="#271e31", alan="#30253c", cizgi="#3d3049",
        metin="#efe9f6", soluk="#a99bbd", vurgu="#b99cf0", vurgu_koyu="#a283e6",
        vurgu_acik="#3a2d4c", dogru="#7fd3a0", yanlis="#f08a9a", radius="6px",
        fig_zemin="#271e31", fig_metin="#efe9f6", fig_cizgi="#3d3049",
        m_panns="#cbb3ff", m_cnn="#f2a3c8", m_cnn_a2="#8e78c4",
    ),
    "pastel": dict(
        font_govde="Figtree", font_baslik="Figtree",
        zemin="#ece5f7", yuzey="#f8f5fc", alan="#f1ebfa", cizgi="#f8f5fc",
        metin="#33284d", soluk="#7a6d96", vurgu="#8f6fd6", vurgu_koyu="#7656c2",
        vurgu_acik="#e4d9f7", dogru="#2f7d4f", yanlis="#b23a48", radius="14px",
        fig_zemin="#f8f5fc", fig_metin="#33284d", fig_cizgi="#e4d9f7",
        m_panns="#6a48c2", m_cnn="#c45b96", m_cnn_a2="#a790de",
    ),
}


def make_theme(tema="akademik"):
    t = TEMALAR[tema]
    base = gr.themes.Base(
        primary_hue=gr.themes.colors.violet, neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont(t["font_govde"]), "ui-sans-serif", "sans-serif"],
        font_mono=[gr.themes.GoogleFont(t["font_govde"]), "ui-sans-serif", "sans-serif"],
    )
    degerler = dict(
        body_background_fill=t["zemin"], body_text_color=t["metin"],
        body_text_color_subdued=t["soluk"], background_fill_primary=t["yuzey"],
        background_fill_secondary=t["alan"], border_color_primary=t["cizgi"],
        block_background_fill=t["yuzey"], block_border_color=t["cizgi"],
        block_border_width="1px", block_shadow="none", block_radius=t["radius"],
        block_label_background_fill=t["yuzey"], block_label_text_color=t["soluk"],
        block_label_border_width="0px", block_title_text_color=t["metin"],
        block_title_text_weight="600", block_info_text_color=t["soluk"],
        input_background_fill=t["alan"], input_border_color=t["cizgi"],
        input_shadow="none", input_radius=t["radius"],
        checkbox_label_background_fill=t["alan"],
        checkbox_label_background_fill_selected=t["vurgu_acik"],
        checkbox_label_text_color=t["metin"], checkbox_label_text_color_selected=t["metin"],
        checkbox_label_border_color=t["cizgi"], checkbox_label_border_color_selected=t["vurgu"],
        checkbox_background_color_selected=t["vurgu"], checkbox_border_color_selected=t["vurgu"],
        checkbox_label_shadow="none",
        button_primary_background_fill=t["vurgu"],
        button_primary_background_fill_hover=t["vurgu_koyu"],
        button_primary_text_color="#ffffff" if t["zemin"] != "#1d1624" else "#1d1624",
        button_primary_border_color=t["vurgu"], button_primary_shadow="none",
        button_secondary_background_fill=t["alan"], button_secondary_text_color=t["metin"],
        button_secondary_border_color=t["cizgi"], button_secondary_shadow="none",
        button_large_radius=t["radius"], button_small_radius=t["radius"],
        color_accent=t["vurgu"], color_accent_soft=t["vurgu_acik"],
        link_text_color=t["vurgu"], panel_background_fill=t["yuzey"],
        panel_border_color=t["cizgi"], layout_gap="14px",
    )
    # tarayıcı koyu moddaysa da aynı renkler kullanılsın
    degerler.update({f"{k}_dark": v for k, v in list(degerler.items())})
    gecerli = set(inspect.signature(base.set).parameters)
    return base.set(**{k: v for k, v in degerler.items() if k in gecerli})


def make_css(tema="akademik"):
    t = TEMALAR[tema]
    yedek = "serif" if tema == "akademik" else "sans-serif"
    css = f"""
@import url('https://fonts.googleapis.com/css2?family={t['font_baslik'].replace(' ', '+')}:wght@400;600;700&display=swap');
.gradio-container {{ max-width: 1240px !important; margin: 0 auto !important; }}
footer {{ opacity: .55; }}
#ust h1 {{ font-family: '{t['font_baslik']}', {yedek}; font-weight: 600; color: {t['metin']};
          font-size: 2.05rem; line-height: 1.15; margin: 8px 0 6px 0; letter-spacing: -0.01em; }}
#ust p {{ color: {t['soluk']}; font-size: 1.02rem; max-width: 68ch; margin: 0 0 6px 0; line-height: 1.5; }}
.tahmin .sinif {{ font-family: '{t['font_baslik']}', {yedek}; font-size: 2.1rem; font-weight: 700;
                 color: {t['metin']}; line-height: 1.1; margin: 2px 0 4px 0; }}
.tahmin .detay {{ color: {t['soluk']}; font-size: .95rem; }}
.tahmin .durum {{ margin-top: 8px; font-weight: 600; font-size: .95rem; }}
.tahmin .dogru {{ color: {t['dogru']}; }}
.tahmin .yanlis {{ color: {t['yanlis']}; }}
.model-adi h3 {{ font-family: '{t['font_baslik']}', {yedek}; font-size: 1.15rem; font-weight: 600;
                color: {t['vurgu_koyu'] if tema != 'studyo' else t['vurgu']}; margin: 0 0 2px 0; }}
.model-adi p {{ color: {t['soluk']}; font-size: .88rem; margin: 0; line-height: 1.4; }}
.bos {{ color: {t['soluk']}; font-size: .95rem; padding: 6px 2px; }}
table.tablo, table.tablo th, table.tablo td, table.tablo tr {{ border-left: none !important; border-right: none !important; background: transparent !important; }}
table.tablo {{ width: 100%; border-collapse: collapse; font-size: .92rem; color: {t['metin']}; }}
table.tablo th {{ text-align: left; font-weight: 600; padding: 6px 10px; border-bottom: 2px solid {t['cizgi']}; }}
table.tablo td {{ padding: 6px 10px; border-bottom: 1px solid {t['cizgi']}; }}
table.tablo td.sayi, table.tablo th.sayi {{ text-align: right; font-variant-numeric: tabular-nums; }}
.not {{ color: {t['soluk']}; font-size: .86rem; margin-top: 8px; }}
#calistir {{ font-size: 1.05rem !important; font-weight: 600 !important; min-height: 48px !important; }}
"""
    for k in MODEL_ORDER:
        css += f".m-{k} {{ border-top: 4px solid {t['m_' + k]} !important; }}\n"
        css += f".m-{k} .model-adi h3 {{ color: {t['m_' + k]} !important; }}\n"
        css += f".nokta-{k} {{ display:inline-block; width:11px; height:11px; border-radius:50%; background:{t['m_' + k]}; margin-right:8px; vertical-align: middle; }}\n"
    css += f"""
.bolum {{ margin: 22px 0 2px 0; }}
.bolum h2 {{ font-family: '{t['font_baslik']}', {yedek}; font-size: 1.35rem; font-weight: 600; color: {t['metin']}; margin: 0; }}
.bolum p {{ color: {t['soluk']}; font-size: .93rem; margin: 3px 0 0 0; max-width: 80ch; }}
.gercek {{ font-size: 1rem; color: {t['metin']}; margin: 2px 0 10px 0; }}
.gercek b {{ font-size: 1.15rem; }}
table.ozet-tablo, table.ozet-tablo th, table.ozet-tablo td, table.ozet-tablo tr {{ border-left: none !important; border-right: none !important; border-top: none !important; background: transparent !important; }}
table.ozet-tablo {{ width: 100%; border-collapse: collapse; font-size: .98rem; color: {t['metin']}; }}
table.ozet-tablo th {{ text-align: left; font-weight: 600; color: {t['soluk']}; font-size: .85rem; padding: 6px 8px; border-bottom: 1px solid {t['cizgi']}; }}
table.ozet-tablo td {{ padding: 10px 8px; border-bottom: 1px solid {t['cizgi']}; vertical-align: middle; }}
table.ozet-tablo td.sinif {{ font-weight: 700; font-size: 1.08rem; }}
table.ozet-tablo td.sayi {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.ozet-tablo .dogru {{ color: {t['dogru']}; font-weight: 600; }}
table.ozet-tablo .yanlis {{ color: {t['yanlis']}; font-weight: 600; }}
"""
    if tema == "akademik":
        css += f"""
#ust {{ border-bottom: 1px solid {t['cizgi']}; padding-bottom: 14px; margin-bottom: 4px; }}
.kontroller {{ border: 1px solid {t['cizgi']} !important; border-radius: {t['radius']} !important; }}
.kontroller > div {{ border-right: 1px solid {t['cizgi']}; }}
.kontroller > div:last-child {{ border-right: none; }}
.kontroller .block {{ border: none !important; }}
.sonuc {{ border-left: 1px solid {t['cizgi']}; padding-left: 16px !important; }}
.sonuc:first-child {{ border-left: none; padding-left: 0 !important; }}
.sonuc .block {{ border: none !important; }}
.sekil {{ color: {t['soluk']}; font-size: .84rem; font-style: italic; margin-top: -4px; }}
"""
    elif tema == "studyo":
        css += f"""
#ust {{ padding: 6px 0 2px 0; }}
#ust h1 {{ font-size: 1.65rem; }}
#oynatici {{ border: 1px solid {t['cizgi']} !important; background: {t['yuzey']} !important; }}
.kontroller {{ background: {t['yuzey']}; border: 1px solid {t['cizgi']}; border-radius: {t['radius']}; padding: 4px; }}
.kontroller .block {{ border: none !important; background: transparent !important; }}
.sonuc {{ background: {t['yuzey']}; border: 1px solid {t['cizgi']}; border-radius: {t['radius']}; padding: 14px !important; }}
.sonuc .block {{ border: none !important; background: transparent !important; }}
.tahmin .sinif {{ font-family: '{t['font_govde']}', sans-serif; letter-spacing: -0.02em; }}
.sekil {{ color: {t['soluk']}; font-size: .82rem; }}
"""
    else:  # pastel
        css += f"""
#ust {{ padding: 10px 0 4px 0; }}
.kontroller {{ background: {t['yuzey']}; border-radius: {t['radius']}; padding: 10px; }}
.kontroller .block {{ border: none !important; background: transparent !important; }}
.sonuc {{ background: {t['yuzey']}; border-radius: {t['radius']}; padding: 18px !important; }}
.sonuc .block {{ border: none !important; background: transparent !important; }}
.tahmin .sinif {{ font-family: '{t['font_govde']}', sans-serif; font-size: 2.5rem; font-weight: 800; color: {t['vurgu_koyu']}; }}
.model-adi h3 {{ font-family: '{t['font_govde']}', sans-serif; }}
.sekil {{ color: {t['soluk']}; font-size: .82rem; }}
"""
    return css

# ---------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------
class Demo:
    def __init__(self, class_names, panns_ckpt=None, cnn_ckpt=None, cnn_a2_ckpt=None,
                 cnn_norm=None, panns_repo="audioset_tagging_cnn", device=None,
                 results_csv=None):
        """class_names: 50 İngilizce sınıf adı (target sırasıyla).
        *_ckpt: kayıtlı en iyi model dosyaları; dosya yoksa o model listelenmez.
        cnn_norm: (mean, std) – CNN'in eğitim fold'larından hesaplanan normalizasyon.
        """
        self.names = class_names
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models, self.missing = {}, []

        if panns_ckpt and os.path.exists(panns_ckpt):
            m = PannsClassifier(build_cnn14(None, panns_repo, self.device), "freeze_partial")
            sd = torch.load(panns_ckpt, map_location=self.device, weights_only=False)
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            self.models["panns"] = m.to(self.device).eval()
        else:
            self.missing.append(("panns", panns_ckpt))

        for key, path in [("cnn", cnn_ckpt), ("cnn_a2", cnn_a2_ckpt)]:
            if path and os.path.exists(path) and cnn_norm is not None:
                m = SimpleCNN()
                m.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))
                self.models[key] = m.to(self.device).eval()
            else:
                self.missing.append((key, path))
        self.cnn_norm = cnn_norm
        self.tema = "akademik"
        self.results_csv = results_csv

    # ---- ses hazırlama ----
    @staticmethod
    def load_clip(path):
        """Sesi 44,1 kHz mono okur ve 5 sn'ye sabitler (uzunsa ilk 5 sn)."""
        y, _ = librosa.load(path, sr=ESC_SR, mono=True)
        y = y[:CLIP_LEN]
        return np.pad(y, (0, CLIP_LEN - len(y))).astype(np.float32)

    # ---- tahmin + Grad-CAM ----
    def run_panns(self, y44):
        w32 = to_panns_sr(y44[None])[0].astype(np.float32)
        cam, _, probs = panns_gradcam(self.models["panns"], w32)
        return probs, panns_logmel(self.models["panns"], w32), cam, 320 / 32000

    def run_cnn(self, key, y44):
        model = self.models[key]
        y22 = librosa.resample(y44, orig_sr=ESC_SR, target_sr=CNN_SR)
        y22 = librosa.util.fix_length(y22, size=CNN_SAMPLES)
        mel = log_mel(y22)                                     # (128, 216) dB
        mean, std = self.cnn_norm
        x = torch.from_numpy((mel - mean) / std).float()[None, None].to(self.device)
        x.requires_grad_(False)
        store = {}
        h = model.features[-1].register_forward_hook(lambda m, i, o: store.__setitem__("f", o))
        try:
            with torch.enable_grad():
                logits = model(x)
                f = store["f"]
                f.retain_grad()
                cls = int(logits.argmax(1))
                model.zero_grad(set_to_none=True)
                logits[0, cls].backward()
        finally:
            h.remove()
        w = f.grad[0].mean(dim=(1, 2))
        cam = F.relu((w[:, None, None] * f[0].detach()).sum(0))
        cam = F.interpolate(cam[None, None], size=mel.shape, mode="bilinear",
                            align_corners=False)[0, 0]
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
        probs = logits.softmax(1)[0].detach().cpu().numpy()
        return probs, mel.T, cam.T, 512 / CNN_SR             # (T, F) düzeninde

    @torch.no_grad()
    def probs_only(self, key, y44):
        if key == "panns":
            w32 = to_panns_sr(y44[None]).astype(np.float32)
            x = torch.from_numpy(w32).to(self.device)
            return self.models["panns"](x).softmax(1)[0].cpu().numpy()
        y22 = librosa.util.fix_length(librosa.resample(y44, orig_sr=ESC_SR, target_sr=CNN_SR), size=CNN_SAMPLES)
        mean, std = self.cnn_norm
        x = torch.from_numpy((log_mel(y22) - mean) / std).float()[None, None].to(self.device)
        return self.models[key](x).softmax(1)[0].cpu().numpy()

    def robustness_figure(self, clean44, fname, keys, gercek, secili_snr):
        """Aynı sesi 4 gürültü seviyesinde her modele verir; doğru sınıfa verilen olasılığı çizer.
        Gerçek sınıf bilinmiyorsa her modelin gürültüsüz tahmini hedef alınır."""
        t = TEMALAR[self.tema]
        seviyeler = list(NOISE_CHOICES.values())
        etiketler = ["Gürültüsüz", "20 dB", "10 dB", "0 dB"]
        fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=110)
        fig.patch.set_facecolor(t["fig_zemin"]); ax.set_facecolor(t["fig_zemin"])
        if secili_snr in seviyeler:
            i = seviyeler.index(secili_snr)
            ax.axvspan(i - 0.35, i + 0.35, color=t["vurgu_acik"], zorder=0)
        for key in keys:
            hedef, ys, oklar = gercek, [], []
            for snr in seviyeler:
                y = clean44 if snr is None else add_test_noise(clean44, fname, snr)
                p = self.probs_only(key, y)
                if hedef is None:
                    hedef = int(p.argmax())
                ys.append(float(p[hedef])); oklar.append(int(p.argmax()) == hedef)
            renk = t["m_" + key]
            ax.plot(range(4), ys, color=renk, lw=2.2, label=MODEL_INFO[key][0], zorder=2)
            for xi, (yv, ok) in enumerate(zip(ys, oklar)):
                ax.scatter(xi, yv, s=70 if ok else 80, marker="o" if ok else "X",
                           color=renk if ok else t["yanlis"], edgecolor=t["fig_zemin"], linewidth=1.2, zorder=3)
        ax.set_xticks(range(4)); ax.set_xticklabels(etiketler)
        ax.set_ylim(-0.03, 1.06); ax.set_xlim(-0.5, 3.5)
        ax.set_ylabel("Doğru sınıfa verilen olasılık" if gercek is not None else "İlk tahmine verilen olasılık",
                      fontsize=9, color=t["fig_metin"])
        ax.tick_params(labelsize=8.5, colors=t["fig_metin"])
        ax.grid(axis="y", color=t["fig_cizgi"], lw=0.8); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(t["fig_cizgi"])
        leg = ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
        for txt in leg.get_texts():
            txt.set_color(t["fig_metin"])
        ax.set_title("Gürültü arttıkça tanıma: aynı ses dört gürültü seviyesinde\n", fontsize=10.5, color=t["fig_metin"], loc="left", fontweight="bold")
        ax.text(0, 1.02, "Nokta: doğru tahmin    Çarpı: yanlış tahmin    Gölgeli sütun: seçtiğiniz gürültü", transform=ax.transAxes, fontsize=8, color=t["fig_metin"], va="bottom")
        fig.tight_layout()
        return fig

    # ---- çizim ----
    def figure(self, mel_tf, cam_tf, hop_s):
        """Üst: log-mel spektrogram. Alt: aynı spektrogram + Grad-CAM."""
        t = TEMALAR[self.tema]
        T, Fb = mel_tf.shape
        ext = [0, T * hop_s, 0, Fb]
        fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True, dpi=110)
        fig.patch.set_facecolor(t["fig_zemin"])
        ax[0].imshow(mel_tf.T, origin="lower", aspect="auto", cmap="magma", extent=ext)
        ax[1].imshow(mel_tf.T, origin="lower", aspect="auto", cmap="gray", extent=ext)
        im = ax[1].imshow(cam_tf.T, origin="lower", aspect="auto", cmap="plasma",
                          alpha=0.55, extent=ext, vmin=0, vmax=1)
        ax[0].set_title("Spektrogram", fontsize=9.5, color=t["fig_metin"], loc="left")
        ax[1].set_title("Grad-CAM", fontsize=9.5, color=t["fig_metin"], loc="left")
        ax[1].set_xlabel("zaman (sn)", fontsize=8.5, color=t["fig_metin"])
        for a in ax:
            a.set_facecolor(t["fig_zemin"])
            a.set_ylabel("mel bant", fontsize=8.5, color=t["fig_metin"])
            a.tick_params(labelsize=7.5, colors=t["fig_metin"])
            for sp in a.spines.values():
                sp.set_color(t["fig_cizgi"])
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cb.ax.tick_params(labelsize=7, colors=t["fig_metin"])
        cb.outline.set_edgecolor(t["fig_cizgi"])
        return fig

    def label(self, i):
        n = self.names[i]
        return f"{TR.get(n, n)} ({n})"

    # ---- ana fonksiyon ----
    def predict(self, audio_path, noise_label, selected):
        """Dönen: [dinlenen ses, özet tablo, dayanıklılık grafiği] + her model için [sütun, etiket, grafik, özet]."""
        if audio_path is None:
            raise gr.Error("Ses seçilmedi. Bir dosya yükleyin, kaydedin ya da örneklerden birine tıklayın.")
        if not selected:
            raise gr.Error("Model seçilmedi. Modeller listesinden en az birini işaretleyin.")
        fname = os.path.basename(audio_path)
        clean44 = self.load_clip(audio_path)
        snr = NOISE_CHOICES[noise_label]
        y44 = clean44 if snr is None else add_test_noise(clean44, fname, snr)
        gercek = self._true_label(audio_path)
        keys = [k for k in MODEL_ORDER if k in self.models and MODEL_INFO[k][0] in selected]

        detay, satirlar = [], ""
        for key in MODEL_ORDER:
            if key not in keys:
                detay += [gr.update(visible=False), None, None, ""]
                continue
            t0 = time.time()
            probs, mel, cam, hop = self.run_panns(y44) if key == "panns" else self.run_cnn(key, y44)
            ms = (time.time() - t0) * 1000
            top = np.argsort(-probs)[:5]
            pred = int(top[0])
            ad = self.names[pred]
            kart = (f"<div class='tahmin'><div class='sinif'>{buyuk_bas(TR.get(ad, ad))}</div>"
                    f"<div class='detay'>{ad}, %{probs[pred]*100:.0f} güven, {ms:.0f} ms</div></div>")
            sonuc = ""
            if gercek is not None:
                ok = pred == gercek
                sonuc = f"<span class='{'dogru' if ok else 'yanlis'}'>{'Doğru' if ok else 'Yanlış'}</span>"
            satirlar += (f"<tr><td><span class='nokta-{key}'></span>{MODEL_INFO[key][0]}</td>"
                         f"<td class='sinif'>{buyuk_bas(TR.get(ad, ad))}</td>"
                         f"<td class='sayi'>%{probs[pred]*100:.0f}</td><td>{sonuc}</td></tr>")
            fig = self.figure(mel, cam, hop)
            detay += [gr.update(visible=True), {self.label(i): float(probs[i]) for i in top}, fig, kart]
            plt.close(fig)

        ust = (f"<div class='gercek'>Gerçek sınıf: <b>{buyuk_bas(TR.get(self.names[gercek], self.names[gercek]))}</b> "
               f"({self.names[gercek]})</div>") if gercek is not None else \
              "<div class='gercek'>Gerçek sınıf bilinmiyor (ESC-50 dışı ses).</div>"
        ozet = (ust + "<table class='ozet-tablo'><tr><th>Model</th><th>Tahmin</th><th class='sayi'>Güven</th>"
                + ("<th>Sonuç</th>" if gercek is not None else "<th></th>") + "</tr>" + satirlar + "</table>")
        rfig = self.robustness_figure(clean44, fname, keys, gercek, snr)
        plt.close(rfig)
        return [(ESC_SR, y44), ozet, rfig] + detay

    def _true_label(self, path):
        """ESC-50 dosya adından (…-hedef.wav) gerçek sınıfı çıkarır; değilse None."""
        base = os.path.splitext(os.path.basename(path))[0]
        parts = base.split("-")
        if len(parts) == 4 and parts[3].isdigit() and int(parts[3]) < 50:
            return int(parts[3])
        return None

    # ---- bilgi tablosu ----
    def results_table(self):
        if not self.results_csv or not os.path.exists(self.results_csv):
            return "<i>results.csv bulunamadı.</i>"
        r = pd.read_csv(self.results_csv)
        r = r[r.seed == 42]
        r["test_snr"] = r.test_snr.astype(str)
        sec = {
            "panns": r[(r.model == "panns") & (r.experiment == "baseline") & (r.freeze == "freeze_partial")],
            "cnn": r[(r.model == "cnn") & (r.experiment == "baseline") & (r.noise_aug == 0) & (r.feature == "mel")],
            "cnn_a2": r[(r.model == "cnn") & (r.experiment == "noise_aug")],
        }
        satir = ""
        for key in MODEL_ORDER:
            d = sec[key]
            if d.empty:
                continue
            hucre = []
            for snr in ["clean", "20", "10", "0"]:
                s = d[d.test_snr == snr].f1_macro
                hucre.append(f"{s.mean():.3f}" if len(s) else "–")
            satir += f"<tr><td>{MODEL_INFO[key][0]}</td>" + "".join(f"<td class='sayi'>{h}</td>" for h in hucre) + "</tr>"
        return ("<table class='tablo'><tr><th>Model</th><th class='sayi'>Gürültüsüz</th><th class='sayi'>20 dB</th>"
                "<th class='sayi'>10 dB</th><th class='sayi'>0 dB</th></tr>" + satir + "</table>"
                "<div class='not'>Test Macro F1, 5 fold ortalaması, seed 42. Rastgele tahmin 50 sınıfta 0,02 eder.</div>")


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
def build_ui(demo: Demo, examples=None, tema="akademik"):
    """tema: 'akademik' (beyaz, serif), 'studyo' (koyu mürdüm), 'pastel' (açık lila)."""
    demo.tema = tema
    available = [MODEL_INFO[k][0] for k in MODEL_ORDER if k in demo.models]
    blocks_kw = {"title": "ESC-50 ses sınıflandırma"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:   # Gradio 5
        blocks_kw.update(theme=make_theme(tema), css=make_css(tema))

    with gr.Blocks(**blocks_kw) as ui:
        gr.HTML("""<div id="ust"><h1>Çevresel ses sınıflandırma</h1>
            <p>Bir sesi, ESC-50 üzerinde sıfırdan eğittiğimiz CNN'e ve AudioSet'te önceden eğitilmiş
            PANNs modeline aynı anda dinletin. Gürültü ekleyerek hangisinin daha dayanıklı olduğunu görün.</p></div>""")

        gr.HTML("<div class='bolum'><h2>Ses ve ayarlar</h2><p>Bir ses seçin, isterseniz gürültü ekleyin ve karşılaştırmak istediğiniz modelleri işaretleyin.</p></div>")
        with gr.Row(equal_height=False, elem_classes="kontroller"):
            with gr.Column(scale=6):
                audio = gr.Audio(type="filepath", sources=["upload", "microphone"], label="Ses",
                                 elem_id="oynatici")
                if examples:
                    etiket = []
                    for (p,) in examples:
                        g = demo._true_label(p)
                        etiket.append(buyuk_bas(TR.get(demo.names[g], demo.names[g])) if g is not None else os.path.basename(p))
                    gr.Examples(examples=examples, inputs=audio, example_labels=etiket,
                                label="Örnek sesler (modellerin eğitimde duymadığı kayıtlar)",
                                examples_per_page=16)
            with gr.Column(scale=3):
                noise = gr.Radio(list(NOISE_CHOICES), value=list(NOISE_CHOICES)[0], label="Gürültü",
                                 info="Sese beyaz gürültü eklenir. 0 dB'de gürültü sesle eşit güçtedir.")
            with gr.Column(scale=3):
                models = gr.CheckboxGroup(available, value=available, label="Modeller",
                                          info="Seçilenler yan yana karşılaştırılır.")
                if demo.missing:
                    gr.HTML("<div class='not'>Bulunamadığı için listede olmayan: "
                            + ", ".join(MODEL_INFO[k][0] for k, _ in demo.missing) + "</div>")
                btn = gr.Button("Sınıflandır", variant="primary", elem_id="calistir")

        gr.HTML("<div class='bolum'><h2>Sonuç</h2><p>Modellerin kararı ve aynı sesin artan gürültüde nasıl tanındığı.</p></div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                ozet = gr.HTML("<div class='bos'>Bir ses seçip Sınıflandır'a bastığınızda modellerin kararı burada görünür.</div>")
                dinlenen = gr.Audio(type="numpy", label="Modellerin dinlediği ses (gürültü eklendiyse gürültülü hâli)",
                                    interactive=False)
            with gr.Column(scale=6):
                dayaniklilik = gr.Plot(show_label=False)

        gr.HTML("<div class='bolum'><h2>Model ne dinledi?</h2><p>Her modelin gördüğü spektrogram ve Grad-CAM: "
                "açık renkli bölgeler kararı en çok etkileyen zaman ve frekanslardır.</p></div>")
        outputs = []
        with gr.Row(equal_height=False):
            for key in MODEL_ORDER:
                with gr.Column(visible=False, elem_classes=["sonuc", f"m-{key}"], min_width=300) as col:
                    baslik, aciklama = MODEL_INFO[key]
                    gr.HTML(f"<div class='model-adi'><h3>{baslik}</h3><p>{aciklama}</p></div>")
                    kart = gr.HTML()
                    lbl = gr.Label(num_top_classes=5, label="En olası 5 sınıf", show_heading=False)
                    plot = gr.Plot(show_label=False)
                outputs += [col, lbl, plot, kart]

        with gr.Accordion("Modellerin test başarıları ve demo hakkında", open=False):
            gr.HTML(demo.results_table())
            gr.Markdown(
                "- Örnek seslerin hepsi ESC-50'nin 1. fold'undan. Demodaki modeller bu fold'u eğitimde görmedi; "
                "dosya adından gerçek sınıf okunduğu için tahminin doğru olup olmadığı da gösterilir.\n"
                "- Gürültü, deneylerdeki gibi orijinal 44,1 kHz sese sabit bir seed'le eklenir.\n"
                "- Uzun seslerin ilk 5 saniyesi kullanılır, kısa sesler sessizlikle tamamlanır."
            )

        btn.click(demo.predict, inputs=[audio, noise, models],
                  outputs=[dinlenen, ozet, dayaniklilik] + outputs)
    return ui


def launch(ui, tema="akademik", **kw):
    """Gradio 5 ve 6 ile uyumlu başlatma (Gradio 6'da tema ve CSS launch()'a verilir)."""
    if "theme" in inspect.signature(gr.Blocks.launch).parameters:
        kw.update(theme=make_theme(tema), css=make_css(tema))
    return ui.launch(**kw)
