# app.py
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Acne Classifier",
    page_icon="🧴",
    layout="wide",
)

# ----------------------------
# CONFIG (EDIT THESE)
# ----------------------------
MODEL_PATH = "akne_modeli.h5"  
IMG_SIZE = 224                    # modelin input size'ı (224 genelde)
CLASS_NAMES = ["Blackheads", "Cyst", "Papules", "Pustules", "Whiteheads"]
PREPROCESS = "mobilenet_v2"       # mobilenet_v2 kullandıysan doğru. (preprocess_input)

# ----------------------------
# STYLE (simple, clean)
# ----------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      .badge {
        display:inline-block; padding: .25rem .6rem; border-radius: 999px;
        border: 1px solid rgba(49, 51, 63, 0.2); font-size: .85rem;
        margin-right: .4rem; margin-bottom:.35rem;
      }
      .card {
        border: 1px solid rgba(49, 51, 63, 0.15);
        border-radius: 16px;
        padding: 16px;
        background: rgba(255,255,255,0.6);
        backdrop-filter: blur(6px);
      }
      .muted { color: rgba(49, 51, 63, 0.65); font-size: .92rem; }
      .big { font-size: 1.25rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# HELPERS
# ----------------------------
@st.cache_resource
def load_model_cached(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model bulunamadı: {path}")
    return tf.keras.models.load_model(path)

def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img, dtype=np.float32)

    if PREPROCESS == "mobilenet_v2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    else:
        # default: 0-1 normalize
        x = x / 255.0

    x = np.expand_dims(x, axis=0)  # (1, H, W, 3)
    return x

def predict(pil_img: Image.Image):
    model = load_model_cached(MODEL_PATH)
    x = preprocess_image(pil_img)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return idx, probs

def confidence_label(p: float) -> str:
    if p >= 0.80:
        return "Yüksek güven"
    if p >= 0.60:
        return "Orta güven"
    return "Düşük güven"

def tips_for_class(cls: str):
    # Basit, kullanıcı dostu öneriler (tıbbi teşhis değildir)
    common = [
        "Nazik bir temizleyici kullan (aşırı sert peeling yapma).",
        "Ellerinle sıkma/kurcalama → iz riskini artırır.",
        "Gündüz: hafif nemlendirici + SPF (güneş koruyucu) kullan.",
    ]

    if cls == "Blackheads":
        specific = [
            "Çift aşamalı temizlik: (1) yağ bazlı temizleyici, (2) su bazlı temizleyici.",
            "Haftada 2–3 kez BHA (salisilik asit) içeren ürünler siyah nokta için yardımcı olabilir.",
            "Gözenek tıkayan ağır ürünlerden kaçın (non-comedogenic).",
        ]
    elif cls == "Whiteheads":
        specific = [
            "Çift aşamalı temizlik (akşam): yağ bazlı + su bazlı.",
            "Hafif AHA/BHA kullanımı gözenekleri açmaya yardımcı olabilir (tahriş ederse azalt).",
            "Çok yoğun makyaj/yağlı ürünler komedonu artırabilir.",
        ]
    elif cls == "Papules":
        specific = [
            "İltihaplı görünüyor: bariyer dostu rutin kur (temizle + nemlendir + SPF).",
            "Benzoyl peroxide veya azelaik asit gibi içerikler bazı kişilerde faydalı olabilir.",
            "Kızarıklık/tahriş artarsa aktifleri azaltıp sadece nem bariyerine dön.",
        ]
    elif cls == "Pustules":
        specific = [
            "İltihap + uçlu lezyon: sıkma → yayılma ve iz riskini artırır.",
            "Benzoyl peroxide (düşük yüzde) bazı kişilerde işe yarar; aşırı kurutursa seyrekleştir.",
            "Yastık kılıfını sık değiştir, yüzüne değen telefon/maske hijyenine dikkat et.",
        ]
    elif cls == "Cyst":
        specific = [
            "Derin/şiş lezyon olabilir: sıkma kesinlikle önermem (iz ve enfeksiyon riski).",
            "Ilık kompres rahatlatabilir; çok ağrılı/uzun sürerse dermatoloğa görünmek en doğrusu.",
            "Rutini sade tut: nazik temizle + nemlendir + SPF. Aktifleri çok üst üste bindirme.",
        ]
    else:
        specific = ["Nazik ve düzenli bir rutinle ilerle."]

    return common, specific

# ----------------------------
# UI
# ----------------------------
st.markdown("## 🧴 Akne Lezyonu Sınıflandırma Paneli")
st.markdown('<div class="muted">Kamera ile çek veya dosyadan yükle → model sınıflandırsın → basit bakım önerileri gelsin.</div>', unsafe_allow_html=True)

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📥 Görsel Seçimi")

    tab1, tab2 = st.tabs(["📷 Kamera ile çek", "🖼️ Dosyadan yükle"])

    img_pil = None

    with tab1:
        cam = st.camera_input("Kamerayı aç ve fotoğraf çek")
        if cam is not None:
            img_pil = Image.open(cam)

    with tab2:
        up = st.file_uploader("Bir görsel yükle", type=["png", "jpg", "jpeg"])
        if up is not None:
            img_pil = Image.open(up)

    st.markdown("</div>", unsafe_allow_html=True)

    if img_pil is not None:
        st.markdown('<div class="card" style="margin-top:14px;">', unsafe_allow_html=True)
        st.markdown("### 👀 Önizleme")
        st.image(img_pil, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🤖 Sonuç")

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model dosyası bulunamadı: {MODEL_PATH}\n\n"
                 f"➡️ Modelini proje klasörüne koy ve MODEL_PATH'i güncelle.")
        st.stop()

    if img_pil is None:
        st.info("Sol taraftan bir görsel seçince sonuç burada görünecek.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        try:
            idx, probs = predict(img_pil)
            pred_class = CLASS_NAMES[idx]
            pred_p = float(probs[idx])

            st.markdown(f'<div class="big">Tahmin: {pred_class}</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="badge">Güven: {confidence_label(pred_p)}</span>'
                        f'<span class="badge">p={pred_p:.3f}</span>',
                        unsafe_allow_html=True)

            st.markdown("#### 📊 Olasılıklar")
            # küçük tablo
            prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
            st.dataframe(
                (  # sort desc
                    np.array(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
                ),
                use_container_width=True,
                hide_index=True
            )

            st.divider()
            st.markdown("### ✅ Basit Rutin Önerileri")
            common, specific = tips_for_class(pred_class)

            st.markdown("**Temel (her gün):**")
            for t in common:
                st.write("• " + t)

            st.markdown("**Bu sonuca özel:**")
            for t in specific:
                st.write("• " + t)

            st.divider()
            st.caption(
                "Not: Bu uygulama eğitim amaçlıdır, tıbbi teşhis değildir. "
                "Şiddetli/ağrılı/uzun süren durumlarda dermatoloğa danış."
            )

        except Exception as e:
            st.error(f"Çalıştırma hatası: {e}")

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("🧠 Model: TF/Keras | Arayüz: Streamlit | Girdi: Kamera / Dosya yükleme")
