# SkinLesion-Acne-Classifier 🧴🧠

Bu proje, **derin öğrenme** tabanlı bir yaklaşım kullanarak farklı **akne lezyon türlerini** sınıflandıran bir görüntü işleme sistemidir.  
Model **TensorFlow / Keras** ile eğitilmiş, kullanıcı arayüzü ise **Streamlit** ile geliştirilmiştir.

Kullanıcılar:
- Kameradan fotoğraf çekebilir 📷
- Bilgisayarlarından görsel yükleyebilir 🖼️
- Akne lezyon türü tahmini alabilir 🤖
- Tahmin güven skorunu görebilir 📊
- Sonuca göre temel cilt bakım önerileri alabilir 🧴

---

## 🚀 Özellikler
- 📷 Tarayıcı üzerinden kamera ile fotoğraf çekme
- 🖼️ Yerel dosyalardan görsel yükleme
- 🤖 CNN tabanlı akne lezyonu sınıflandırma
- 📊 Sınıf olasılıklarının gösterimi
- 🧴 Lezyon türüne özel basit bakım önerileri

---

## 🧪 Akne Lezyon Sınıfları
- Blackheads (Siyah Nokta)
- Whiteheads (Beyaz Nokta)
- Papules
- Pustules
- Cyst (Kistik Akne)

---

## 🖥️ Streamlit Arayüzü
Uygulama, sade ve kullanıcı dostu bir **Streamlit** arayüzü sunar.  
Akademik sunumlar ve demo amaçlı kullanıma uygundur.

---

## 📦 Model Dosyası (Gerekli)
Eğitilmiş model dosyası, boyut kısıtlamaları nedeniyle bu depoya eklenmemiştir.

🔗 **Modeli Google Drive üzerinden indirin:**  
👉 **BURAYA_GOOGLE_DRIVE_LINKİNİ_YAPIŞTIR**

İndirdikten sonra model dosyasını proje ana dizinine yerleştirin ve `app.py` dosyasında aşağıdaki satırın doğru olduğundan emin olun:

```python
MODEL_PATH = "akne_modeli.h5"
