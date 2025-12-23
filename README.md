# SkinLesion-Acne-Classifier 🧴🧠

Bu proje, **derin öğrenme tabanlı bir görüntü işleme sistemi** kullanarak farklı **akne lezyon türlerini** sınıflandırmayı amaçlamaktadır.  
Model, **TensorFlow / Keras** ile eğitilmiş; kullanıcı etkileşimi için **
**Streamlit** tabanlı bir web arayüzü geliştirilmiştir.

Kullanıcılar:
- Kameradan fotoğraf çekebilir 📷
- Bilgisayarlarından görsel yükleyebilir 🖼️
- Akne lezyon türü tahmini alabilir 🤖
- Tahmin güven skorunu ve sınıf olasılıklarını görebilir 📊
- Sonuca göre temel cilt bakım önerileri alabilir 🧴

---

## 🖥️ Streamlit Arayüzü

Aşağıda uygulamanın Streamlit arayüzüne ait örnek bir ekran görüntüsü yer almaktadır:

![Akne Lezyonu Sınıflandırma Arayüzü](assets/app_ui.png)

Arayüz, akademik sunumlar ve demo amaçlı kullanıma uygun olacak şekilde sade ve kullanıcı dostu olarak tasarlanmıştır.

---

## 🧪 Akne Lezyon Sınıfları
Model aşağıdaki 5 sınıf üzerinde eğitilmiştir:

- **Blackheads** (Siyah Nokta)
- **Whiteheads** (Beyaz Nokta)
- **Papules**    (Kabarcık)
- **Pustules**
- **Cyst** (Kistik Akne)

---

## 🧠 Model Eğitimi ve Yöntem (Önemli Kısım)

Bu projede, akne lezyonlarının sınıflandırılması problemi **çok sınıflı görüntü sınıflandırma** problemi olarak ele alınmıştır.

### 🔹 Veri Seti
- Farklı akne lezyon türlerine ait etiketlenmiş cilt görüntülerinden oluşmaktadır.
- Görseller eğitim, doğrulama ve test setlerine ayrılmıştır.
- Veri dengesizliği bulunan sınıflar için performans metrikleri özellikle incelenmiştir.

### 🔹 Ön İşleme (Preprocessing)
- Tüm görseller sabit bir giriş boyutuna yeniden boyutlandırılmıştır.
- Piksel değerleri normalize edilmiştir.
- Model genellemesini artırmak amacıyla veri artırma (augmentation) teknikleri uygulanmıştır.

### 🔹 Model Mimarisi
- Transfer öğrenme yaklaşımı kullanılmıştır.
- Önceden ImageNet üzerinde eğitilmiş bir **CNN tabanlı mimari** temel alınmıştır.
- Üst katmanlar yeniden eğitilerek akne lezyonlarına özgü özelliklerin öğrenilmesi sağlanmıştır.

### 🔹 Fine-Tuning
- İlk aşamada temel ağ katmanları dondurulmuş, sadece üst katmanlar eğitilmiştir.
- Daha sonra seçili katmanlar açılarak **fine-tuning** uygulanmıştır.
- Düşük öğrenme oranı (learning rate) kullanılarak aşırı öğrenme (overfitting) engellenmiştir.

### 🔹 Değerlendirme
Model performansı aşağıdaki metriklerle değerlendirilmiştir:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Sınıf bazlı performans analizleri yapılarak özellikle **Papules – Pustules – Cyst** sınıfları arasındaki karışmalar incelenmiştir.

---

## 📦 Model Dosyası (Gerekli)

Eğitilmiş model dosyası boyut kısıtlamaları nedeniyle GitHub reposuna eklenmemiştir.

🔗 **Modeli Google Drive üzerinden indirin:**  
👉 [Akne Modeli (Google Drive)](https://drive.google.com/file/d/1gMe6E95x3kzecd0mzr3XY5oOZRDKmYXm/view?usp=sharing)

İndirdikten sonra model dosyasını proje ana dizinine yerleştiriniz ve `app.py` dosyasında aşağıdaki satırın doğru olduğundan emin olun:

```python
MODEL_PATH = "akne_modeli.h5"

