# Güvenlik videolarında kare düzeyinde anormal olay tespiti

**Araştırma sorusu:** Sabit bir güvenlik kamerasında, yalnızca normal videolarla eğitilen bir model, alışılmadık hareket içeren kareleri ayırt edebilir mi?

**Hipotez:** Yürüyüşün baskın olduğu bir sahnede hızlı veya geniş alanı etkileyen hareketler, normal yürüyüşe göre daha yüksek anomali skoru alabilir. Koşma, bisiklet ve kavga için başarı ayrı ayrı ölçülmelidir.

## İlk yöntem

OpenCV ile ardışık iki gri kareye Farnebäck optik akışı uygulanır. Görüntü 3 × 4 bölgeye ayrılır. Her bölgede hareket büyüklüğünün ortalaması, 95. yüzdelik değeri ve hareketi 0,5 piksel/kareyi aşan piksellerin oranı hesaplanır. Isolation Forest bu 36 özelliği kullanarak normal hareket dağılımını öğrenir. Anomali eşiği, ayrı normal doğrulama videolarındaki skorların 99. yüzdelik değeridir. Çıktı, ikinci kareden başlayarak her kare için bir sayı ve bir anomali bayrağı verir. Skorlar olasılık olarak yorumlanmaz. Eşik, yeni videolarda %1 yanlış alarm garantisi vermez.

## Kurulum ve çalıştırma

Python 3.11 veya 3.12 ile, proje klasöründen:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe anomaly.py train veri/egitim_normal veri/dogrulama_normal model.joblib
.venv\Scripts\python.exe anomaly.py score veri/test/test01.mp4 model.joblib skorlar.csv
.venv\Scripts\python.exe anomaly.py evaluate skorlar.csv etiketler.csv
```

macOS/Linux'ta ortamı `python3 -m venv .venv` ile oluştur ve komutlarda `.venv/bin/python` kullan. Önce veri klasörlerini oluştur ve videoları yerleştir. Aynı kayıttan çıkan parçaları farklı kümelere dağıtma. İlk deneyde sabit kamera, aynı görüş açısı ve aynı FPS kullan. Başkasından gelen model dosyasını yükleme.

`skorlar.csv` dosyasındaki kare numaraları 1'den başlar. İlk karenin skoru boş bırakılır çünkü karşılaştırılacak önceki kare yoktur. Değerlendirme dosyası, puanlanan her kare için `frame,label` başlığı altında bir satır içermelidir. Etiket 0 normal, 1 anomalidir.

## Ders deneyi

1. Başlangıç için UCSD Ped2'yi kullan. Eğitim kliplerinin bir bölümünü normal doğrulama için ayır. Veri kümesi kare dizileri halinde dağıtıldığı için bu sürümde her klibi aynı FPS ve kare sırasıyla ayrı bir videoya dönüştür. Test etiketlerindeki kare numaralarını koru.
2. Test kliplerinde kare düzeyinde ROC-AUC ve Average Precision (AP) raporla. Birden çok klip için tüm (etiket, skor) çiftlerini birleştirerek genel metrikleri hesapla. Yerel değerlendirme komutu bir klibi değerlendirir ve iki etiket sınıfı gerektirir.
3. Koşma ve kavga hipotezlerini, bu olayları kare düzeyinde etiketleyen ayrı test kayıtlarıyla incele. Olay türü bilgisi değerlendirmede kullanılır. Modelin çıktısı tek bir anomali skorudur.
4. Skoru zaman grafiğine aktar ve etiketi bilinen örneklerde yanlış alarmları ve kaçırılan olayları incele. Kamera sarsıntısı, gölgeler ve FPS farkı hareket özelliklerini değiştirebilir. Düşük hareketli olaylar bu model için özellikle zor olabilir.

Veri kaynağı: [UCSD Anomaly Detection Dataset](https://www.svcl.ucsd.edu/projects/anomaly/dataset.htm).
