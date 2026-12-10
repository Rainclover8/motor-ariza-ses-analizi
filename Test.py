import kagglehub
import os
import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Kaggle'dan inen veri setinin yolu
path = kagglehub.dataset_download("sumairaziz/subf-v2-0-dataset-bearing-faults-sound-data")

OUTPUT_DIR = "spektrogram_veriseti"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("CSV'ler okunuyor, etiketleniyor ve resme çevriliyor...")

# Saatlerce beklememek için her sınıftan (arızadan) alınacak maksimum dosya sayısı
MAX_DOSYA = 150 
islenen_sayisi = {}

for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(".csv"):
            # "S_OR(1502).csv" -> Sınıf (Arıza) Adı: "S_OR"
            sinif_adi = file.split('(')[0] 
            
            # Sınıf klasörünü oluştur (PyTorch ImageFolder yapısı için)
            sinif_klasoru = os.path.join(OUTPUT_DIR, sinif_adi)
            os.makedirs(sinif_klasoru, exist_ok=True)
            
            # Eğer bu arıza türünden yeterince resim ürettiysek sonrakine geç
            if islenen_sayisi.get(sinif_adi, 0) >= MAX_DOSYA:
                continue
            
            csv_path = os.path.join(root, file)
            
            try:
                # CSV'yi başlıksız (header=None) oku ve tek boyutlu numpy dizisine çevir
                df = pd.read_csv(csv_path, header=None)
                y = df.values.flatten().astype(np.float32)
                
                # Sinyal çok kısaysa veya hatalıysa atla
                if len(y) < 100: 
                    continue
                
                # Sayısal veriyi Mel-Spektrograma (ısı haritasına) dönüştür
                melspectrogram = librosa.feature.melspectrogram(y=y, sr=22050, n_mels=128)
                log_melspectrogram = librosa.power_to_db(melspectrogram, ref=np.max)
                
                # Görüntüyü eksenler olmadan saf piksel olarak kaydet
                plt.figure(figsize=(5, 5))
                librosa.display.specshow(log_melspectrogram, sr=22050)
                plt.axis('off')
                
                kayit_adi = file.replace(".csv", ".jpg")
                kayit_yolu = os.path.join(sinif_klasoru, kayit_adi)
                
                plt.savefig(kayit_yolu, bbox_inches='tight', pad_inches=0)
                plt.close()
                
                # Hangi sınıftan kaç tane işlediğimizi takip et
                islenen_sayisi[sinif_adi] = islenen_sayisi.get(sinif_adi, 0) + 1
                print(f"[{sinif_adi}] klasörüne kaydedildi: {kayit_adi}")
                
            except Exception as e:
                print(f"Hata olustu ({file}): {e}")

print("\n--- İŞLEM TAMAM ---")
print("Eğitim için üretilen veri seti dağılımı:", islenen_sayisi)