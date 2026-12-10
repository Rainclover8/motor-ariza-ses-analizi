import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# 1. Model Mimarisi
class SesArizaCNN(nn.Module):
    def __init__(self, num_classes):
        super(SesArizaCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
siniflar = ['S_IR', 'S_N', 'S_OR']

# Modeli Yükle
model = SesArizaCNN(num_classes=len(siniflar)).to(device)
model.load_state_dict(torch.load("motor_ariza_modeli.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def sesi_analiz_et_ve_goster(ses_yolu):
    print(f"\n[ {ses_yolu} ] işleniyor... Lütfen bekleyin.")
    
    # 1. Sesi spektrograma çevir
    y, sr = librosa.load(ses_yolu, sr=22050, duration=22.0)
    melspectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_melspectrogram = librosa.power_to_db(melspectrogram, ref=np.max)
    
    # Modele vermek için arka planda eksensiz, saf resim kaydet
    gecici_resim = "gecici_spektrogram.jpg"
    plt.figure(figsize=(5, 5))
    librosa.display.specshow(log_melspectrogram, sr=sr)
    plt.axis('off')
    plt.savefig(gecici_resim, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 2. Resmi modele sun ve tahmini al
    image = Image.open(gecici_resim).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs.data, 1)
        ham_sonuc = siniflar[predicted.item()]
        
    # Geçici dosyayı temizle
    if os.path.exists(gecici_resim):
        os.remove(gecici_resim)
        
    # 3. Sonucu Türkçeleştir ve daha anlaşılır yap
    if ham_sonuc == 'S_N':
        durum_metni = "MOTOR SAĞLIKLI (Normal Çalışma)"
    elif ham_sonuc == 'S_IR':
        durum_metni = "ARIZA TESPİTİ: İÇ BİLEZİK / SÜRTME VURUNTUSU"
    elif ham_sonuc == 'S_OR':
        durum_metni = "ARIZA TESPİTİ: DIŞ BİLEZİK / MEKANİK HASAR"
    else:
        durum_metni = "Bilinmeyen Durum"

    print("-" * 50)
    print(f">>> YAPAY ZEKA KARARI: {durum_metni} <<<")
    print("-" * 50)
    print("Görsel analiz haritası ekranda açıldı. Kapatınca program sonlanacak.")

    # 4. GÖRSEL KIYASLAMA EKRANI (Kullanıcıya göster)
    plt.figure(figsize=(10, 5))
    plt.title(f"Sesin Yapay Zeka Isı Haritası\nSonuç: {durum_metni}", fontsize=14, fontweight="bold")
    librosa.display.specshow(log_melspectrogram, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
    plt.colorbar(format='%+2.0f dB', label="Ses Şiddeti (Desibel)")
    plt.tight_layout()
    plt.show() # Bu satır Mac'inde renkli bir analiz penceresi açar

# --- TEST KISMI ---
# Buraya test etmek istediğin sesin adını yaz
test_edilecek_ses = "normal.mp3" 

if os.path.exists(test_edilecek_ses):
    sesi_analiz_et_ve_goster(test_edilecek_ses)
else:
    print(f"HATA: '{test_edilecek_ses}' bulunamadı. Lütfen ses dosyasını klasöre ekleyin.")