import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import glob
import random

# 1. Model Mimarisi (Eğitimdeki ile Birebir Aynı Olmalı)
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

model = SesArizaCNN(num_classes=len(siniflar)).to(device)
model.load_state_dict(torch.load("motor_ariza_modeli.pth", map_location=device))
model.eval() 

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def tahmin_et(resim_yolu):
    image = Image.open(resim_yolu).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs.data, 1)
        return siniflar[predicted.item()]

# --- YENİ TEST KISMI ---
# Klasördeki tüm jpg resimlerini bul
test_resimleri = glob.glob("spektrogram_veriseti/*/*.jpg")

if test_resimleri:
    # Rastgele bir resim seç
    test_resmi = random.choice(test_resimleri)
    sonuc = tahmin_et(test_resmi)
    
    print(f"\nİncelenen Dosya: {test_resmi}")
    print(f"Yapay Zeka Tahmini: {sonuc}")
    
    if sonuc == 'S_N':
        print("Durum: MOTOR SAĞLIKLI (Normal Çalışma)")
    elif sonuc == 'S_IR':
        print("Durum: İÇ BİLEZİK ARIZASI TESPİT EDİLDİ (Sürtme/Vuruntu)")
    elif sonuc == 'S_OR':
        print("Durum: DIŞ BİLEZİK ARIZASI TESPİT EDİLDİ (Rulman Hasarı)")
else:
    print("HATA: 'spektrogram_veriseti' klasöründe hiç resim bulunamadı!")