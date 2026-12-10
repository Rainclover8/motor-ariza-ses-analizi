import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# Mac M4 GPU'sunu (Metal) aktif etme
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Kullanılan İşlem Birimi: {device}")

# 1. Resimleri PyTorch'un anlayacağı formata (Tensör) çevirme ve boyutlandırma
transform = transforms.Compose([
    transforms.Resize((128, 128)), # Tüm spektrogramları 128x128 piksele sabitliyoruz
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Klasörden verileri okuma
dataset = datasets.ImageFolder(root="spektrogram_veriseti", transform=transform)
print(f"Bulunan Sınıflar: {dataset.classes}")

# Veriyi bölme (%80 Eğitim, %20 Test)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 2. CNN (Görüntü İşleme) Mimarisi
class SesArizaCNN(nn.Module):
    def __init__(self, num_classes):
        super(SesArizaCNN, self).__init__()
        # Özellik çıkarma katmanları (Filtreler)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        # Karar verme (Yapay Sinir Ağı) katmanları
        self.fc1 = nn.Linear(32 * 32 * 32, 128) 
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1) # Düzleştir (Flatten)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SesArizaCNN(num_classes=len(dataset.classes)).to(device)

# 3. Öğrenme Ayarları
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Eğitim Döngüsü
epochs = 10
print("--- Eğitim Başlıyor ---")
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    print(f"Epoch [{epoch+1}/{epochs}] - Hata (Loss): {running_loss/len(train_loader):.4f}")

# 5. Test ve Başarı Ölçümü
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("\n--- SONUÇ ---")
print(f"Test Doğruluğu (Accuracy): %{100 * correct / total:.2f}")

# Eğitilmiş modeli kaydet (İleride kameradan/mikrofondan canlı test etmek için)
torch.save(model.state_dict(), "motor_ariza_modeli.pth")
print("Model başarıyla kaydedildi: motor_ariza_modeli.pth")