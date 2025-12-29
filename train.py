#Eğitim Döngüsü

import torch
import torch.nn as nn
import torch.optim as optim
from model import get_model
from utils import get_data_loaders

# 1. Cihaz 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Eğitim {device} üzerinde yapılacak.")

# 2. Verileri ve Sınıfları Yükle
train_loader, val_loader, classes = get_data_loaders(batch_size=32)
num_classes = len(classes)

# 3. Modeli Hazırla
model = get_model(num_classes).to(device)

# 4. Kayıp Fonksiyonu ve Optimizer (Hızlandırıcı)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# 5. Eğitim Döngüsü
epochs = 5 

print("Eğitim Başlıyor...")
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
    
    print(f"Epoch [{epoch+1}/{epochs}] - Kayıp: {running_loss/len(train_loader):.4f}")

# 6. Modeli Kaydet 
torch.save(model.state_dict(), 'plant_model.pth')
print("Model başarıyla 'plant_model.pth' olarak kaydedildi!")