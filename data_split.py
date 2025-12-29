import os
import shutil
import random

# Yollar
raw_dir = 'raw'
train_dir = 'train'
val_dir = 'val'

# Tüm hastalık sınıflarını listele
classes = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]

print(f"{len(classes)} sınıf bulundu. Dağıtılıyor...")

for cls in classes:
    # Train ve val altında sınıf klasörlerini oluştur
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    
    # Resimleri listele ve karıştır
    src_path = os.path.join(raw_dir, cls)
    images = os.listdir(src_path)
    random.shuffle(images)
    
    # Ayrım noktası
    split_idx = int(len(images) * 0.8)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    # Kopyala raw klasorunu yedek bırakmak için 
    for img in train_images:
        shutil.copy(os.path.join(src_path, img), os.path.join(train_dir, cls, img))
    for img in val_images:
        shutil.copy(os.path.join(src_path, img), os.path.join(val_dir, cls, img))

print("İşlem tamam! Veriler train ve val klasörlerine paylaştırıldı.")