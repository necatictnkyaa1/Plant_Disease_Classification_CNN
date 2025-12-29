# Model Mimarisi

import torch.nn as nn
from torchvision import models

def get_model(num_classes):
    # Hazır eğitilmiş ResNet18 modelini yüklüyorum
    # Bu model daha önce milyonlarca resimle eğitildiği için şekilleri/renkleri zaten biliyor.
    model = models.resnet18(weights='IMAGENET1K_V1')
    
    # 2. Katmanları Dondur (Freeze)
    # Modelin önceden öğrendiği genel bilgileri bozmamak için alt katmanları eğitmiyoruz.
    for param in model.parameters():
        param.requires_grad = False
    
    # 3. Çıkış Katmanını Güncelle (Fine-tuning)
    # ResNet normalde 1000 nesne tanır. Biz onu kendi bitki sayısı (num_classes) kadar tanıyacak şekilde değiştiriyoruz.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model