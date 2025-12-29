import torch
from PIL import Image
from model import get_model
from utils import get_data_loaders
import torchvision.transforms as transforms

def predict(image_path):
    # 1. Cihaz ve Veri Ayarları
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Sınıf isimlerini almak için loader'ı kullanıyoruz
    _, _, classes = get_data_loaders()
    
    # 2. Modeli Yükle ve Hazırla
    model = get_model(len(classes))
    model.load_state_dict(torch.load('plant_model.pth', map_location=device))
    model.to(device)
    model.eval() # Modeli değerlendirme moduna al
    
    # 3. Görüntüyü İşle (Modelin beklediği formata getiriyoruz)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device) # Batch boyutu ekle
    
    # 4. Tahmin Yap
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)
        result = classes[predicted.item()]
        
    return result

if __name__ == "__main__":
    # Test etmek için bir resim yolu girin (Örn: 'test.jpg')
    # img_path = 'bir_bitki_resmi.jpg' 
    # print(f"Tahmin Edilen Hastalık: {predict(img_path)}")
    print("Tahmin sistemi hazır. Kullanmak için bir resim yolu verin.")