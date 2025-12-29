# Bitki Hastalıkları Tespit Projesi

Bu proje, **PlantVillage** veri setini kullanarak bitki yapraklarındaki hastalıkları sınıflandırmak amacıyla geliştirilmiştir.

## Teknik Detaylar
- **Model:** ResNet18 (Transfer Learning yöntemi kullanılmıştır).
- **Kütüphane:** PyTorch.
- **Yöntem:** Önceden eğitilmiş ağırlıklar korunarak son katman 38 farklı hastalık sınıfına göre yeniden eğitilmiştir.

## Klasör Yapısı
- `raw/`: Ham veri seti.
- `train/` & `val/`: Eğitim ve doğrulama için ayrılmış veriler.
- `model.py`: Sinir ağı mimarisi.
- `predict.py`: Eğitilmiş modeli kullanarak tahmin yapma scripti.

## Nasıl Kullanılır?
`predict.py` içerisindeki fonksiyonu kullanarak herhangi bir bitki yaprağı fotoğrafının hastalığını tespit edebilirsiniz.

## Model Dosyası
Bu projenin eğitilmiş model ağırlıkları (`plant_model.pth`), dosya boyutu GitHub sınırlarını aştığı için harici olarak paylaşılmıştır. 

Modeli indirmek için: [https://drive.google.com/file/d/1zdF8YVs3MhqTaXRMjFe7IHJvp6SOzm-C/view?usp=sharing]

*Not: İndirdiğiniz dosyayı projenin ana dizinine koyarak `predict.py` scriptini çalıştırabilirsiniz.*