import os
import sys
import torch
from torchvision import transforms
from PIL import Image
import numpy as np

# Yol ayarları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "models"))
sys.path.append(os.path.join(PROJECT_ROOT, "utils"))

from models.pix2vox_a import Pix2VoxA
from utils.voxel import save_binvox  # Klasik voxel kaydetme (opsiyonel)
from processed import binvox_rw     # binvox_rw ile kaydetme

# Basit konfigürasyon sınıfı
class DummyCfg:
    NETWORK = type('NETWORK', (), {
        'LEAKY_VALUE': 0.1,
        'TCONV_USE_BIAS': True  
    })

# Görseli uygun boyuta getirip tensöre çevir
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    img = Image.open(image_path).convert("RGB")
    img = transform(img)
    img = img.unsqueeze(0)   # [1, 3, 224, 224]
    img = img.unsqueeze(1)   # [1, 1, 3, 224, 224] (batch=1, views=1)

    return img

def main():
    input_path = os.path.join(PROJECT_ROOT, "processed", "input_clean.png")
    if not os.path.exists(input_path):
        print(f"❌ Görsel bulunamadı: {input_path}")
        return

    cfg = DummyCfg()
    model = Pix2VoxA(cfg)
    checkpoint_path = os.path.join(PROJECT_ROOT, "checkpoints", "pix2vox_a.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    def remove_module_prefix(state_dict):
        return {k.replace("module.", ""): v for k, v in state_dict.items()}

    model.encoder.load_state_dict(remove_module_prefix(checkpoint['encoder_state_dict']))
    #model.decoder.load_state_dict(remove_module_prefix(checkpoint['decoder_state_dict']))
    model.decoder.load_state_dict(
        remove_module_prefix(checkpoint['decoder_state_dict']),
        strict=False
    )
    model.merger.load_state_dict(remove_module_prefix(checkpoint['merger_state_dict']))

    model.eval()

    input_tensor = preprocess_image(input_path)  # [1,1,3,224,224]

    with torch.no_grad():
        output = model(input_tensor)  # Çıkış: (1, 32, 32, 32)
        output_np = output.squeeze().cpu().numpy()  # → (32, 32, 32)
        print("Output min:", output_np.min())
        print("Output max:", output_np.max())
        print("Output mean:", output_np.mean())

        # Float değerleri binary hale getir
        binary_vox = (output_np > 0.5).astype(np.bool_)

        # Voxel model nesnesi oluştu
        voxel_model = binvox_rw.Voxels(
            binary_vox,
            dims=[32, 32, 32],
            translate=[0.0, 0.0, 0.0],
            scale=1.0,
            axis_order='xyz'
        )

        # Kayıt klasörünü oluştur
        output_dir = os.path.join(PROJECT_ROOT, "processed")
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "output2.vox")

        # .vox dosyasına yaz
        with open(save_path, "wb") as f:
            binvox_rw.write(voxel_model, f)
        print("✅ .vox dosyası başarıyla binvox_rw ile kaydedildi:", save_path)

        # (Opsiyonel) Klasik yöntemle de kaydetmek istersen:
        # save_binvox(output_np, os.path.join(output_dir, "output_classic.vox"))

if __name__ == "__main__":
    main()
