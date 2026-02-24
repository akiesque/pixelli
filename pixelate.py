import os

import torch
from PIL import Image
import torchvision.transforms as T

try:
    # Prefer the trained model definition in train/model_def.py
    from train.model_def import PixelAutoencoder  # type: ignore
except ImportError:
    try:
        # Fallback to a local model_def.py if present
        from model_def import PixelAutoencoder  # type: ignore
    except ImportError:
        # Final fallback no-op model so the app can run even if model_def or weights are missing.
        class PixelAutoencoder(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x

base_size = (64, 64)

transform = T.Compose([
    T.Resize(base_size),
    T.ToTensor(),
])

def load_model(path="model/pixel_autoencoder.pt"):
    model = PixelAutoencoder()
    if os.path.exists(path):
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
    model.eval()
    return model

def apply_pixel_size(img: Image.Image, pixel_size: int) -> Image.Image:
    """Downsample then upsample to create pixelated effect, independent of model."""
    if pixel_size < 1:
        return img

    w, h = img.size
    small_w = max(1, w // pixel_size)
    small_h = max(1, h // pixel_size)

    small = img.resize((small_w, small_h), Image.NEAREST)
    pixelated = small.resize((w, h), Image.NEAREST)
    return pixelated


def upscale_final(img: Image.Image, scale_factor: int) -> Image.Image:
    """Final upscale to show a big preview without losing the blocky look."""
    if scale_factor <= 1:
        return img

    w, h = img.size
    return img.resize((w * scale_factor, h * scale_factor), Image.NEAREST)


def pixelify(model, image_bytes, pixel_size: int = 8, scale_factor: int = 4):
    img = Image.open(image_bytes).convert("RGB")

    # Apply classic pixelation on top of (or instead of) the model output.
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(x).squeeze().permute(1, 2, 0).numpy()

    out_img = (out * 255).astype("uint8")
    out_pil = Image.fromarray(out_img)

    out_pil = apply_pixel_size(out_pil, pixel_size)
    out_pil = upscale_final(out_pil, scale_factor)

    return out_pil
