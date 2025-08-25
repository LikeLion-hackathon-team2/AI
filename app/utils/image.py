from io import BytesIO
from typing import Tuple

from PIL import Image
import torch
from torchvision import transforms


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def read_image_from_bytes(data: bytes) -> Image.Image:
    image = Image.open(BytesIO(data))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def preprocess_image(image: Image.Image, transform: transforms.Compose) -> torch.Tensor:
    tensor = transform(image)
    # Add batch dimension
    return tensor.unsqueeze(0)


