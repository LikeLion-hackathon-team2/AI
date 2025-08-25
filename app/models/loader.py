import json
from typing import Any, Dict, Tuple, Optional

import torch


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def load_class_map(class_map_path: Optional[str]) -> Optional[Dict[int, str]]:
    if not class_map_path:
        return None
    try:
        with open(class_map_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Normalize keys to int
        return {int(k): v for k, v in data.items()}
    except FileNotFoundError:
        return None


def load_model(model_path: str, model_type: str, device_pref: str) -> Tuple[Any, torch.device]:
    device = _resolve_device(device_pref)
    if model_type.lower() == "torchscript":
        model = torch.jit.load(model_path, map_location=device)
    else:
        # Assume the file contains either a whole model or state_dict
        obj = torch.load(model_path, map_location=device)
        if hasattr(obj, "state_dict"):
            model = obj
        elif isinstance(obj, dict) and "state_dict" in obj:
            # Without architecture we cannot instantiate; try to load as is
            # This case typically requires user to define architecture. We raise a clear error.
            raise ValueError("state_dict provided without architecture. Use torchscript or provide model class.")
        else:
            model = obj

    model.eval()
    return model, device


