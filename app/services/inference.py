from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


def run_inference(model, input_tensor: torch.Tensor, device: torch.device) -> Dict[str, object]:
    with torch.no_grad():
        input_tensor = input_tensor.to(device)
        outputs = model(input_tensor)
        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]
        probs = F.softmax(outputs, dim=1)
        top1_prob, top1_idx = torch.max(probs, dim=1)

        return {
            "probs": probs.cpu(),
            "top1_prob": float(top1_prob.item()),
            "top1_idx": int(top1_idx.item()),
        }


def decode_predictions(
    probs: torch.Tensor,
    topk: int = 3,
    class_map: Optional[dict] = None,
) -> List[dict]:
    values, indices = torch.topk(probs, k=min(topk, probs.shape[1]), dim=1)
    values = values.squeeze(0).tolist()
    indices = indices.squeeze(0).tolist()
    decoded = []
    for score, idx in zip(values, indices):
        label = class_map.get(idx, str(idx)) if class_map else str(idx)
        decoded.append({"label": label, "score": float(score), "index": int(idx)})
    return decoded


