# app/main.py
import os
from io import BytesIO

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import models, transforms

# ─────────────────────────────────────────────
# 환경 변수(선택): 모델 경로/라벨 커스터마이즈
# ─────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "./best_model.pth")  # 절대경로 하드코딩 대신 상대경로/ENV 사용
NUM_CLASSES = int(os.getenv("NUM_CLASSES", "3"))
CLASS_LABELS = os.getenv("CLASS_LABELS", "판매임박,양호,매우 신선").split(",")

# ─────────────────────────────────────────────
# FastAPI 앱 + CORS (스프링 도메인 넣어주세요)
# ─────────────────────────────────────────────
app = FastAPI(title="Pium Freshness Inference API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),  # 예: "http://localhost:8080,https://your-spring.com"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# 모델/전처리 준비 (앱 시작 시 1회)
# ─────────────────────────────────────────────
device = torch.device("cpu")  # 서버 환경이면 CPU 고정 권장

def build_model(num_classes: int) -> torch.nn.Module:
    # EfficientNet-B0 백본 불러오기 (weights=None로 사전가중치 다운로드 방지)
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    return model

def load_checkpoint_into_model(model: torch.nn.Module, ckpt_path: str) -> None:
    """
    다양한 체크포인트 포맷을 안전하게 로드:
    - torch.save(model.state_dict(), path) → dict of tensors
    - {'model_state': state_dict} 또는 {'state_dict': state_dict}
    - TorchScript 파일(.pt/.pth)은 여기서 다루지 않음
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        # 흔한 키 패턴들 대응
        if "model_state" in ckpt and isinstance(ckpt["model_state"], dict):
            state = ckpt["model_state"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        else:
            # 바로 state_dict일 수도 있음
            state = ckpt
        model.load_state_dict(state, strict=False)
    else:
        raise RuntimeError("Unexpected checkpoint format. Expected a dict-like state_dict.")

# 전처리: EfficientNet-B0 입력 규격
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 전역 모델
model = build_model(NUM_CLASSES)

@app.on_event("startup")
def on_startup() -> None:
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        load_checkpoint_into_model(model, MODEL_PATH)
        model.eval()
        print(f"[startup] model loaded: {MODEL_PATH} (classes={NUM_CLASSES})")
    except Exception as e:
        # 모델이 없어도 /health 등은 살려두고, /predict에서만 400을 주도록
        global model_load_error
        model_load_error = str(e)
        print(f"[startup][error] {model_load_error}")

# ─────────────────────────────────────────────
# 헬스체크
# ─────────────────────────────────────────────
@app.get("/health")
def health():
    ok = "model_load_error" not in globals()
    return {"status": "ok", "model_loaded": ok, "device": str(device)}

# ─────────────────────────────────────────────
# 예측 엔드포인트 (스프링에서 호출)
# ─────────────────────────────────────────────
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # 모델 준비 확인
    if "model_load_error" in globals():
        raise HTTPException(status_code=400, detail=f"Model not loaded: {model_load_error}")

    # 이미지 로드
    data = await file.read()
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # 전처리 + 추론
    with torch.no_grad():
        inputs = preprocess(img).unsqueeze(0).to(device)
        outputs = model(inputs)
        pred_idx = outputs.argmax(dim=1).item()

    # 응답 포맷 (스프링에서 그대로 쓰기 쉬운 구조)
    label = CLASS_LABELS[pred_idx] if 0 <= pred_idx < len(CLASS_LABELS) else str(pred_idx)
    freshness = {
        "grade": pred_idx + 1,   # 1,2,3
        "label": label
    }
    return JSONResponse(content={"freshness": freshness})