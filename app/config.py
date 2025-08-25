# app/config.py
from typing import List, Optional
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    # App
    app_name: str = "Pium Freshness Inference API"

    # Model configuration
    model_path: str = Field(default="./best_model.pth", description="Path to the model file")
    model_type: str = Field(default="torchscript", description="'torchscript' or 'state_dict'")
    class_map_path: Optional[str] = Field(default=None, description="Optional JSON mapping of class indices to labels")

    # Inference configuration
    device: str = Field(default="auto", description="'cpu', 'cuda', or 'auto'")
    image_size: int = Field(default=224, description="Square size for resizing/cropping")

    # API configuration
    cors_origins: List[str] = Field(default_factory=lambda: ["*"], description="Allowed CORS origins for the API")

    # Performance
    num_workers: int = Field(default=1, description="Number of worker threads for preprocessing")

    # ✅ pydantic v1 스타일
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()