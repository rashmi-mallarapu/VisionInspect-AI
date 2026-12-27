
from pathlib import Path
from datetime import datetime, timedelta, timezone
import gc
import io
import json
import os
import threading

import jwt
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from jwt import InvalidTokenError
from PIL import Image, UnidentifiedImageError
from pwdlib import PasswordHash
from pydantic import BaseModel
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    Query,
    Depends,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from torchvision import transforms

from ML.autoencoder import ConvAutoencoder
from ML.patchcore import PatchCore
from ML.unet import UNet


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

USERNAME = os.getenv("VISIONINSPECT_USERNAME")
PASSWORD_HASH = os.getenv("VISIONINSPECT_PASSWORD_HASH")
SECRET_KEY = os.getenv("VISIONINSPECT_SECRET_KEY")

if not USERNAME or not PASSWORD_HASH or not SECRET_KEY:
    raise RuntimeError(
        "Authentication configuration missing. "
        "Check the environment variables."
    )

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

password_hasher = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUTOENCODER_PATH = ROOT / "models" / "bottle_autoencoder.pt"
PATCHCORE_PATH = ROOT / "models" / "bottle_patchcore.pt"
PATCHCORE_THRESHOLD_PATH = ROOT / "results" / "patchcore" / "thresholds.json"
UNET_PATH = ROOT / "models" / "bottle_unet.pt"

IMAGE_SIZE = 128

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    transforms.ToTensor(),
])

UNET_DEVICE = torch.device("cpu")
UNET_PROBABILITY_THRESHOLD = 0.5
PATCH_PIXEL_THRESHOLD = 0.31928664237260795


# --------------------------------------------------
# LAZY MODEL LOADING
# Only one model is kept in memory at a time.
# --------------------------------------------------

active_model = None
active_model_name = None

MODEL_LOCK = threading.RLock()


def release_active_model():
    global active_model, active_model_name

    active_model = None
    active_model_name = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_autoencoder():
    if not AUTOENCODER_PATH.is_file():
        raise FileNotFoundError(
            f"Autoencoder checkpoint not found: {AUTOENCODER_PATH}"
        )

    checkpoint = torch.load(
        AUTOENCODER_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = ConvAutoencoder().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_threshold = float(checkpoint["image_threshold"])
    pixel_threshold = float(checkpoint["pixel_threshold"])

    del checkpoint
    gc.collect()

    return model, {
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
    }


def load_patchcore():
    if not PATCHCORE_PATH.is_file():
        raise FileNotFoundError(
            f"PatchCore checkpoint not found: {PATCHCORE_PATH}"
        )

    if not PATCHCORE_THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"PatchCore threshold file not found: "
            f"{PATCHCORE_THRESHOLD_PATH}"
        )

    with PATCHCORE_THRESHOLD_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        thresholds = json.load(file)

    model = PatchCore(
        device=str(DEVICE),
        pretrained=True,
    )

    model.load_memory_bank(PATCHCORE_PATH)
    model.encoder.eval()

    return model, {
        "image_threshold": float(thresholds["image_threshold"]),
        "pixel_threshold": PATCH_PIXEL_THRESHOLD,
    }


def load_unet():
    if not UNET_PATH.is_file():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {UNET_PATH}"
        )

    checkpoint = torch.load(
        UNET_PATH,
        map_location="cpu",
        weights_only=False,
    )

    required_metadata = {
        "architecture": "UNet",
        "category": "bottle",
        "base_channels": 32,
        "image_size": 128,
        "normalization": "resize_128_totensor_0_1",
        "official_mvtec_benchmark": False,
        "test_samples_used_for_training_threshold_or_checkpoint": False,
        "best_epoch": 48,
        "checkpoint_selected_by": "lowest validation loss",
    }

    for key, expected_value in required_metadata.items():
        actual_value = checkpoint.get(key)

        if actual_value != expected_value:
            raise RuntimeError(
                f"Invalid U-Net checkpoint metadata for '{key}': "
                f"expected {expected_value!r}, got {actual_value!r}."
            )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "U-Net checkpoint has no model_state_dict."
        )

    model = UNet(base_channels=32)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    del checkpoint
    gc.collect()

    return model, {}


def get_selected_model(model_name):
    global active_model, active_model_name

    if active_model_name == model_name and active_model is not None:
        return active_model

    # Release the previous model before loading another.
    release_active_model()

    if model_name == "autoencoder":
        model, _ = load_autoencoder()

    elif model_name == "patchcore":
        model, _ = load_patchcore()

    elif model_name == "unet":
        model, _ = load_unet()

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    active_model = model
    active_model_name = model_name

    return active_model


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


def create_access_token(username: str):
    expires = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": username,
        "exp": expires,
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )

        username = payload.get("sub")

        if username != USERNAME:
            raise credentials_exception

        return username

    except InvalidTokenError:
        raise credentials_exception


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="VisionInspect-AI API",
    version="2.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:4174",
        "http://127.0.0.1:4174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# BASIC ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "VisionInspect-AI API is running",
        "category": "bottle",
        "available_models": [
            "autoencoder",
            "patchcore",
            "unet",
        ],
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": {
            "autoencoder": (
                active_model_name == "autoencoder"
            ),
            "patchcore": (
                active_model_name == "patchcore"
            ),
            "unet": (
                active_model_name == "unet"
            ),
        },
        "active_model": active_model_name,
        "device": str(DEVICE),
    }


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@app.post("/auth/login")
def login(credentials: LoginRequest):
    if credentials.username != USERNAME:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    try:
        password_valid = password_hasher.verify(
            credentials.password,
            PASSWORD_HASH,
        )
    except Exception:
        password_valid = False

    if not password_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    access_token = create_access_token(
        credentials.username
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "username": credentials.username,
    }


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

def get_heatmap_dimensions(width, height):
    scale = min(1.0, 450.0 / max(width, height))
    return (
        max(1, round(height * scale)),
        max(1, round(width * scale)),
    )


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query(
        "autoencoder",
        alias="model",
    ),
    current_user: str = Depends(get_current_user),
):
    if model_name not in {
        "autoencoder",
        "patchcore",
        "unet",
    }:
        raise HTTPException(
            status_code=400,
            detail="Model must be 'autoencoder', 'patchcore', or 'unet'.",
        )

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    try:
        with Image.open(io.BytesIO(contents)) as image:
            original = image.convert("RGB")

        width, height = original.size

    except (OSError, UnidentifiedImageError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    # Prevent simultaneous model loading/inference from
    # multiplying peak memory usage.
    with MODEL_LOCK:
        try:
            model = get_selected_model(model_name)

            tensor = TRANSFORM(original).unsqueeze(0)

            if model_name == "unet":
                tensor = tensor.to(UNET_DEVICE)

                with torch.inference_mode():
                    logits = model(tensor)
                    probabilities = torch.sigmoid(logits)

                if not torch.isfinite(probabilities).all().item():
                    raise HTTPException(
                        status_code=500,
                        detail="U-Net produced non-finite probabilities.",
                    )

                binary_mask = (
                    probabilities >= UNET_PROBABILITY_THRESHOLD
                ).to(torch.uint8)

                probability_map = (
                    probabilities.squeeze(0)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .tolist()
                )

                mask_array = (
                    binary_mask.squeeze(0)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .tolist()
                )

                defect_pixel_count = int(
                    binary_mask.sum().item()
                )

                total_pixels = int(binary_mask.numel())

                defect_pixel_fraction = (
                    defect_pixel_count / total_pixels
                )

                max_defect_probability = float(
                    probabilities.max().item()
                )

                prediction = (
                    "defective"
                    if defect_pixel_count > 0
                    else "normal"
                )

                response = {
                    "filename": file.filename,
                    "model": "unet",
                    "prediction": prediction,
                    "result_type": "experimental_segmentation",
                    "experimental": True,
                    "official_mvtec_benchmark": False,
                    "probability_threshold": UNET_PROBABILITY_THRESHOLD,
                    "threshold_tuned_on_test_masks": False,
                    "note": (
                        "Experimental U-Net segmentation. The model was "
                        "trained on 37 images from an internal split of "
                        "labeled MVTec bottle test images. These results "
                        "are not an untouched official MVTec benchmark. "
                        "Prediction is based on whether at least one pixel "
                        "reaches the probability threshold."
                    ),
                    "original_width": width,
                    "original_height": height,
                    "probability_map_width": 128,
                    "probability_map_height": 128,
                    "probability_map": probability_map,
                    "mask_width": 128,
                    "mask_height": 128,
                    "defect_mask": mask_array,
                    "defect_pixel_count": defect_pixel_count,
                    "defect_pixel_fraction": defect_pixel_fraction,
                    "max_defect_probability": max_defect_probability,
                }

                del logits
                del probabilities
                del binary_mask
                del tensor

                return response

            tensor = tensor.to(DEVICE)

            with torch.inference_mode():

                if model_name == "autoencoder":
                    # Thresholds are read from the selected checkpoint.
                    # They are kept in the active model's metadata.
                    checkpoint = torch.load(
                        AUTOENCODER_PATH,
                        map_location="cpu",
                        weights_only=False,
                    )

                    image_threshold = float(
                        checkpoint["image_threshold"]
                    )
                    pixel_threshold = float(
                        checkpoint["pixel_threshold"]
                    )

                    del checkpoint
                    gc.collect()

                    reconstruction = model(tensor)

                    squared_error = (
                        reconstruction - tensor
                    ) ** 2

                    image_score = float(
                        squared_error.mean().item()
                    )

                    pixel_error = squared_error.mean(
                        dim=1,
                        keepdim=True,
                    )

                    heatmap = F.interpolate(
                        pixel_error,
                        size=get_heatmap_dimensions(width, height),
                        mode="bilinear",
                        align_corners=False,
                    )

                else:
                    with PATCHCORE_THRESHOLD_PATH.open(
                        "r", encoding="utf-8"
                    ) as threshold_file:
                        patch_thresholds = json.load(
                            threshold_file
                        )

                    image_threshold = float(
                        patch_thresholds["image_threshold"]
                    )
                    pixel_threshold = PATCH_PIXEL_THRESHOLD

                    output = model.predict(tensor)

                    image_score = float(
                        output["anomaly_scores"][0].item()
                    )

                    heatmap = F.interpolate(
                        output["heatmaps"],
                        size=get_heatmap_dimensions(width, height),
                        mode="bilinear",
                        align_corners=False,
                    )

                heatmap_array = (
                    heatmap.squeeze()
                    .cpu()
                    .numpy()
                    .tolist()
                )

            prediction = (
                "defective"
                if image_score > image_threshold
                else "normal"
            )

            response = {
                "filename": file.filename,
                "model": model_name,
                "prediction": prediction,
                "anomaly_score": image_score,
                "image_threshold": image_threshold,
                "pixel_threshold": pixel_threshold,
                "original_width": width,
                "original_height": height,
                "heatmap_width": get_heatmap_dimensions(width, height)[1],
                "heatmap_height": get_heatmap_dimensions(width, height)[0],
                "heatmap": heatmap_array,
            }

            del tensor
            del heatmap
            if model_name == "autoencoder":
                del reconstruction
                del squared_error
                del pixel_error
            else:
                del output

            gc.collect()

            return response

        finally:
            # Release request-specific image memory.
            del contents
            del original
            gc.collect()
