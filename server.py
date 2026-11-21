"""
QR SCAM SHIELD v2.0 — Production FastAPI Web Server
High-Performance REST API and Interactive Cyber Defense Dashboard
Developed by Naman Arora
"""

import os
import io
import cv2
import base64
import numpy as np
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from qr_pipeline import QRPipeline

# Resolve project base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(
    title="QR Scam Shield API",
    description="Multi-Modal AI System for Real-Time QR Phishing (Quishing), Physical Tamper, and Payment Fraud Defense",
    version="2.0.0"
)

# Mount static and templates
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Initialize Pipeline on startup
print("Initializing QR Scam Shield Multi-Modal AI Engine...")
pipeline = QRPipeline()
print("Pipeline ready.")


class Base64ScanRequest(BaseModel):
    image_base64: str


def cv_image_to_base64_jpeg(img: np.ndarray, quality: int = 90) -> str:
    """Encodes OpenCV image array directly to base64 JPEG data URL."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, buffer = cv2.imencode(".jpg", img, encode_param)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def draw_annotated_box(img: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    """Draws security bounding box and verdict banner onto image."""
    annotated = img.copy()
    if not result.get("success") or not result.get("detection", {}).get("box"):
        return annotated

    x1, y1, x2, y2 = result["detection"]["box"]
    v = result.get("verdict", {})
    status = v.get("status", "scam" if v.get("is_scam") else "safe")

    if status in ["scam", "clipped_damage", "tampered"]:
        color = (50, 50, 239)   # Red (BGR)
        label = "THREAT / SCAM"
    elif status in ["raw_data", "unreadable"]:
        color = (11, 158, 245)  # Amber (BGR)
        label = "NON-STANDARD" if status == "raw_data" else "UNREADABLE"
    else:
        color = (129, 185, 16)  # Green (BGR)
        label = "SAFE / AUTHENTIC"

    # Draw box
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

    # Draw top banner
    banner_w = min(annotated.shape[1] - x1, 180)
    cv2.rectangle(annotated, (x1, max(0, y1 - 32)), (x1 + banner_w, y1), color, -1)
    cv2.putText(
        annotated,
        label,
        (x1 + 8, max(22, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    return annotated


@app.get("/", response_class=FileResponse)
async def serve_dashboard():
    """Serves the cybersecurity dashboard web app."""
    return FileResponse(os.path.join(BASE_DIR, "templates", "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Silences browser favicon requests."""
    return HTMLResponse(content="", status_code=204)


@app.get("/api/health")
async def health_check():
    """System health check and loaded model information."""
    return {
        "status": "online",
        "system": "QR Scam Shield v2.0",
        "yolo_model": "YOLOv8 QR Localization (Ultralytics)",
        "classifier_model": pipeline.classifier_name,
        "feature_count": len(pipeline.feature_names),
        "developer": "Naman Arora"
    }


@app.post("/api/scan")
async def scan_qr_file(file: UploadFile = File(...)):
    """
    Scans an uploaded QR image file (JPEG, PNG, WebP) and returns full multi-modal security verdict.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image file.")

    result = pipeline.run(img)
    annotated_img = draw_annotated_box(img, result)
    annotated_b64 = cv_image_to_base64_jpeg(annotated_img)

    return {
        "success": result["success"],
        "detection": result.get("detection", {}),
        "decoder_method": result.get("decoder_method", "NONE"),
        "decoded_payload": result.get("decoded_payload", ""),
        "verdict": result.get("verdict", {}),
        "features": result.get("features", {}),
        "annotated_image": annotated_b64
    }


@app.post("/api/scan-base64")
async def scan_qr_base64(req: Base64ScanRequest):
    """
    Scans a base64-encoded image string (useful for live webcam capture from frontend).
    """
    data = req.image_base64
    if "," in data:
        data = data.split(",")[1]

    try:
        raw_bytes = base64.b64decode(data)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.")

    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode base64 image data.")

    result = pipeline.run(img)
    annotated_img = draw_annotated_box(img, result)
    annotated_b64 = cv_image_to_base64_jpeg(annotated_img)

    return {
        "success": result["success"],
        "detection": result.get("detection", {}),
        "decoder_method": result.get("decoder_method", "NONE"),
        "decoded_payload": result.get("decoded_payload", ""),
        "verdict": result.get("verdict", {}),
        "features": result.get("features", {}),
        "annotated_image": annotated_b64
    }


@app.get("/api/samples")
async def get_test_samples():
    """Provides curated preloaded attack scenarios for live demonstration."""
    samples = [
        {
            "id": "ebay_quishing",
            "name": "eBay Seller Quishing",
            "type": "Subdomain Impersonation + Typosquatting",
            "severity": "CRITICAL",
            "description": "Deceptive seller verification link prepending 'ebay' on lookalike apex domain.",
            "url": "https://ebay.sellerverifi-864365.com/tu5kqzds"
        },
        {
            "id": "p2p_reverse_trap",
            "name": "Marketplace Reverse Payment Trap",
            "type": "EMVCo Outbound P2P Transfer",
            "severity": "CRITICAL",
            "description": "Initiates direct fund transfer to fraudster 'Mary Jane Magoya' under pretext of receiving store payout.",
            "url": "00020101021127780012com.p2pqrpay...Mary Jane Magoya..."
        },
        {
            "id": "vinted_typosquat",
            "name": "Vinted Visual Typosquatting",
            "type": "Visual Character Substitution ('l' for 'i')",
            "severity": "CRITICAL",
            "description": "Spoofs Vinted with 'vlnted', weaponized with automated campaign token and .info TLD.",
            "url": "https://vlnted-gb.id5646238.info/getpayment/190520217"
        },
        {
            "id": "cielo_clipped",
            "name": "Cielo Brazilian Gateway Phishing",
            "type": "Edge-Clipped Finder Patterns + Path Impersonation",
            "severity": "HIGH",
            "description": "Left finder patterns cut off by 4px; recovered via Stage 7 Reconstruction.",
            "url": "cliva.com.br/-/cielo.com.br-explosao/-/"
        },
        {
            "id": "wikipedia_authentic",
            "name": "Authentic Educational QR",
            "type": "Legitimate Clean URL",
            "severity": "SAFE",
            "description": "Official Wikipedia encyclopedia entry with valid standard quiet zones.",
            "url": "https://en.wikipedia.org/wiki/QR_code"
        }
    ]
    return samples


if __name__ == "__main__":
    import uvicorn
    # Read dynamic PORT from cloud environment (Render/Heroku/Railway) or fallback to 8000
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port)
