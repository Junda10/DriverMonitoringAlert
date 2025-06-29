import io
import time
import joblib
import numpy as np
import os
import csv
from datetime import datetime
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from ultralytics import YOLO
import pygame  # For audio playback

app = FastAPI()

# Labels
class_labels = {
    0: "Normal Driving",
    1: "Operating the Radio",
    2: "Reaching Behind"
}

# Load models
yolo_model = YOLO("yolov8m.pt")
cnn = models.resnet18()
cnn.fc = nn.Identity()
state = torch.load("PretrainCNN_99.75.pth", map_location="cpu")
state = {k: v for k, v in state.items() if not k.startswith("fc.")}
cnn.load_state_dict(state, strict=False)
cnn.eval()
svm = joblib.load("PretrainCNNSVM.pkl")

# Preprocessing
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Audio
pygame.mixer.init()
alert_sound = pygame.mixer.Sound("alert.mp3")
last_alert_time = 0
ALERT_COOLDOWN = 5  # seconds

# Logging Setup
log_dir = "logged_frames"
os.makedirs(log_dir, exist_ok=True)

log_file = None  # global placeholder
session_index = 0
def start_new_video_session():
    global log_file, session_index
    global behavior_confidence, behavior_latency, behavior_count  # Reset global tracking variables

    # 🔄 Reset behavior stats for the new session
    behavior_confidence = {}
    behavior_latency = {}
    behavior_count = {}

    existing_logs = [f for f in os.listdir(log_dir) if f.startswith("tracking_logs_") and f.endswith(".csv")]
    session_index = len(existing_logs) + 1
    log_file = os.path.join(log_dir, f"tracking_logs_{session_index}.csv")

    if not os.path.exists(log_file):
        with open(log_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "timestamp", "frame_path", "predicted_label",
                "confidence", "alert_delay", "latency_ms",
                "avg_confidence_per_behavior", "avg_latency_per_behavior"
            ])
start_new_video_session()

latency_history = []
behavior_confidence = {}
behavior_latency = {}
behavior_count = {}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    start_time = time.perf_counter()
    global last_alert_time

    content = await file.read()
    img = Image.open(io.BytesIO(content)).convert("RGB")
    img_np = np.array(img)

    # YOLO person detection
    results = yolo_model(img_np, classes=[0], verbose=False)
    boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
    num_persons = len(boxes_xyxy)

    if num_persons == 0:
        return {
            "class": -1,
            "label": "No person",
            "score": 0.0,
            "persons": 0,
            "boxes": []
        }

    # CNN + SVM classification
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        feat = cnn(x).numpy()
    probs = svm.predict_proba(feat)[0]  # Get probabilities for all classes
    pred = int(np.argmax(probs))        # Highest probability class
    confidence = float(probs[pred])     # Confidence score (0.0 to 1.0)
    label = class_labels.get(pred, "Unknown")

    current_time = time.time()
    alert_delay = 0.0
    
    THRESHOLD = 0.40
    if confidence < THRESHOLD:
        label = "Unknown Behavior"
    # Play alert if distracted
    if label != "Normal Driving":
        if current_time - last_alert_time >= ALERT_COOLDOWN:
            try:
                alert_sound.play()
            except Exception as e:
                print("Alert failed:", e)
            alert_delay = round(current_time - last_alert_time, 2)
            last_alert_time = current_time

    # Draw bounding boxes and label
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for box in boxes_xyxy:
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(y1 - 10, 0)), label, fill="red", font=font)

    # Save annotated frame
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    frame_path = os.path.join(log_dir, f"frame_{timestamp}_{label.replace(' ', '_')}.jpg")
    img.save(frame_path)
    
    end_time = time.perf_counter()
    latency_ms = round((end_time - start_time) * 1000, 2)
    latency_history.append(latency_ms)
    # Initialize if new behavior
    if label not in behavior_confidence:
        behavior_confidence[label] = 0.0
        behavior_latency[label] = 0.0
        behavior_count[label] = 0

    # Update tracking
    behavior_confidence[label] += confidence * 100  # Convert to %
    behavior_latency[label] += latency_ms
    behavior_count[label] += 1

    # Compute averages
    avg_conf = round(behavior_confidence[label] / behavior_count[label], 2)
    avg_lat = round(behavior_latency[label] / behavior_count[label], 2)

    # Log data
    with open(log_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp,
            frame_path,
            label,
            round(confidence * 100, 2),
            alert_delay,
            latency_ms,
            avg_conf,
            avg_lat
        ])

    return {
        "class": pred,
        "label": label,
        "score": round(confidence * 100, 2),
        "persons": num_persons,
        "boxes": boxes_xyxy.tolist(),
        "timestamp": timestamp,
        "frame": frame_path,
        "alert_delay": alert_delay,
        "latency_ms": latency_ms
    }
    
@app.get("/latency/")
async def get_average_latency():
    if not latency_history:
        return {"average_latency_ms": 0.0, "count": 0}
    avg_latency = round(sum(latency_history) / len(latency_history), 2)
    return {
        "average_latency_ms": avg_latency,
        "total_predictions": len(latency_history)
    }
@app.get("/start_video_session/")
async def start_video_session():
    start_new_video_session()
    return {"message": f"New video session {session_index} started."}

app.mount("/", StaticFiles(directory="frontend", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
