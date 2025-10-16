from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
# from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import uuid
import os
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
import logging
from contextlib import asynccontextmanager
import time
import base64
from typing import List, Dict
import io
from datetime import datetime
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
model = None
model_loaded = False
executor = ThreadPoolExecutor(max_workers=4)

# Configuration
MODEL_PATH = "best.pt"
OUTPUT_DIR = "outputs"
UPLOAD_DIR = "uploads"
MAX_IMAGE_SIZE = (800, 600)
CLEANUP_INTERVAL = 3600
FRAME_SKIP = 2  # Process every 2nd frame for video


# ====== Schema ======
class ChatMessage(BaseModel):
    question: str


# # ====== Load strawberry knowledge ======
# def load_strawberry_knowledge():
#     path = "data/strawberry_knowledge.txt"
#     if os.path.exists(path):
#         with open(path, "r", encoding="utf-8") as f:
#             return f.read()
#     return "Không có dữ liệu mô tả về trái dâu."


# strawberry_knowledge = load_strawberry_knowledge()


# ====== Model Loading ======
async def load_model():
    """Load YOLO model asynchronously"""
    global model, model_loaded
    try:
        logger.info("🍓 Starting model loading...")
        
        if not os.path.exists(MODEL_PATH):
            logger.error(f"❌ Model file not found at {MODEL_PATH}")
            logger.error("Please ensure 'best.pt' is in the same directory as this script")
            model_loaded = False
            return

        logger.info("🔧 Loading YOLO model...")
        loop = asyncio.get_event_loop()
        model = await loop.run_in_executor(executor, YOLO, MODEL_PATH)

        logger.info("🔥 Warming up model...")
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        await loop.run_in_executor(executor, model.predict, dummy_img, 0.5)

        model_loaded = True
        logger.info("✨ Model loaded and warmed up successfully!")
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        model_loaded = False


# ====== File Cleanup ======
def cleanup_old_files():
    """Clean up old generated files"""
    try:
        if os.path.exists(OUTPUT_DIR):
            now = time.time()
            for filename in os.listdir(OUTPUT_DIR):
                file_path = os.path.join(OUTPUT_DIR, filename)
                if os.path.isfile(file_path):
                    if now - os.path.getctime(file_path) > CLEANUP_INTERVAL:
                        os.remove(file_path)
                        logger.info(f"🗑️ Cleaned up old file: {filename}")
    except Exception as e:
        logger.error(f"Error during cleanup: {str(e)}")


async def periodic_cleanup():
    """Run cleanup periodically"""
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL)
        cleanup_old_files()


# ====== App Lifespan ======
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("🚀 Starting FastAPI application...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    asyncio.create_task(load_model())
    asyncio.create_task(periodic_cleanup())
    yield
    # Shutdown
    logger.info("🛑 Shutting down application...")
    executor.shutdown(wait=True)


# ====== FastAPI App ======
app = FastAPI(
    title="Strawberry Quality Checker API",
    description="ML-powered strawberry detection with image, video, and real-time support",
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====== Utility Functions ======
def resize_image(image: np.ndarray, max_size: tuple = MAX_IMAGE_SIZE) -> np.ndarray:
    """Resize image while maintaining aspect ratio"""
    height, width = image.shape[:2]
    max_width, max_height = max_size
    scale = min(max_width / width, max_height / height)
    
    if scale < 1:
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return image




# def process_frame_sync(img: np.ndarray, conf_threshold: float = 0.3) -> Dict:
#     """Process a single image and return detection results + annotated image (YOLOv11 version with NMS filtering)."""
#     try:
#         img_resized = resize_image(img)
#         results = model.predict(img_resized, conf=conf_threshold, iou=0.7, verbose=False)
#         boxes = results[0].boxes

#         annotated_img = img_resized.copy()
#         detections = []

#         for box in boxes:
#             cls_id = int(box.cls[0].item())
#             conf = float(box.conf[0].item())
#             raw_label = model.names[cls_id] if hasattr(model, "names") else f"class_{cls_id}"

#             if "ripe" in raw_label.lower():
#                 label = "ripe"
#                 color = (0, 255, 0)
#                 emoji = "🍓"
#                 message = "Dâu chín ngon!"
#             else:
#                 label = "unripe"
#                 color = (0, 0, 255)
#                 emoji = "🍏"
#                 message = "Dâu còn xanh!"

#             # Lấy bbox
#             x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

#             detections.append({
#                 "label": label,
#                 "confidence": round(conf * 100, 2),
#                 "bbox": [x1, y1, x2, y2],
#                 "emoji": emoji,
#                 "message": message
#             })

#         # === Lọc trùng (IoU-based NMS) ===
#         detections = remove_duplicate_detections(detections, iou_threshold=0.5)

#         # Vẽ lại khung sau khi lọc
#         for det in detections:
#             x1, y1, x2, y2 = det["bbox"]
#             color = (0, 255, 0) if det["label"] == "ripe" else (0, 0, 255)
#             cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
#             cv2.putText(
#                 annotated_img,
#                 f"{det['label']} {det['confidence']:.1f}% {det['emoji']}",
#                 (x1, y1 - 10),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.8,
#                 color,
#                 2
#             )

#         return {
#             "detections": detections,
#             "annotated_img": annotated_img
#         }

#     except Exception as e:
#         logger.error(f"Error processing frame: {str(e)}")
#         raise e
def process_frame_sync(img: np.ndarray, conf_threshold: float = 0.3) -> Dict:
    """Process a single image and return detection results + annotated image (YOLOv11 version with NMS filtering)."""
    try:
        img_resized = resize_image(img)
        results = model.predict(img_resized, conf=conf_threshold, iou=0.7, verbose=False)
        boxes = results[0].boxes

        annotated_img = img_resized.copy()
        detections = []

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = model.names[cls_id] if hasattr(model, "names") else f"class_{cls_id}"

            # DEBUG: Log nhãn thực từ model
            logger.info(f"🔍 DEBUG - Raw label: '{raw_label}', Class ID: {cls_id}, Confidence: {conf:.2f}")

            # Kiểm tra nhãn thực từ model - FIX: Kiểm tra "unripe" TRƯỚC "ripe"
            if "unripe" in raw_label.lower():
                label = "unripe"
                color = (0, 0, 255)
                emoji = "🍏"
                message = "Dâu còn xanh!"
            elif "ripe" in raw_label.lower():
                label = "ripe"
                color = (0, 255, 0)
                emoji = "🍓"
                message = "Dâu chín ngon!"
            else:
                # Fallback: nếu nhãn không phải ripe hay unripe, log ra
                logger.warning(f"⚠️ Unknown label: '{raw_label}'")
                label = raw_label.lower()
                color = (128, 128, 128)
                emoji = "❓"
                message = "Unknown"

            # Lấy bbox
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            detections.append({
                "label": label,
                "confidence": round(conf * 100, 2),
                "bbox": [x1, y1, x2, y2],
                "emoji": emoji,
                "message": message
            })

        # === Lọc trùng (IoU-based NMS) ===
        detections = remove_duplicate_detections(detections, iou_threshold=0.5)

        # Vẽ lại khung sau khi lọc
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = (0, 255, 0) if det["label"] == "ripe" else (0, 0, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                annotated_img,
                f"{det['label']} {det['confidence']:.1f}% {det['emoji']}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        return {
            "detections": detections,
            "annotated_img": annotated_img
        }

    except Exception as e:
        logger.error(f"Error processing frame: {str(e)}")
        raise e
    
def remove_duplicate_detections(detections, iou_threshold=0.5):
    """Giữ 1 khung duy nhất cho mỗi quả dâu (lọc box trùng theo IoU)."""
    if not detections:
        return detections

    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    final = []

    for det in detections:
        keep = True
        x1, y1, x2, y2 = det["bbox"]
        area1 = (x2 - x1) * (y2 - y1)
        for f in final:
            fx1, fy1, fx2, fy2 = f["bbox"]
            inter_x1 = max(x1, fx1)
            inter_y1 = max(y1, fy1)
            inter_x2 = min(x2, fx2)
            inter_y2 = min(y2, fy2)
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            area2 = (fx2 - fx1) * (fy2 - fy1)
            iou = inter_area / (area1 + area2 - inter_area + 1e-6)
            if iou > iou_threshold:
                keep = False
                break
        if keep:
            final.append(det)

    return final



def draw_detections(img: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Draw bounding boxes on image"""
    annotated_img = img.copy()
    
    for det in detections:
        label = det["label"]
        conf = det["confidence"]
        emoji = det["emoji"]
        x1, y1, x2, y2 = det["bbox"]
        
        color = (0, 255, 0) if label == "ripe" else (0, 0, 255)
        
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated_img,
            f"{label} {conf:.1f}% {emoji}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )
    
    return annotated_img


# ====== API Endpoints ======
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Strawberry Quality Checker API",
        "model_loaded": model_loaded,
        "version": "3.0.0",
        "features": ["image", "video", "realtime"]
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy" if model_loaded else "loading",
        "model_loaded": model_loaded,
        "timestamp": time.time()
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """Predict strawberry quality from uploaded image"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model is still loading. Please wait a moment and try again.")

    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        logger.info(f"Processing image: {file.filename}")
        contents = await file.read()

        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, process_frame_sync, img, 0.5)

        annotated_img = result["annotated_img"]

        output_filename = f"{uuid.uuid4().hex}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        await loop.run_in_executor(executor, cv2.imwrite, output_path, annotated_img)

        logger.info(f"✅ Processed {len(result['detections'])} detections successfully!")

        return {
            "results": result["detections"],
            "image_url": f"/download/{output_filename}",
            "processing_time": "optimized"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")



@app.post("/predict/frame")
async def predict_frame(file: UploadFile = File(...)):
    """
    Realtime prediction for a single frame (YOLOv11 version).
    """
    if not model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please wait a moment."
        )

    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image frame"
        )

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty frame received")

        # Đọc ảnh từ bytes
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Cannot decode frame")

        # Dự đoán YOLOv11
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(executor, lambda: model.predict(img, conf=0.2, verbose=False))

        # Lấy kết quả
        boxes = results[0].boxes
        annotated_img = results[0].plot()  # YOLOv11 vẫn hỗ trợ plot()

        detections = []
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = model.names[cls_id] if hasattr(model, "names") else f"class_{cls_id}"

            # Chuẩn hóa nhãn theo project (tuỳ bạn)
            if "ripe" in label.lower():
                emoji = "🍓"
                status = "ripe"
                message = "Dâu chín ngon!"
                color = (0, 255, 0)
            else:
                emoji = "🍏"
                status = "unripe"
                message = "Dâu còn xanh!"
                color = (0, 0, 255)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "label": status,
                "confidence": round(conf * 100, 2),
                "bbox": [x1, y1, x2, y2],
                "emoji": emoji,
                "message": message
            })

        # Encode ảnh annotated để gửi lại frontend
        _, buffer = cv2.imencode(".jpg", annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_base64 = base64.b64encode(buffer).decode("utf-8")

        logger.info(f"✅ YOLOv11 frame processed with {len(detections)} detections")

        return {
            "detections": detections,
            "frame_base64": frame_base64,
            "timestamp": datetime.now().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"YOLOv11 realtime frame error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    """Analyze strawberry quality in uploaded video."""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model is still loading. Please wait a moment.")

    if not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a video")

    try:
        logger.info(f"🎥 Processing video: {file.filename}")
        
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty video uploaded")

        # Lưu video tạm
        temp_video_path = os.path.join(UPLOAD_DIR, f"temp_{uuid.uuid4().hex}.mp4")
        with open(temp_video_path, "wb") as f:
            f.write(contents)

        # Đọc video
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            os.remove(temp_video_path)
            raise HTTPException(status_code=400, detail="Cannot open video file")

        # Lấy thông tin video
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"📹 Video info: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Tạo file output
        output_filename = f"video_{uuid.uuid4().hex}.mp4"
        output_video_path = os.path.join(OUTPUT_DIR, output_filename)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        if not out.isOpened():
            cap.release()
            os.remove(temp_video_path)
            raise HTTPException(status_code=500, detail="Cannot create output video")

        frame_count = 0
        processed_count = 0
        ripe_count = 0
        unripe_count = 0
        detections_by_frame = []

        loop = asyncio.get_event_loop()

        logger.info("⏳ Processing video frames...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            
            # Xử lý mỗi frame hoặc mỗi FRAME_SKIP frame
            if frame_count % FRAME_SKIP == 0 or frame_count == 1:
                try:
                    result = await loop.run_in_executor(executor, process_frame_sync, frame, 0.5)
                    annotated_frame = result["annotated_img"]
                    
                    if annotated_frame.shape[:2] != (height, width):
                        annotated_frame = cv2.resize(annotated_frame, (width, height))
                    
                    out.write(annotated_frame)
                    processed_count += 1

                    # Đếm detections
                    if result["detections"]:
                        frame_ripe = sum(1 for d in result["detections"] if d["label"] == "ripe")
                        frame_unripe = sum(1 for d in result["detections"] if d["label"] == "unripe")

                        ripe_count += frame_ripe
                        unripe_count += frame_unripe


                        # Lưu 50 frames đầu có detections
                        if len(detections_by_frame) < 50:
                            detections_by_frame.append({
                                "frame": frame_count,
                                "time": round(frame_count / fps, 2),
                                "detections": result["detections"]
                            })
                except Exception as e:
                    logger.error(f"Error processing frame {frame_count}: {str(e)}")
                    out.write(frame)
            else:
                out.write(frame)

            if frame_count % 30 == 0:
                logger.info(f"Processed {frame_count}/{total_frames} frames...")

        # Đóng resources
        cap.release()
        out.release()
        
        try:
            os.remove(temp_video_path)
        except:
            pass

        if not os.path.exists(output_video_path) or os.path.getsize(output_video_path) == 0:
            raise HTTPException(status_code=500, detail="Failed to create output video")

        logger.info(f"✅ Video processed: {processed_count} frames analyzed, {ripe_count} ripe, {unripe_count} unripe")

        return {
            "message": "Video processed successfully",
            "summary": {
                "total_frames": total_frames,
                "processed_frames": processed_count,
                "total_detections": ripe_count + unripe_count,
                "ripe_count": ripe_count,
                "unripe_count": unripe_count
            },
            "detections_by_frame": detections_by_frame,
            "video_url": f"/download/{output_filename}",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        try:
            if 'temp_video_path' in locals() and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download processed image or video"""
    filename = os.path.basename(filename)
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    if os.path.exists(file_path):
        media_type = "video/mp4" if filename.endswith('.mp4') else "image/jpeg"
        return FileResponse(
            file_path,
            media_type=media_type,
            filename=filename,
            headers={"Cache-Control": "max-age=3600"}
        )
    
    raise HTTPException(status_code=404, detail="File not found")


@app.delete("/cleanup")
async def manual_cleanup():
    """Manual cleanup endpoint"""
    try:
        cleanup_old_files()
        return {"message": "Cleanup completed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")


# ====== Run App ======
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        access_log=False
    )