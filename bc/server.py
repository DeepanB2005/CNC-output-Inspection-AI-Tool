import asyncio
import csv
import os
import json
import time
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
import uvicorn
import cv2
import numpy as np
import base64

app = FastAPI(title="CNC Analyser", version="1.0")

origins = [
    "http://localhost:5173",  # Vite dev server
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


PIXELS_PER_MM = 6.29  # Replace with your real calibration
DEFAULT_SPACING_MM = 50  # Default design value
DEFAULT_SPACING_TOL = 1.0  # ±1 mm allowed
STABLE_FRAMES_TARGET = 15
HOLE_CAPTURE_THRESHOLD = 3
CAPTURE_INTERVAL_SEC = 0.5
CAPTURE_DIR = "captured_frames"
CAPTURE_LOG_PATH = "capture_log.txt"

measurement_subscribers: list[asyncio.Queue] = []


def log_capture_event(message: str) -> None:
    """Append capture events to a simple log file."""
    timestamp = datetime.utcnow().isoformat() + "Z"
    line = f"[{timestamp}] {message}\n"
    try:
        with open(CAPTURE_LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write(line)
    except OSError:
        # Logging failures should not break the stream
        pass


async def broadcast_measurements(data: dict) -> None:
    """Fan out measurement payload to all live subscribers."""
    stale: list[asyncio.Queue] = []
    for q in list(measurement_subscribers):
        try:
            q.put_nowait(data)
        except asyncio.QueueFull:
            stale.append(q)
    if stale:
        for q in stale:
            if q in measurement_subscribers:
                measurement_subscribers.remove(q)


def process_frame(frame: np.ndarray) -> tuple[np.ndarray, list[dict], tuple[int, int] | None, float]:
    """Process a single video frame and return annotated frame, holes, plate center, and plate area (live only)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    params = cv2.SimpleBlobDetector_Params()
    params.filterByCircularity = True
    params.minCircularity = 0.7
    params.filterByArea = True
    params.minArea = 100
    params.filterByInertia = False
    params.filterByConvexity = False
    detector = cv2.SimpleBlobDetector_create(params)

    keypoints = detector.detect(thresh)

    output = frame.copy()
    holes = []

    sorted_kps = sorted(keypoints, key=lambda k: (k.pt[1], k.pt[0]))

    for idx, kp in enumerate(sorted_kps, start=1):
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r = int(kp.size / 2)
        diameter_mm = (2 * r) / PIXELS_PER_MM
        holes.append({
            "id": idx,
            "x": x,
            "y": y,
            "radius_px": r,
            "diameter_mm": round(diameter_mm, 2),
        })
        cv2.circle(output, (x, y), r, (0, 255, 0), 2)
        cv2.circle(output, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"H{idx}: {diameter_mm:.2f} mm",
            (x - 45, y - r - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            f"H{idx}: {diameter_mm:.2f} mm",
            (x - 45, y - r - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # Draw distances between consecutive holes (sorted order) for visibility
    for i in range(len(sorted_kps) - 1):
        k1 = sorted_kps[i]
        k2 = sorted_kps[i + 1]
        x1, y1 = int(k1.pt[0]), int(k1.pt[1])
        x2, y2 = int(k2.pt[0]), int(k2.pt[1])
        dist_px = float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        dist_mm = dist_px / PIXELS_PER_MM
        mid = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.line(output, (x1, y1), (x2, y2), (0, 200, 255), 2)
        label = f"{dist_mm:.2f} mm"
        cv2.putText(output, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(output, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    plate_center = None
    plate_area = 0.0
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        plate = max(contours, key=cv2.contourArea)
        plate_area = float(cv2.contourArea(plate))
        rect = cv2.minAreaRect(plate)
        box = cv2.boxPoints(rect).astype(int)
        cv2.drawContours(output, [box], 0, (255, 0, 0), 3)
        plate_center = (int(rect[0][0]), int(rect[0][1]))

    return output, holes, plate_center, plate_area


async def generate_frames(request: Request):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    os.makedirs(CAPTURE_DIR, exist_ok=True)

    capturing = False
    frame_index = 0
    last_capture_save = 0.0
    low_hole_logged = False

    history: list[tuple[int, int, float]] = []  # (cx, cy, area)
    stable_frames = 0
    measured = False
    plate_id = 1
    report_path = "report.csv"
    best_score = 0.0
    best_frame: np.ndarray | None = None

    last_push_time = 0.0

    try:
        while True:
            if await request.is_disconnected():
                break

            success, frame = cap.read()
            if not success:
                break

            annotated, holes, plate_center, plate_area = process_frame(frame)
            hole_count = len(holes)
            now = time.time()

            if hole_count > HOLE_CAPTURE_THRESHOLD:
                if not capturing:
                    capturing = True
                    log_capture_event(f"Capture started; holes detected={hole_count}")
                if (now - last_capture_save) >= CAPTURE_INTERVAL_SEC:
                    frame_index += 1
                    filename = os.path.join(
                        CAPTURE_DIR,
                        f"capture_plate{plate_id}_{int(now)}_{frame_index}.jpg",
                    )
                    cv2.imwrite(filename, annotated)
                    last_capture_save = now
                low_hole_logged = False
            else:
                if capturing:
                    capturing = False
                    log_capture_event(f"Capture stopped; holes detected={hole_count}")
                if not low_hole_logged:
                    log_capture_event(f"Hole count below threshold ({hole_count}/{HOLE_CAPTURE_THRESHOLD}); capture inactive")
                    low_hole_logged = True

            if plate_center and plate_area > 0:
                history.append((plate_center[0], plate_center[1], plate_area))
                if len(history) > 30:
                    history.pop(0)

                if is_quasi_stable(history):
                    score = sharpness(frame)
                    if score > best_score:
                        best_score = score
                        best_frame = frame.copy()
                    stable_frames += 1
                else:
                    stable_frames = 0
                    best_score = 0.0
                    best_frame = None

                if stable_frames >= STABLE_FRAMES_TARGET and not measured and best_frame is not None:
                    _, measure_holes, _, _ = process_frame(best_frame)
                    if measure_holes:
                        hole_data, dist_data = measure_from_holes(measure_holes)
                        save_csv(report_path, plate_id, hole_data, dist_data)
                        measured = True
                        await broadcast_measurements(
                            {
                                "timestamp": datetime.utcnow().isoformat() + "Z",
                                "plate_id": plate_id,
                                "holes": hole_data,
                                "distances": dist_data,
                                "status": "measured",
                            }
                        )
                        plate_id += 1
                        cv2.putText(
                            annotated,
                            "MEASURED \u2713",
                            (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 255, 0),
                            2,
                        )
                elif stable_frames >= 5:
                    cv2.putText(
                        annotated,
                        "STABLE",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 200, 255),
                        2,
                    )
            else:
                history.clear()
                stable_frames = 0
                measured = False
                best_score = 0.0
                best_frame = None

            if holes and (now - last_push_time) > 0.5:
                hole_data, dist_data = measure_from_holes(holes)
                await broadcast_measurements(
                    {
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                        "plate_id": plate_id,
                        "holes": hole_data,
                        "distances": dist_data,
                        "status": "live",
                    }
                )
                last_push_time = now

            ret, buffer = cv2.imencode('.jpg', annotated)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            )
            await asyncio.sleep(0)
    except GeneratorExit:
        pass
    finally:
        cap.release()


def analyse_image(
    file_bytes: bytes,
    dp: float,
    min_dist: float,
    param1: float,
    param2: float,
    min_radius: int,
    max_radius: int,
    target_diameter: float,
    tol_diameter: float,
    target_spacing: float,
    tol_spacing: float,
    target_plate_len: float,
    target_plate_br: float,
    tol_plate_len: float,
    tol_plate_br: float,
) -> tuple[bytes, list[dict], list[dict], dict]:
    """Run circle detection, annotate, and return encoded JPEG bytes plus metadata."""
    file_array = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(file_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image; ensure it's a valid JPEG/PNG")

    output = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    centers = []
    holes = []

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")

        # Sort once (top-to-bottom, then left-to-right) so IDs match both drawing and report
        circles = sorted(circles, key=lambda c: (c[1], c[0]))

        for idx, (x, y, r) in enumerate(circles, start=1):
            centers.append((x, y))
            diameter_pixels = 2 * r
            diameter_mm = diameter_pixels / PIXELS_PER_MM
            status = "ok" if abs(diameter_mm - target_diameter) <= tol_diameter else "ng"
            holes.append({
                "id": idx,
                "x": int(x),
                "y": int(y),
                "diameter_mm": round(diameter_mm, 2),
                "target_mm": target_diameter,
                "tolerance_mm": tol_diameter,
                "status": status,
            })

            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            cv2.circle(output, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(
                output,
                f"H{idx}: {diameter_mm:.1f} mm",
                (x - 50, y - r - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        distances = []
        for i in range(len(centers) - 1):
            x1, y1 = centers[i]
            x2, y2 = centers[i + 1]

            distance_pixels = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            distance_mm = distance_pixels / PIXELS_PER_MM

            if abs(distance_mm - target_spacing) <= tol_spacing:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)

            cv2.line(output, (x1, y1), (x2, y2), color, 2)
            label = f"{distance_mm:.1f} mm"
            text_pos = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.putText(
                output,
                label,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                label,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            distances.append(
                {
                    "from_id": i + 1,
                    "to_id": i + 2,
                    "distance_mm": round(distance_mm, 2),
                    "target_mm": target_spacing,
                    "tolerance_mm": tol_spacing,
                    "status": "ok" if abs(distance_mm - target_spacing) <= tol_spacing else "ng",
                }
            )
    else:
        distances = []

    # Plate detection (runs after hole detection)
    output, plate_info = detect_plate(
        output,
        gray,
        target_plate_len=target_plate_len,
        target_plate_br=target_plate_br,
        tol_plate_len=tol_plate_len,
        tol_plate_br=tol_plate_br,
    )

    success, encoded = cv2.imencode('.jpg', output)
    if not success:
        raise ValueError("Failed to encode processed image")
    return encoded.tobytes(), holes, distances, plate_info


@app.post('/api/process')
async def process_image(
    file: UploadFile = File(...),
    dp: float = Form(1.2),
    minDist: float = Form(60),
    param1: float = Form(50),
    param2: float = Form(40),
    minRadius: int = Form(40),
    maxRadius: int = Form(65),
    targetDiameter: float = Form(8.0),
    tolDiameter: float = Form(0.5),
    targetSpacing: float = Form(DEFAULT_SPACING_MM),
    tolSpacing: float = Form(DEFAULT_SPACING_TOL),
    targetPlateLength: float = Form(0.0),
    targetPlateBreadth: float = Form(0.0),
    tolPlateLength: float = Form(1.0),
    tolPlateBreadth: float = Form(1.0),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    file_bytes = await file.read()
    try:
        processed_bytes, holes, distances, plate_info = analyse_image(
            file_bytes,
            dp=dp,
            min_dist=minDist,
            param1=param1,
            param2=param2,
            min_radius=minRadius,
            max_radius=maxRadius,
            target_diameter=targetDiameter,
            tol_diameter=tolDiameter,
            target_spacing=targetSpacing,
            tol_spacing=tolSpacing,
            target_plate_len=targetPlateLength,
            target_plate_br=targetPlateBreadth,
            tol_plate_len=tolPlateLength,
            tol_plate_br=tolPlateBreadth,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    img_b64 = base64.b64encode(processed_bytes).decode('ascii')
    payload = {
        "image_base64": img_b64,
        "holes": holes,
        "distances": distances,
        "plate": plate_info,
    }

    return JSONResponse(payload)


@app.get('/video_feed')
def video_feed(request: Request):
    return StreamingResponse(
        generate_frames(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get('/live_measurements')
async def live_measurements(request: Request):
    """Server-Sent Events stream of live measurement payloads."""

    queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    measurement_subscribers.append(queue)

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=5.0)
                except asyncio.TimeoutError:
                    # heartbeat to keep connection alive
                    yield "data: {\"heartbeat\": true}\n\n"
                    continue

                yield f"data: {json.dumps(data)}\n\n"
        finally:
            if queue in measurement_subscribers:
                measurement_subscribers.remove(queue)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get('/health', response_class=PlainTextResponse)
async def health():
    return "ok"


if __name__ == '__main__':
    uvicorn.run('server:app', host='0.0.0.0', port=8000, reload=True)


def detect_plate(
    output_img: np.ndarray,
    gray_img: np.ndarray,
    target_plate_len: float,
    target_plate_br: float,
    tol_plate_len: float,
    tol_plate_br: float,
) -> tuple[np.ndarray, dict]:
    """Detect metal plate, annotate, and return image plus plate info."""

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray_img)

    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return output_img, {"width_mm": 0.0, "height_mm": 0.0}

    plate = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(plate)

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [plate], -1, 255, thickness=3)

    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=200,
        maxLineGap=30,
    )

    min_x, max_x = output_img.shape[1], 0
    min_y, max_y = output_img.shape[0], 0

    cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.drawContours(output_img, [plate], -1, (0, 255, 255), 2)

    red_box = None
    if lines is not None:
        line_coords = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length > 300:
                line_coords.append((x1, y1))
                line_coords.append((x2, y2))
                cv2.line(output_img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        if line_coords:
            line_coords = np.array(line_coords)
            min_x = int(np.min(line_coords[:, 0]))
            max_x = int(np.max(line_coords[:, 0]))
            min_y = int(np.min(line_coords[:, 1]))
            max_y = int(np.max(line_coords[:, 1]))
            red_box = (min_x, min_y, max_x, max_y)
            cv2.rectangle(output_img, (min_x, min_y), (max_x, max_y), (0, 0, 255), 2)

    # Use red box if available, otherwise contour box
    if red_box:
        box_width_px = red_box[2] - red_box[0]
        box_height_px = red_box[3] - red_box[1]
    else:
        box_width_px = w
        box_height_px = h

    width_mm = box_width_px / PIXELS_PER_MM
    height_mm = box_height_px / PIXELS_PER_MM

    # Crop image 2mm beyond the red box (or contour box if red box absent)
    target_box = red_box if red_box else (x, y, x + w, y + h)
    pad_px = int(round(2 * PIXELS_PER_MM))
    x0 = max(target_box[0] - pad_px, 0)
    y0 = max(target_box[1] - pad_px, 0)
    x1 = min(target_box[2] + pad_px, output_img.shape[1])
    y1 = min(target_box[3] + pad_px, output_img.shape[0])
    output_img = output_img[y0:y1, x0:x1]

    plate_info = {
        "width_mm": round(width_mm, 2),
        "height_mm": round(height_mm, 2),
    }

    if target_plate_len > 0:
        plate_info["target_length_mm"] = target_plate_len
        plate_info["tolerance_length_mm"] = tol_plate_len
        plate_info["length_status"] = "ok" if abs(width_mm - target_plate_len) <= tol_plate_len else "ng"
    if target_plate_br > 0:
        plate_info["target_breadth_mm"] = target_plate_br
        plate_info["tolerance_breadth_mm"] = tol_plate_br
        plate_info["breadth_status"] = "ok" if abs(height_mm - target_plate_br) <= tol_plate_br else "ng"

    return output_img, plate_info


def measure_from_holes(holes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Compute hole diameters/distances for live measurement."""
    sorted_holes = sorted(holes, key=lambda h: (h["y"], h["x"]))
    distances: list[dict] = []
    for i in range(len(sorted_holes) - 1):
        h1 = sorted_holes[i]
        h2 = sorted_holes[i + 1]
        dist_px = float(np.sqrt((h2["x"] - h1["x"]) ** 2 + (h2["y"] - h1["y"]) ** 2))
        dist_mm = dist_px / PIXELS_PER_MM
        distances.append({
            "from_id": h1["id"],
            "to_id": h2["id"],
            "distance_mm": round(dist_mm, 2),
        })

    hole_data = [
        {"id": h["id"], "diameter_mm": h["diameter_mm"], "status": "NA"}
        for h in sorted_holes
    ]
    return hole_data, distances


def is_quasi_stable(history: list[tuple[int, int, float]], pos_tol: float = 5.0, area_tol_ratio: float = 0.05) -> bool:
    """Check if plate position/area is stable over recent history."""
    if len(history) < 3:
        return False
    xs = [h[0] for h in history]
    ys = [h[1] for h in history]
    areas = [h[2] for h in history if h[2] > 0]
    if not areas:
        return False
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    area_max = max(areas)
    area_min = min(areas)
    area_mean = sum(areas) / len(areas)
    if area_mean == 0:
        return False
    area_delta = (area_max - area_min) / area_mean
    return dx < pos_tol and dy < pos_tol and area_delta < area_tol_ratio


def sharpness(frame: np.ndarray) -> float:
    """Compute variance of Laplacian as focus score."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_csv(path: str, plate_id: int, holes: list[dict], distances: list[dict]) -> None:
    """Append measurement rows to CSV. Creates header if needed."""
    header = ["time", "plate_id", "type", "id", "value_mm", "status"]
    file_exists = os.path.exists(path)
    need_header = True
    if file_exists:
        need_header = os.path.getsize(path) == 0

    now = datetime.now().isoformat()
    rows = []
    for h in holes:
        rows.append([now, plate_id, "hole", f"H{h['id']}", h["diameter_mm"], h.get("status", "NA")])
    for d in distances:
        rows.append([now, plate_id, "distance", f"H{d['from_id']}-H{d['to_id']}", d["distance_mm"], "NA"])

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(header)
        writer.writerows(rows)