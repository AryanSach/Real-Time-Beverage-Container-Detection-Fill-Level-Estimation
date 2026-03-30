import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO

def normalize_contour(contour):
    if contour.ndim == 2:
        contour = contour.reshape(-1, 1, 2)
    return contour

def filter_outliers(contour, percentile=10):
    if len(contour) < 10:
        return contour
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return contour
    cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
    pts = contour.reshape(-1, 2)
    d = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
    thr = np.percentile(d, 100 - percentile)
    filtered = pts[d <= thr]
    return filtered.reshape(-1, 1, 2).astype(np.int32) if len(filtered) >= 5 else contour

def calculate_angle(contour):
    if len(contour) < 5:
        return None
    filtered = filter_outliers(contour)
    rect = cv2.minAreaRect(filtered)
    (_, _), (w, h), angle = rect
    if w <= 1 or h <= 1:
        return None
    tilt = (90 + angle) if w > h else abs(angle)
    tilt = abs(tilt) if tilt <= 90 else 180 - tilt
    return 90 - tilt

def validate_detection(contour, frame_shape):
    area = cv2.contourArea(contour)
    frame_area = frame_shape[0] * frame_shape[1]
    if not (frame_area * 0.015 < area < frame_area * 0.65):
        return False
    if cv2.arcLength(contour, True) < 100:
        return False
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    if w <= 1 or h <= 1:
        return False
    aspect_ratio = max(w, h) / min(w, h)
    return 1.15 <= aspect_ratio <= 5.5

def validate_liquid_in_mug(mug_contour, liquid_contour, frame_shape):
    """Validate that liquid is substantially inside mug (60% overlap required)."""
    if mug_contour is None or liquid_contour is None:
        return False
    
    mug_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.drawContours(mug_mask, [mug_contour], -1, 255, -1)
    
    liquid_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.drawContours(liquid_mask, [liquid_contour], -1, 255, -1)
    
    overlap = cv2.bitwise_and(mug_mask, liquid_mask)
    overlap_area = np.sum(overlap > 0)
    liquid_area = np.sum(liquid_mask > 0)
    
    return (overlap_area / liquid_area) >= 0.6 if liquid_area > 0 else False

def compute_fill_percentage(mug_contour, liquid_contour):
    """Improved fill calculation using dual-method approach."""
    if mug_contour is None or liquid_contour is None:
        return None

    mug_contour = normalize_contour(mug_contour)
    liquid_contour = normalize_contour(liquid_contour)

    # Method 1: Percentile-based (using tighter 10/90 instead of 5/95)
    mug_y = mug_contour[:, 0, 1]
    liquid_y = liquid_contour[:, 0, 1]
    
    mug_top = np.percentile(mug_y, 10)
    mug_bottom = np.percentile(mug_y, 90)
    liquid_top = np.percentile(liquid_y, 10)
    liquid_bottom = np.percentile(liquid_y, 90)
    
    mug_span = mug_bottom - mug_top
    liquid_span = liquid_bottom - liquid_top
    
    if mug_span <= 0:
        return None
    
    span_fill = (liquid_span / mug_span) * 100
    
    # Method 2: Bounding rect based
    mug_rect = cv2.minAreaRect(mug_contour)
    liquid_rect = cv2.minAreaRect(liquid_contour)
    
    mug_height = max(mug_rect[1])
    liquid_height = max(liquid_rect[1])
    
    if mug_height <= 0:
        return None
    
    rect_fill = (liquid_height / mug_height) * 100
    
    # Combine both methods (60% span, 40% rect)
    fill = span_fill * 0.6 + rect_fill * 0.4
    
    return np.clip(fill, 0, 100)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    mug_model = YOLO("models/mug_detector.pt")
    fill_model = YOLO("models/fill_estimator.pt")

    angle_hist = deque(maxlen=20)
    fill_history = deque(maxlen=15)
    det_conf = deque(maxlen=8)

    last_angle = 0.0
    last_fill = 0.0
    dispensing = "Off"
    frames_no_det = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        mug_results = mug_model(frame, conf=0.58, verbose=False)[0]
        fill_results = fill_model(frame, conf=0.50, verbose=False)[0]  # Lower for liquid

        detected = False
        mug_contour = None
        liquid_contour = None
        mug_area = 0
        liquid_area = 0

        # ---------- MUG DETECTION ----------
        if mug_results.masks is not None:
            for mask in mug_results.masks.xy:
                if mask is None or len(mask) < 5:
                    continue
                contour = normalize_contour(np.array(mask, dtype=np.int32))
                area = cv2.contourArea(contour)
                if area > mug_area and validate_detection(contour, frame.shape):
                    mug_area = area
                    mug_contour = contour

        # ---------- LIQUID DETECTION ----------
        if fill_results.masks is not None:
            for mask in fill_results.masks.xy:
                if mask is None or len(mask) < 5:
                    continue
                contour = normalize_contour(np.array(mask, dtype=np.int32))
                area = cv2.contourArea(contour)

                # Stronger validation: require 60% overlap
                if mug_contour is not None:
                    if not validate_liquid_in_mug(mug_contour, contour, frame.shape):
                        continue

                if area > liquid_area:
                    liquid_area = area
                    liquid_contour = contour

        # ---------- STATE UPDATE ----------
        if mug_contour is not None:
            detected = True
            frames_no_det = 0

            # Angle
            tilt = calculate_angle(mug_contour)
            if tilt is not None and np.isfinite(tilt):
                tilt = max(0, min(90, tilt))
                angle_hist.append(tilt)
                last_angle = 0.4 * np.median(angle_hist) + 0.6 * last_angle if len(angle_hist) >= 8 else tilt

            # Fill percentage
            fill = compute_fill_percentage(mug_contour, liquid_contour)
            if fill is not None:
                fill_history.append(fill)
                if len(fill_history) >= 5:
                    median_fill = np.median(list(fill_history))
                    last_fill = 0.6 * last_fill + 0.4 * median_fill
                else:
                    last_fill = fill
            else:
                # Decay to 0 when no liquid detected
                if len(fill_history) >= 3:
                    last_fill *= 0.85
                else:
                    last_fill = 0.0

        det_conf.append(1 if detected else 0)
        if not detected:
            frames_no_det += 1

        if frames_no_det > 20:
            angle_hist.clear()
            fill_history.clear()

        show = frames_no_det < 10 and mug_contour is not None

        # ---------- DISPLAY WITH AABB ----------
        if show:
            # Draw AABB (Axis-Aligned Bounding Box)
            x, y, bw, bh = cv2.boundingRect(mug_contour)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            dispensing = "On" if 40 <= last_angle <= 50 else "Off"
        else:
            dispensing = "Off"

        cv2.putText(frame, f"Tilt: {last_angle:.1f} deg", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Dispensing: {dispensing}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Fill: {last_fill:.1f}%", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Draw contours for debugging
        if liquid_contour is not None:
            cv2.drawContours(frame, [liquid_contour], -1, (255, 0, 0), 2)
        if mug_contour is not None:
            cv2.drawContours(frame, [mug_contour], -1, (0, 255, 255), 2)

        cv2.imshow(" Mug Detector (Segmentation + Fill)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()