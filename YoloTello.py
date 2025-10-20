import cv2
import time
from ultralytics import YOLO
from djitellopy import Tello

# --------- MODEL SEÇİMİ ---------
# En güncel ve kolay: YOLO11 küçük model
MODEL_NAME = "yolo11n.pt"     # alternatif: "yolo11s.pt"
# Hız/latans avantajı için YOLOv10:
# MODEL_NAME = "yolov10n.pt"   # ultralytics bu adla da indirip çalıştırır

CONF_THRES = 0.5
IMG_SIZE   = 640

def draw_detections(frame, results):
    if not results or len(results) == 0: 
        return frame
    r = results[0]
    if not hasattr(r, "boxes") or r.boxes is None:
        return frame
    names = r.names
    for box in r.boxes:
        cls_id = int(box.cls)
        conf   = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = f"{names.get(cls_id, cls_id)} {conf:.2f}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, max(20,y1-5)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return frame

def main():
    # --- YOLO modeli ---
    print(f"Loading model: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)

    # --- Tello bağlantısı ---
    drone = Tello()
    drone.connect()
    try:
        battery = drone.get_battery()
    except Exception:
        battery = "?"
    print(f"Battery: {battery}%")

    # Video akışını aç
    drone.streamon()
    frame_read = drone.get_frame_read()

    prev_t = time.time()
    try:
        while True:
            frame = frame_read.frame
            if frame is None:
                continue

            # BGR -> RGB: Ultralytics içerde de handle ediyor, ama açıkça dönüştürebiliriz
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Tahmin
            results = model.predict(source=rgb, imgsz=IMG_SIZE, conf=CONF_THRES, device="cpu", verbose=False)

            # Çizim
            out = draw_detections(frame.copy(), results)

            # FPS
            now = time.time()
            fps = 1.0 / (now - prev_t)
            prev_t = now
            cv2.putText(out, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("Tello + YOLO", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cv2.destroyAllWindows()
        try:
            drone.streamoff()
        except Exception:
            pass

if __name__ == "__main__":
    main()
