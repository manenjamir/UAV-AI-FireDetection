
import cv2
import time
import argparse
from ultralytics import YOLO


# -------------------------------
# 1. Load trained YOLO26 weights
# -------------------------------

MODEL_PATH = "weights/weights.pt"

model = YOLO(MODEL_PATH)


# -------------------------------
# 2. Inference function
# -------------------------------

def run_inference(source):

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Error: Could not open video/camera.")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Use a fallback FPS for webcams
    if not fps or fps <= 0:
        fps = 30.0

    # Output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        "output.mp4",
        fourcc,
        fps,
        (width, height)
    )

    print("Starting inference...")

    prev_time = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Run YOLO detection
        results = model.predict(
            source=frame,
            conf=0.25,
            imgsz=640,
            verbose=False
        )

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # Calculate FPS
        current_time = time.time()
        elapsed = current_time - prev_time

        if elapsed > 0:
            current_fps = 1 / elapsed
        else:
            current_fps = 0

        prev_time = current_time

        # Display FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {current_fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display output
        cv2.imshow("Fire and Smoke Detection", annotated_frame)

        # Save annotated frame
        out.write(annotated_frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("Inference completed.")
    print("Output saved as output.mp4")


# -------------------------------
# 3. Select input source
# -------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="videos/test_video.mp4",
        help="Video path or camera index"
    )

    args = parser.parse_args()

    # Convert camera index to integer
    source = args.source

    if source.isdigit():
        source = int(source)

    run_inference(source)
