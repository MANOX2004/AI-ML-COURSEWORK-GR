import cv2
import torch
import json
import time
import csv
from pathlib import Path

from model_loader import load_model
from preprocessing import preprocess_face

model = load_model()

project_dir = Path(__file__).resolve().parents[1]

with open(project_dir / "baseline" / "class_mapping.json") as file:
    class_mapping = json.load(file)

classes = {
    index: name
    for name, index in class_mapping.items()
}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Cannot load face detector")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

results_dir = project_dir / "realtime" / "results"
results_dir.mkdir(parents=True, exist_ok=True)

frame_count = 0
inference_times = []
start_time = time.perf_counter()
fps = 0
last_inference = 0

print("Real-time detection started")
print("Press Q to exit")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        for x, y, w, h in faces:

            face = gray[y:y+h, x:x+w]

            if face.size == 0:
                continue

            tensor = preprocess_face(face)

            with torch.inference_mode():

                inference_start = time.perf_counter()

                output = model(tensor)

                inference_end = time.perf_counter()

                probabilities = torch.softmax(output, dim=1)

                confidence, predicted = torch.max(
                    probabilities, dim=1
                )

            last_inference = (
                inference_end - inference_start
            ) * 1000

            inference_times.append(last_inference)

            expression = classes[predicted.item()]
            score = confidence.item() * 100

            label = f"{expression}: {score:.1f}%"

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        frame_count += 1

        elapsed = time.perf_counter() - start_time
        fps = frame_count / max(elapsed, 0.000001)

        cv2.putText(
            frame,
            f"Average FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        inference_text = (
            f"Inference: {last_inference:.2f} ms"
            if len(faces) > 0 and inference_times
            else "Inference: N/A"
        )

        cv2.putText(
            frame,
            inference_text,
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Real-time Expression Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    duration = time.perf_counter() - start_time

    cap.release()
    cv2.destroyAllWindows()

    average_fps = frame_count / max(duration, 0.000001)

    average_inference = (
        sum(inference_times) / len(inference_times)
        if inference_times else None
    )

    csv_path = results_dir / "realtime_performance.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Metric", "Value"])

        writer.writerow(["Total frames", frame_count])
        writer.writerow(["Total predictions", len(inference_times)])
        writer.writerow(["Duration (seconds)", round(duration, 2)])
        writer.writerow(["Average FPS", round(average_fps, 2)])

        writer.writerow([
            "Average inference (ms)",
            round(average_inference, 3)
            if average_inference is not None else "N/A"
        ])

        writer.writerow([
            "Minimum inference (ms)",
            round(min(inference_times), 3)
            if inference_times else "N/A"
        ])

        writer.writerow([
            "Maximum inference (ms)",
            round(max(inference_times), 3)
            if inference_times else "N/A"
        ])

    print("\nPerformance Results")
    print("----------------------------")
    print("Total frames:", frame_count)
    print("Total predictions:", len(inference_times))
    print(f"Duration: {duration:.2f} seconds")
    print(f"Average FPS: {average_fps:.2f}")

    if average_inference is not None:
        print(f"Average inference: {average_inference:.2f} ms")
    else:
        print("Average inference: N/A")

    print("Results saved:", csv_path)