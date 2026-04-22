import cv2
from ultralytics import YOLO
from tqdm import tqdm

# =========================
# 基本設定
# =========================
VIDEO_PATH = "test.mp4"      # 輸入影片     How_People_Walk_720p
OUTPUT_PATH = "output.mp4"                   # 輸出影片
MODEL_PATH = "yolov8n.pt"                    # 模型

PERSON_CLASS_ID = 0                          # YOLO 人物 class ID


# =========================
# 主 process
# =========================
def process_video(video_path, output_path, model):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 輸出影片
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 計數變數
    seen_ids = set()
    trail_points = {}

    frame_idx = 0

    # 進度條
    with tqdm(total=total_frames, desc="Processing", ncols=100) as pbar:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # =========================
            # YOLO Tracking
            # =========================
            results = model.track(
                frame,
                persist=True,
                classes=[PERSON_CLASS_ID],
                tracker="bytetrack.yaml",
                verbose=False
            )[0]

            current_ids = []

            # =========================
            # 處理 detection
            # =========================
            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                ids = results.boxes.id.cpu().numpy().astype(int)

                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)

                    current_ids.append(track_id)
                    seen_ids.add(track_id)

                    # 畫框
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # ID
                    cv2.putText(frame, f"ID {track_id}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2)

                    # 軌跡
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    if track_id not in trail_points:
                        trail_points[track_id] = []

                    trail_points[track_id].append((cx, cy))
                    trail_points[track_id] = trail_points[track_id][-20:]

                    pts = trail_points[track_id]
                    for i in range(1, len(pts)):
                        cv2.line(frame, pts[i - 1], pts[i], (255, 0, 0), 2)

            # =========================
            # 計數
            # =========================
            current_count = len(current_ids)
            total_count = len(seen_ids)
            has_people = "has_people" if current_count > 0 else "None"

            # =========================
            # 顯示文字
            # =========================
            texts = [
                f"Frame: {frame_idx}",
                f"Status: {has_people}",
                f"Current_count: {current_count}",
                f"Total_count: {total_count}"
            ]

            for i, text in enumerate(texts):
                cv2.putText(frame, text,
                            (20, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

            # 右上角（加分）
            cv2.putText(frame,
                        f"Total: {total_count}",
                        (width - 220, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 0), 2)

            # 寫影片
            writer.write(frame)

            # 更新進度條
            pbar.update(1)

            # (可選) 即時顯示
            # cv2.imshow("frame", frame)
            # if cv2.waitKey(1) & 0xFF == 27:
            #     break

    cap.release()
    writer.release()


# =========================
# 主程式
# =========================
def main():
    print("Loading model...")
    model = YOLO(MODEL_PATH)

    print("Start processing video...")
    process_video(VIDEO_PATH, OUTPUT_PATH, model)

    print("Done!")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()