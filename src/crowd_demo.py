"""사람 수 세기 + 혼잡도 알림 데모: PyTorch 원본 vs OpenVINO INT8 나란히 비교 영상 만들기."""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

p = argparse.ArgumentParser()
p.add_argument("--frames", default=str(ROOT / "data/mall/mall_dataset/frames"))  # 사진 폴더
p.add_argument("--out", default=str(ROOT / "outputs/crowd_demo.mp4"))  # 저장할 영상
p.add_argument("--device", default="intel:gpu")  # 최적화 모델을 돌릴 장치 (intel:cpu / intel:gpu / intel:npu)
p.add_argument("--limit", type=int, default=0)  # 앞에서 몇 장만 쓸지 (0이면 전부)
p.add_argument("--low", type=int, default=20)  # 이 값 미만이면 '여유'
p.add_argument("--high", type=int, default=30)  # 이 값 초과면 '혼잡', 그 사이는 '보통'
p.add_argument("--conf", type=float, default=0.35)  # 이 확신도 미만의 탐지는 버림
args = p.parse_args()

# 두 모델: 왼쪽은 원본(CPU), 오른쪽은 최적화(OpenVINO INT8)
panels = [
    ("PyTorch (original)", YOLO(str(MODELS / "yolo11n.pt")), "cpu"),
    (f"OpenVINO INT8 ({args.device.split(':')[-1].upper()})",
     YOLO(str(MODELS / "yolo11n_int8_openvino_model"), task="detect"), args.device),
]

# 혼잡도 단계: (이름, 색상 BGR)
LEVELS = {"RELAXED": (0, 180, 0), "NORMAL": (0, 200, 220), "CROWDED": (0, 0, 220)}


def level_of(n):
    """사람 수 -> 혼잡도 단계"""
    return "RELAXED" if n < args.low else ("CROWDED" if n > args.high else "NORMAL")


def draw(frame, title, people_boxes, ms_history):
    """한 화면에 박스, 사람 수, 혼잡도, FPS를 그린다."""
    for x1, y1, x2, y2 in people_boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)  # 사람 박스
    n = len(people_boxes)
    lv = level_of(n)
    fps = 1000 / (sum(ms_history) / len(ms_history))  # 최근 프레임들의 평균 처리 속도
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 62), (30, 30, 30), -1)  # 위쪽 검은 띠
    cv2.putText(frame, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"People: {n}   FPS: {fps:.0f}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.rectangle(frame, (frame.shape[1] - 150, 8), (frame.shape[1] - 8, 54), LEVELS[lv], -1)  # 혼잡도 칸
    cv2.putText(frame, lv, (frame.shape[1] - 142, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    if lv == "CROWDED":  # 혼잡하면 아래에 경고 띠
        cv2.rectangle(frame, (0, frame.shape[0] - 36), (frame.shape[1], frame.shape[0]), (0, 0, 220), -1)
        cv2.putText(frame, "ALERT: CROWDED!", (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame, n


files = sorted(Path(args.frames).glob("*.jpg"))
if args.limit:
    files = files[: args.limit]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
writer = None
hist = [deque(maxlen=15) for _ in panels]  # 패널별 최근 15프레임의 처리 시간
counts = [[] for _ in panels]

for i, f in enumerate(files):
    tiles = []
    for k, (title, model, dev) in enumerate(panels):
        img = cv2.imread(str(f))
        r = model.predict(img, device=dev, imgsz=640, conf=args.conf, classes=[0], verbose=False)[0]  # classes=[0]: 사람만
        hist[k].append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])  # 전체 처리 시간(ms)
        tile, n = draw(img, title, r.boxes.xyxy.cpu().numpy(), hist[k])
        counts[k].append(n)
        tiles.append(tile)
    both = cv2.hconcat(tiles)  # 왼쪽 + 오른쪽 이어 붙이기
    if writer is None:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (both.shape[1], both.shape[0]))
    writer.write(both)
    if i % 100 == 0:
        print(f"{i}/{len(files)} 프레임 처리", flush=True)

writer.release()
for k, (title, _, _) in enumerate(panels):
    c = counts[k]
    print(f"[{title}] 사람 수 평균 {sum(c)/len(c):.1f} / 최소 {min(c)} / 최대 {max(c)}")
print("저장:", args.out)
