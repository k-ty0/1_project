"""사람 수 세기 + 혼잡도 알림 데모: PyTorch 원본 vs OpenVINO INT8 나란히 비교.

사용 예:
  사진 폴더(Mall 데이터셋)로 비교 영상 만들기 : python src/crowd_demo.py --out outputs/crowd_demo.mp4
  웹캠으로 비교하며 보기(q 키로 종료)          : python src/crowd_demo.py --source webcam --show --beep --low 2 --high 4
  웹캠 실시간 모드(최적화 모델만, 가장 빠름)   : python src/crowd_demo.py --source webcam --show --beep --fast --low 2 --high 4
  입력 1280으로 더 많이 찾기(느려짐)           : python src/crowd_demo.py --imgsz 1280 --conf 0.15 --low <여유 기준> --high <혼잡 기준>
    (입력을 키우면 센 사람 수가 늘어나므로 --low, --high 도 다시 정해야 한다. 기본값 14, 17 은 입력 640 용이다)
"""
import argparse
import shutil
import time
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["frames", "webcam"], default="frames")  # 입력: 사진 폴더 또는 웹캠
p.add_argument("--frames", default=str(ROOT / "data/mall/mall_dataset/frames"))  # 사진 폴더 (source=frames 일 때)
p.add_argument("--camera", type=int, default=0)  # 웹캠 번호 (source=webcam 일 때)
p.add_argument("--out", default=None)  # 결과 영상을 저장할 경로. 안 주면 저장하지 않는다 (카메라 영상 보호)
p.add_argument("--show", action="store_true")  # 화면 창으로 실시간 표시 (q 키로 종료)
p.add_argument("--beep", action="store_true")  # 혼잡 단계로 바뀔 때 경고음 (Windows)
p.add_argument("--imgsz", type=int, default=640)  # 모델 입력 크기. 1280 으로 키우면 작은 사람을 더 찾지만 느려진다 (기본 640)
p.add_argument("--device", default="intel:gpu")  # 최적화 모델 장치 (intel:cpu / intel:gpu). INT8 은 NPU 에서 정확도가 떨어져 권장하지 않음
p.add_argument("--width", type=int, default=640)  # 입력 프레임이 이보다 넓으면 이 가로 크기로 줄인다 (Mall·웹캠은 640이라 그대로)
p.add_argument("--snapshot", default=None)  # 마지막 프레임의 결과 화면을 이미지(PNG)로 저장한다 (README 화면용)
p.add_argument("--fast", action="store_true")  # 최적화 모델만 돌리는 실시간 모드 (원본과 비교하지 않음)
p.add_argument("--limit", type=int, default=0)  # 앞에서 몇 프레임만 쓸지 (0이면 전부)
p.add_argument("--low", type=int, default=14)  # 이 값 미만이면 '여유' (기본값은 Mall 영상에 맞춘 값, 웹캠은 직접 지정)
p.add_argument("--high", type=int, default=17)  # 이 값 초과면 '혼잡', 그 사이는 '보통'
p.add_argument("--conf", type=float, default=0.35)  # 이 확신도 미만의 탐지는 버림
args = p.parse_args()

from devices import ultra_device  # 이 PC에 없는 장치(예: 내장 그래픽)를 골랐으면 CPU로 바꿔 준다

args.device = ultra_device(args.device)

def optimized_model_path():
    """최적화 모델 폴더. 입력 640 은 INT8 모델, 그 외(예: 1280)는 FP16 모델 (없으면 변환해서 만든다)."""
    if args.imgsz == 640:
        return MODELS / "yolo11n_int8_openvino_model", "OpenVINO INT8"
    target = MODELS / f"yolo11n_fp16_{args.imgsz}_openvino_model"
    if not target.exists():
        print(f"입력 {args.imgsz}용 모델이 없어서 변환합니다 (처음 한 번, 1분 안팎)...", flush=True)
        out = Path(YOLO(str(MODELS / "yolo11n.pt")).export(format="openvino", quantize=16, imgsz=args.imgsz))
        if out.resolve() != target.resolve():
            shutil.move(str(out), str(target))
    return target, f"OpenVINO FP16 {args.imgsz}"


opt_path, opt_name = optimized_model_path()
# 두 모델: 왼쪽은 원본(CPU), 오른쪽은 최적화(OpenVINO). 둘 다 같은 입력 크기(--imgsz)로 돌린다.
panels = [
    ("PyTorch (original)", YOLO(str(MODELS / "yolo11n.pt")), "cpu"),
    (f"{opt_name} ({args.device.split(':')[-1].upper()})", YOLO(str(opt_path), task="detect"), args.device),
]

if args.fast:
    panels = panels[1:]  # 원본은 빼고 최적화 모델만 남긴다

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


def frame_source():
    """프레임을 하나씩 내보낸다: 사진 폴더(영상처럼 이어서) 또는 웹캠."""
    if args.source == "webcam":
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise SystemExit("웹캠을 열 수 없습니다. 다른 프로그램이 카메라를 쓰고 있는지 확인하세요.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()  # 카메라를 반드시 놓아준다
    else:
        for f in sorted(Path(args.frames).glob("*.jpg")):
            img = cv2.imread(str(f))
            max_w = max(args.width, args.imgsz)  # 입력을 키웠을 때(예: 1280) 사진을 먼저 줄여 버리지 않게 한다
            if img.shape[1] > max_w:  # 너무 큰 사진은 줄여서 글자와 박스가 알맞은 크기로 보이게 한다
                img = cv2.resize(img, (max_w, round(img.shape[0] * max_w / img.shape[1])))
            yield img


def beep():
    """혼잡 경고음 (Windows 에서만 동작, 아니면 조용히 건너뛴다)"""
    try:
        import winsound
        winsound.Beep(1000, 250)
    except Exception:
        pass


if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
writer = None
hist = [deque(maxlen=15) for _ in panels]  # 패널별 최근 15프레임의 처리 시간
counts = [[] for _ in panels]
prev_level = None
last_both = None
t_start = time.perf_counter()
n_frames = 0

for i, frame in enumerate(frame_source()):
    if args.limit and i >= args.limit:
        break
    tiles = []
    for k, (title, model, dev) in enumerate(panels):
        img = frame.copy()  # 두 모델이 서로의 그림에 영향을 주지 않게 복사본을 쓴다
        r = model.predict(img, device=dev, imgsz=args.imgsz, conf=args.conf, classes=[0], verbose=False)[0]  # classes=[0]: 사람만
        hist[k].append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])  # 전체 처리 시간(ms)
        tile, n = draw(img, title, r.boxes.xyxy.cpu().numpy(), hist[k])
        counts[k].append(n)
        tiles.append(tile)
    n_frames += 1
    # 경고음: 최적화 모델(맨 오른쪽)의 혼잡도가 '혼잡'으로 바뀌는 순간에만 한 번
    lv = level_of(counts[-1][-1])
    if args.beep and lv == "CROWDED" and prev_level != "CROWDED":
        beep()
    prev_level = lv
    both = cv2.hconcat(tiles)  # 왼쪽 + 오른쪽 이어 붙이기
    last_both = both  # 마지막으로 만든 결과 화면 (--snapshot 용)
    if args.out:
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (both.shape[1], both.shape[0]))
        writer.write(both)
    if args.show:
        cv2.imshow("crowd demo (q = quit)", both)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if i % 100 == 0:
        print(f"{i} 프레임 처리", flush=True)

if args.snapshot and last_both is not None:
    # 마지막 프레임의 결과 화면을 이미지로 저장한다. 같은 사진을 여러 번(--limit) 처리하면 첫 처리의 준비 시간이
    # FPS에서 빠져 실제 속도가 표시된다.
    Path(args.snapshot).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.snapshot, last_both)
    print("스냅샷 저장:", args.snapshot, f"(사람 수: {[c[-1] for c in counts]})")
if writer:
    writer.release()
if args.show:
    cv2.destroyAllWindows()
elapsed = time.perf_counter() - t_start
for k, (title, _, _) in enumerate(panels):
    c = counts[k]
    if c:
        print(f"[{title}] 사람 수 평균 {sum(c)/len(c):.1f} / 최소 {min(c)} / 최대 {max(c)}")
print(f"처리 {n_frames}프레임, 전체 {elapsed:.1f}초 (두 모델을 모두 돌린 속도 {n_frames/max(elapsed,1e-9):.1f}프레임/초)")
if args.out:
    print("저장:", args.out)
