"""PyTorch 원본 vs OpenVINO(FP32/FP16/INT8) 속도·정확도 비교 측정."""
import argparse
import json
import statistics
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "benchmark"
OUT.mkdir(exist_ok=True)

# 측정에 쓸 사진 (coco128 데이터셋, 프로젝트 밖 폴더에 있음)
IMG_DIR = Path(SETTINGS["datasets_dir"]) / "coco128" / "images" / "train2017"
IMAGES = sorted(IMG_DIR.glob("*.jpg"))[:50]  # 50장
WARMUP = 5  # 처음 몇 장은 준비 운동이라 측정에서 뺀다

# (이름, 모델 경로, 장치) - PyTorch는 CPU만, OpenVINO는 CPU/GPU/NPU 모두 시도
CONFIGS = [("PyTorch", MODELS / "yolo11n.pt", "cpu")]
for prec in ["fp32", "fp16", "int8"]:
    for dev in ["cpu", "gpu", "npu"]:
        CONFIGS.append((f"OpenVINO-{prec.upper()}", MODELS / f"yolo11n_{prec}_openvino_model", f"intel:{dev}"))


def speed_test(path, device, repeats):
    """사진 50장 측정을 repeats번 반복해서, 평균과 흔들림(표준편차)을 돌려준다."""
    model = YOLO(str(path), task="detect")
    all_times = []  # 모든 사진의 처리 시간 (95% 지점 계산용)
    run_means = []  # 반복 1번마다의 평균 처리 시간
    for rep in range(repeats):
        times = []
        for i, img in enumerate(IMAGES):
            r = model.predict(str(img), device=device, imgsz=640, verbose=False)[0]
            if rep == 0 and i < WARMUP:
                continue  # 맨 처음 몇 장은 준비 운동이라 측정에서 뺀다
            times.append(r.speed["inference"])  # 모델이 계산한 시간만 (ms)
        run_means.append(statistics.mean(times))
        all_times += times
    mean = statistics.mean(run_means)
    std = statistics.stdev(run_means) if repeats > 1 else 0.0  # 반복 간 흔들림
    fps_runs = [1000 / m for m in run_means]  # 반복마다의 FPS
    p95 = sorted(all_times)[int(len(all_times) * 0.95) - 1]
    return {"repeats": repeats, "mean_ms": round(mean, 2), "std_ms": round(std, 2), "p95_ms": round(p95, 2),
            "fps": round(1000 / mean, 1), "fps_std": round(statistics.stdev(fps_runs) if repeats > 1 else 0.0, 1)}


def accuracy_test(path, device):
    """coco128 전체로 정확도(mAP50-95)를 잰다."""
    model = YOLO(str(path), task="detect")
    m = model.val(data="coco128.yaml", device=device, batch=1, imgsz=640, verbose=False, plots=False)
    return round(float(m.box.map), 4)


parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=5)  # 속도 측정 반복 횟수
parser.add_argument("--skip-accuracy", action="store_true")  # 정확도는 다시 안 재고 이전 결과 재사용
args = parser.parse_args()

# 정확도를 다시 안 잴 때는, 이전 결과 파일에서 값을 가져온다
old_map = {}
if args.skip_accuracy and (OUT / "results.json").exists():
    for r in json.loads((OUT / "results.json").read_text(encoding="utf-8")):
        if "map50_95" in r:
            old_map[(r["model"], r["device"])] = r["map50_95"]

results = []
for name, path, dev in CONFIGS:
    row = {"model": name, "device": dev.replace("intel:", "").upper(),
           "size_mb": round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6, 1)
           if Path(path).is_dir() else round(Path(path).stat().st_size / 1e6, 1)}
    try:
        row.update(speed_test(path, dev, args.repeats))
        if dev in ("cpu", "intel:cpu"):  # 정확도는 CPU에서만 한 번씩 (모델 정밀도 비교용)
            row["map50_95"] = old_map.get((name, row["device"])) or accuracy_test(path, dev)
        print("[성공]", row, flush=True)
    except Exception as e:  # 지원 안 되는 조합은 건너뛴다
        row["error"] = str(e)[:120]
        print("[건너뜀]", name, dev, "->", row["error"], flush=True)
    results.append(row)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
