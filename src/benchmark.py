"""PyTorch 원본 vs OpenVINO(FP32/FP16/INT8) 속도·정확도 비교 측정.

속도: OpenVINO를 직접 호출해서 '모델 계산 시간'만 잰다. (사진 읽기·그리기 같은 부수 작업 제외)
      측정 순서나 컴퓨터 상태의 영향을 줄이려고, 모든 모델을 라운드마다 번갈아 잰다.
정확도: Ultralytics로 coco128 전체의 mAP50-95를 잰다.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "benchmark"
OUT.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--rounds", type=int, default=5)  # 번갈아 재는 라운드 수
parser.add_argument("--iters", type=int, default=60)  # 한 라운드에서 모델마다 몇 번 돌릴지
parser.add_argument("--no-accuracy", action="store_true")  # 정확도 측정 건너뛰기 (빠른 재측정용)
args = parser.parse_args()

x = np.random.rand(1, 3, 640, 640).astype(np.float32)  # 임의의 입력 한 장 (계산 시간은 내용과 무관)
core = ov.Core()

# 측정 대상 목록: (이름, 장치, 파일 경로)
CASES = [("PyTorch", "CPU", MODELS / "yolo11n.pt")]
for prec in ["fp32", "fp16", "int8"]:
    for dev in ["CPU", "GPU", "NPU"]:
        CASES.append((f"OpenVINO-{prec.upper()}", dev, MODELS / f"yolo11n_{prec}_openvino_model"))


def file_size_mb(path):
    """모델 파일(또는 폴더) 크기를 MB로 계산"""
    if path.is_dir():
        return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)
    return round(path.stat().st_size / 1e6, 1)


# 1) 모든 모델을 미리 준비한다 (실패하는 조합은 건너뛴다)
runners, info = {}, {}
for name, dev, path in CASES:
    key = (name, dev)
    try:
        if name == "PyTorch":
            net = YOLO(str(path))
            net.fuse()  # 계산 전에 층을 합쳐 두는 일반적인 최적화 (공정한 비교를 위해)
            net = net.model.eval().float()
            tx = torch.from_numpy(x)

            def run(net=net, tx=tx):
                with torch.inference_mode():
                    net(tx)
            runners[key] = run
            info[key] = {"compute_precision": "f32"}
        else:
            comp = core.compile_model(str(path / "yolo11n.xml"), dev, {"PERFORMANCE_HINT": "LATENCY"})
            runners[key] = lambda comp=comp: comp(x)
            info[key] = {"compute_precision": str(comp.get_property("INFERENCE_PRECISION_HINT")).replace("<Type: '", "").replace("'>", "")}
        for _ in range(15):
            runners[key]()  # 준비 운동
        print("[준비 완료]", key, info[key], flush=True)
    except Exception as e:
        print("[건너뜀]", key, "->", str(e).splitlines()[0][:100], flush=True)

# 2) 라운드마다 모든 모델을 번갈아 잰다 (각 라운드의 중앙값을 기록)
rounds = {k: [] for k in runners}
for r in range(args.rounds):
    for key, run in runners.items():
        ts = []
        for _ in range(args.iters):
            t = time.perf_counter()
            run()
            ts.append((time.perf_counter() - t) * 1000)  # ms
        rounds[key].append(statistics.median(ts))
    print(f"[라운드 {r + 1}/{args.rounds} 완료]", flush=True)

# 3) 정확도 (coco128 전체) - 장치마다 따로 잰다
def accuracy(name, dev, path):
    model = YOLO(str(path), task="detect")
    device = "cpu" if name == "PyTorch" else f"intel:{dev.lower()}"
    m = model.val(data="coco128.yaml", device=device, batch=1, imgsz=640, verbose=False, plots=False)
    return round(float(m.box.map), 4)


results = []
for name, dev, path in CASES:
    key = (name, dev)
    if key not in rounds:
        continue
    v = rounds[key]
    mean = statistics.mean(v)
    fps_runs = [1000 / m for m in v]
    row = {"model": name, "device": dev, "size_mb": file_size_mb(path), "rounds": args.rounds,
           "mean_ms": round(mean, 2), "std_ms": round(statistics.stdev(v), 2),
           "fps": round(1000 / mean, 1), "fps_std": round(statistics.stdev(fps_runs), 1),
           "compute_precision": info[key]["compute_precision"]}
    if not args.no_accuracy:
        try:
            row["map50_95"] = accuracy(name, dev, path)
        except Exception as e:
            print("[정확도 건너뜀]", key, "->", str(e).splitlines()[0][:100], flush=True)
    print("[결과]", row, flush=True)
    results.append(row)

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("저장:", OUT / "results.json")
