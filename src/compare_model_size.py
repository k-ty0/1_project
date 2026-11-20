"""모델 크기 비교 실험: YOLO11n vs YOLO11s (둘 다 OpenVINO FP16).

1) yolo11s.pt 를 Ultralytics 공식 서버에서 받고 OpenVINO FP16으로 변환 (이미 있으면 건너뜀)
2) Mall 사진 2000장으로 '사람 수 세기' 정확도 비교 (정답: mall_gt.mat 의 count)
3) 모델 계산 시간만 따로 재는 속도 비교 (CPU, GPU)
결과는 benchmark/model_size_results.json 에 저장한다.
Mall 사진은 data/ 밖으로 복사하거나 저장하지 않는다.
"""
import json
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import openvino as ov
import scipy.io as sio
from ultralytics import YOLO

from devices import has, ultra_device  # 이 PC에 없는 장치는 CPU로 바꿔 준다

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 맨 위 폴더
ULTRA_DEV = ultra_device("GPU")  # 내장 그래픽이 있으면 'intel:gpu', 없으면 'intel:cpu'
MODELS = ROOT / "models"
FRAMES = ROOT / "data" / "mall" / "mall_dataset" / "frames"
GT_FILE = ROOT / "data" / "mall" / "mall_dataset" / "mall_gt.mat"
OUT = ROOT / "benchmark" / "model_size_results.json"

ROUNDS, ITERS = 5, 60  # 속도: 5라운드 x 60회
CONFS = [0.25, 0.35]  # 사람으로 인정할 최소 확신도
MODEL_DIRS = {"YOLO11n": MODELS / "yolo11n_fp16_openvino_model",
              "YOLO11s": MODELS / "yolo11s_fp16_openvino_model"}


def prepare_yolo11s():
    """yolo11s.pt 받기(자동 다운로드) + OpenVINO FP16 변환. 이미 있으면 그대로 둔다."""
    target = MODEL_DIRS["YOLO11s"]
    if target.exists():
        return
    model = YOLO(str(MODELS / "yolo11s.pt"))  # 파일이 없으면 공식 서버에서 내려받음
    out = Path(model.export(format="openvino", quantize=16, imgsz=640))  # FP16 변환
    shutil.move(str(out), str(target))
    print("[변환 완료]", target)


def folder_mb(path):
    """모델 폴더 크기(MB)"""
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)


def count_people(name, files, conf):
    """사진마다 사람 수를 센다 (같은 조건: OpenVINO, intel:gpu, imgsz=640, 사람만)"""
    model = YOLO(str(MODEL_DIRS[name]), task="detect")
    counts = []
    for f in files:
        r = model.predict(str(f), device=ULTRA_DEV, imgsz=640, conf=conf,
                          classes=[0], verbose=False)[0]
        counts.append(len(r.boxes))
    return np.array(counts, dtype=float)


def accuracy():
    gt = sio.loadmat(str(GT_FILE))["count"].ravel().astype(float)  # 정답 인원수
    files = sorted(FRAMES.glob("seq_*.jpg"))  # Thumbs.db 같은 파일은 제외
    assert len(files) == len(gt) == 2000, (len(files), len(gt))
    res = {}
    for name in MODEL_DIRS:
        for conf in CONFS:
            c = count_people(name, files, conf)
            res[f"{name}_conf{conf}"] = {
                "detected_mean": round(float(c.mean()), 2),
                "gt_mean": round(float(gt.mean()), 2),
                "mae": round(float(np.abs(c - gt).mean()), 2),  # 평균 절대 오차
                "corr": round(float(np.corrcoef(c, gt)[0, 1]), 4),  # 상관계수
            }
            print("[정확도]", name, conf, res[f"{name}_conf{conf}"], flush=True)
    return res


def speed():
    """OpenVINO 직접 호출로 모델 계산 시간만 측정. 두 모델을 번갈아 5라운드 x 60회."""
    x = np.random.rand(1, 3, 640, 640).astype(np.float32)
    core = ov.Core()
    res = {}
    for dev in [d for d in ["CPU", "GPU"] if has(d)]:  # 이 PC에 있는 장치만 잰다
        runs = {}
        for name, d in MODEL_DIRS.items():
            xml = next(d.glob("*.xml"))
            comp = core.compile_model(str(xml), dev, {"PERFORMANCE_HINT": "LATENCY"})
            for _ in range(15):
                comp(x)  # 준비 운동
            runs[name] = comp
        rounds = {n: [] for n in runs}
        for _ in range(ROUNDS):
            for n, comp in runs.items():  # 번갈아 측정
                ts = []
                for _ in range(ITERS):
                    t = time.perf_counter()
                    comp(x)
                    ts.append((time.perf_counter() - t) * 1000)
                rounds[n].append(statistics.median(ts))
        for n, v in rounds.items():
            m = statistics.mean(v)
            res[f"{n}_{dev}"] = {"mean_ms": round(m, 2), "std_ms": round(statistics.stdev(v), 2),
                                 "fps": round(1000 / m, 1), "round_medians_ms": [round(a, 2) for a in v]}
            print("[속도]", n, dev, res[f"{n}_{dev}"], flush=True)
    return res


if __name__ == "__main__":
    prepare_yolo11s()
    result = {"settings": {"imgsz": 640, "device_accuracy": ULTRA_DEV, "classes": [0],
                           "rounds": ROUNDS, "iters": ITERS, "precision": "FP16"},
              "size_mb": {n: folder_mb(d) for n, d in MODEL_DIRS.items()},
              "speed": speed(),
              "accuracy": accuracy()}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장:", OUT)
