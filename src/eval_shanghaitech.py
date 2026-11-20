"""ShanghaiTech Part B 시험 사진(316장)에서 모델이 센 사람 수를 정답 인원수와 비교한다.

사용: python src/eval_shanghaitech.py
(데이터셋은 data/shanghaitech/part_B_final 에 풀어 둔다. 출처는 README 참고)
"""
import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "data" / "shanghaitech" / "part_B_final" / "test_data"
OUT = ROOT / "benchmark" / "shanghaitech_results.json"

images = sorted((TEST / "images").glob("IMG_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))


def gt_count(img_path):
    """사진 하나의 정답 인원수 (머리 위치 점의 개수)"""
    mat = sio.loadmat(str(TEST / "ground_truth" / f"GT_{img_path.stem}.mat"))
    return len(mat["image_info"][0, 0][0, 0][0])


gt = np.array([gt_count(p) for p in images])
print(f"사진 {len(images)}장, 정답 인원 평균 {gt.mean():.1f}명 (최소 {gt.min()}, 최대 {gt.max()})")

# 비교할 모델: (이름, 경로, 장치)
from devices import ultra_device  # 이 PC에 내장 그래픽이 없으면 CPU로 바꿔 준다

DEV = ultra_device("GPU")  # 'intel:gpu' 또는 'intel:cpu'
models = [(f"YOLO11n OpenVINO FP16 ({DEV})", ROOT / "models" / "yolo11n_fp16_openvino_model", DEV)]
results = []
for name, path, dev in models:
    model = YOLO(str(path), task="detect")
    for conf in (0.25, 0.35):
        t = time.perf_counter()
        det = np.array([
            len(model.predict(str(p), device=dev, imgsz=640, conf=conf, classes=[0], verbose=False)[0].boxes)
            for p in images
        ])
        sec = time.perf_counter() - t
        row = {"model": name, "conf": conf, "images": len(images),
               "gt_mean": round(float(gt.mean()), 1), "det_mean": round(float(det.mean()), 1),
               "ratio_det_over_gt": round(float(det.sum() / gt.sum()), 3),
               "mae": round(float(np.abs(det - gt).mean()), 2),
               "corr": round(float(np.corrcoef(det, gt)[0, 1]), 3), "seconds": round(sec, 1)}
        print(row, flush=True)
        results.append(row)

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("저장:", OUT)
