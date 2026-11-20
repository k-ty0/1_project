# NPU INT8 출력이 기준(CPU FP32)과 어디서 얼마나 다른지 박스/점수로 나눠서 본다.
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 폴더

from devices import require  # 이 PC에 NPU가 없으면 안내만 하고 끝낸다

require("NPU", "NPU에서 INT8 출력이 어긋나는 것을 조사하는 진단")

core = ov.Core()
M = str(ROOT / "models" / "yolo11n_{}_openvino_model" / "yolo11n.xml")
imgs = sorted((Path(SETTINGS["datasets_dir"]) / "coco128" / "images" / "train2017").glob("*.jpg"))[:30]  # coco128 사진 30장

def load(p):
    im = cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (640, 640)), cv2.COLOR_BGR2RGB)  # 단순 리사이즈(진단용)
    return (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]

X = [load(p) for p in imgs]
variants = {"REF  CPU fp32": ("fp32", "CPU"), "NPU  fp16": ("fp16", "NPU"), "NPU  int8": ("int8", "NPU"),
            "GPU  int8": ("int8", "GPU"), "CPU  int8": ("int8", "CPU")}
outs = {}
for tag, (prec, dev) in variants.items():
    c = core.compile_model(M.format(prec), dev, {"PERFORMANCE_HINT": "LATENCY"})
    outs[tag] = [np.array(c(x)[0])[0] for x in X]  # 각 (84, 8400): 0~3행=박스, 4~83행=80개 클래스 점수

ref = outs["REF  CPU fp32"]
print(f"{'variant':14s} {'box err(px)':>12s} {'score err':>10s} {'score corr':>11s} {'person>0.25 count':>18s}")
for tag, o in outs.items():
    box = np.mean([np.abs(a[:4] - b[:4]).mean() for a, b in zip(o, ref)])  # 박스 좌표 평균 오차(픽셀)
    sc = np.mean([np.abs(a[4:] - b[4:]).mean() for a, b in zip(o, ref)])  # 클래스 점수 평균 오차
    cor = np.mean([np.corrcoef(a[4:].ravel(), b[4:].ravel())[0, 1] for a, b in zip(o, ref)])
    cnt = np.mean([(a[4] > 0.25).sum() for a in o])  # 사람(0번 클래스) 점수 0.25 초과 후보 수
    print(f"{tag:14s} {box:12.3f} {sc:10.5f} {cor:11.4f} {cnt:18.1f}")
