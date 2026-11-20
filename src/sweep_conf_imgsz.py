"""확신도(conf) x 입력 크기(imgsz) 비교 실험: YOLO11n vs YOLO11s (OpenVINO FP16).

1) 입력 1280용 모델이 없으면 models/ 안에 새 이름으로 변환한다 (이미 있으면 건너뜀)
2) 입력 640/1280 각각에서 Mall 사진 2000장을 conf 0.05~0.35로 비교한다
   - 탐지 평균, 평균 절대 오차(MAE), 상관계수
   - 정밀도/재현율: 정답 머리 위치가 박스 안에 들어오면 '맞게 센 것'으로 보는 근사치
3) 입력 1280 모델의 계산 속도(CPU, GPU)를 번갈아 5라운드 x 60회로 잰다 (--skip-speed 로 생략 가능)
결과는 UTF-8 JSON으로 저장한다. 기존 결과 파일을 덮어쓰지 않도록 기본 이름은 새 이름이다.
Mall 사진은 data/ 밖으로 복사하거나 저장하지 않는다.

실행: (프로젝트 가상환경의) python src/sweep_conf_imgsz.py   (--skip-speed 로 속도 측정 생략)
"""
import argparse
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

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 맨 위 폴더 (어디서 실행해도 같은 기준)
ULTRA_DEV = ultra_device("GPU")  # 내장 그래픽이 있으면 'intel:gpu', 없으면 'intel:cpu'
MODELS = ROOT / "models"
MALL = ROOT / "data" / "mall" / "mall_dataset"

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(ROOT / "benchmark" / "sweep_conf_imgsz_results.json"))  # 결과 저장 위치
parser.add_argument("--skip-speed", action="store_true")  # 속도 측정 생략
args = parser.parse_args()

SIZES = [640, 1280]  # 비교할 입력 크기
CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.35]  # 비교할 확신도 기준
MIN_CONF = min(CONFS)  # 가장 낮은 기준으로 한 번만 돌리고, 나머지는 걸러서 계산


def model_dir(size, name):
    """모델 폴더 경로: 640은 기존 이름, 1280은 새 이름(_1280_)"""
    tag = "" if size == 640 else f"_{size}"
    return MODELS / f"yolo11{name}_fp16{tag}_openvino_model"


def prepare(size, name):
    """해당 입력 크기의 OpenVINO FP16 모델이 없으면 변환해서 새 이름으로 저장 (있으면 건너뜀)"""
    target = model_dir(size, name)
    if target.exists():
        return target
    pt = YOLO(str(MODELS / f"yolo11{name}.pt"))  # 파일이 없으면 공식 서버에서 내려받음
    out = Path(pt.export(format="openvino", quantize=16, imgsz=size))  # FP16 변환
    shutil.move(str(out), str(target))
    print("[변환 완료]", target, flush=True)
    return target


def folder_mb(path):
    """모델 폴더 크기(MB)"""
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)


# ---------- 정답 불러오기 ----------
files = sorted((MALL / "frames").glob("seq_*.jpg"))  # Thumbs.db 같은 파일은 제외
gt_mat = sio.loadmat(str(MALL / "mall_gt.mat"), struct_as_record=False, squeeze_me=True)
gt = gt_mat["count"].ravel().astype(float)  # 사진별 정답 인원수
heads = [np.atleast_2d(f.loc) for f in gt_mat["frame"]]  # 사진별 정답 머리 위치 (x, y)
assert len(files) == len(gt) == len(heads) == 2000, (len(files), len(gt), len(heads))


def evaluate(size, name):
    """한 모델을 가장 낮은 conf로 돌려 박스를 저장한 뒤, conf별 정확도를 계산"""
    model = YOLO(str(prepare(size, name)), task="detect")
    dets = []
    for f in files:
        r = model.predict(str(f), device=ULTRA_DEV, imgsz=size, conf=MIN_CONF,
                          classes=[0], verbose=False)[0]
        dets.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
    res = {}
    for conf in CONFS:
        counts, tp, nd = [], 0, 0
        for (boxes, scores), hd in zip(dets, heads):
            boxes = boxes[scores >= conf]  # 이 기준 이상만 사람으로 인정
            counts.append(len(boxes))
            nd += len(boxes)
            used = np.zeros(len(hd), bool)  # 이미 짝지은 머리 위치는 다시 쓰지 않음
            for b in boxes:
                inside = ((hd[:, 0] >= b[0]) & (hd[:, 0] <= b[2]) &
                          (hd[:, 1] >= b[1]) & (hd[:, 1] <= b[3]) & ~used)
                if inside.any():
                    used[np.argmax(inside)] = True
                    tp += 1
        c = np.array(counts, float)
        res[f"YOLO11{name}_conf{conf}"] = {
            "detected_mean": round(float(c.mean()), 2),
            "gt_mean": round(float(gt.mean()), 2),
            "mae": round(float(np.abs(c - gt).mean()), 2),  # 평균 절대 오차
            "corr": round(float(np.corrcoef(c, gt)[0, 1]), 4),  # 상관계수
            "precision": round(tp / max(nd, 1), 3),  # 센 것 중 진짜 사람 비율
            "recall": round(float(tp / gt.sum()), 3),  # 실제 사람 중 찾아낸 비율
        }
        print(f"[정확도] 11{name} 입력{size} conf{conf}", res[f"YOLO11{name}_conf{conf}"], flush=True)
    return res


def speed(size):
    """두 모델을 번갈아 5라운드 x 60회 돌려 모델 계산 시간만 잰다 (CPU, GPU)"""
    x = np.random.rand(1, 3, size, size).astype(np.float32)  # 임의 입력 (계산 시간은 내용과 무관)
    core = ov.Core()
    res = {}
    for dev in [d for d in ["CPU", "GPU"] if has(d)]:  # 이 PC에 있는 장치만 잰다
        comps ={n: core.compile_model(str(next(model_dir(size, n).glob("*.xml"))), dev,
                                       {"PERFORMANCE_HINT": "LATENCY"}) for n in ["n", "s"]}
        for c in comps.values():
            for _ in range(10):
                c(x)  # 준비 운동
        rounds = {n: [] for n in comps}
        for _ in range(5):
            for n, c in comps.items():  # 번갈아 측정
                ts = []
                for _ in range(60):
                    t = time.perf_counter()
                    c(x)
                    ts.append((time.perf_counter() - t) * 1000)
                rounds[n].append(statistics.median(ts))
        for n, v in rounds.items():
            m = statistics.mean(v)
            res[f"YOLO11{n}_{dev}"] = {"mean_ms": round(m, 2), "std_ms": round(statistics.stdev(v), 2),
                                       "fps": round(1000 / m, 1)}
            print(f"[속도] 11{n} 입력{size} {dev}", res[f"YOLO11{n}_{dev}"], flush=True)
    return res


if __name__ == "__main__":
    result = {"note": f"Mall 2000장, OpenVINO FP16, {ULTRA_DEV}, classes=[0]. 정밀도/재현율은 머리 위치 근사치.",
              "imgsz": {}}
    for size in SIZES:
        entry = {"size_mb": {n: folder_mb(prepare(size, n)) for n in ["n", "s"]},
                 "conf_sweep": {}}
        for n in ["n", "s"]:
            entry["conf_sweep"].update(evaluate(size, n))
        if size != 640 and not args.skip_speed:  # 640 속도는 compare_model_size.py 에서 이미 잼
            entry["speed_ms"] = speed(size)
        result["imgsz"][str(size)] = entry
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")  # UTF-8로 저장
    print("저장:", out)
