"""층별 비교: 같은 모델의 중간 층 출력을 CPU 와 NPU 에서 비교해, 오차가 처음 커지는 층을 찾는다."""
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parent.parent
from devices import require  # 이 PC에 NPU가 없으면 안내만 하고 끝낸다

require("NPU", "CPU와 NPU의 층별 출력을 비교하는 진단")

core = ov.Core()
IMG_DIR = Path(SETTINGS["datasets_dir"]) / "coco128" / "images" / "train2017"
NUM_PROBES = 40  # 관측 지점 개수 (모델 전체에 고르게 분포)
KINDS = {"Convolution", "Add", "Concat", "Multiply", "Softmax"}  # 관측할 층 종류


def load(p):
    """사진 한 장을 모델 입력 형태(1,3,640,640)로 바꾼다."""
    im = cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (640, 640)), cv2.COLOR_BGR2RGB)
    return (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]


X = [load(p) for p in sorted(IMG_DIR.glob("*.jpg"))[:3]]  # 사진 3장


def probe_outputs(prec, ref_names=None):
    """모델 중간에 관측 지점을 붙여서, 장치별로 (CPU, NPU) 출력 목록을 돌려준다."""
    names, results = None, {}
    for dev in ["CPU", "NPU"]:
        m = core.read_model(str(ROOT / "models" / f"yolo11n_{prec}_openvino_model" / "yolo11n.xml"))
        ops = [o for o in m.get_ordered_ops() if o.get_type_name() in KINDS and o.get_output_size() == 1]
        if names is None:  # 첫 장치에서 관측할 층을 고르고, 두 번째 장치도 같은 층을 쓴다
            step = max(1, len(ops) // NUM_PROBES)
            names = [(o.get_friendly_name(), o.get_type_name()) for o in ops[::step]]
        by_name = {o.get_friendly_name(): o for o in ops}
        m.add_outputs([by_name[n].output(0) for n, _ in names])
        c = core.compile_model(m, dev, {"PERFORMANCE_HINT": "LATENCY"})
        outs = []
        for x in X:
            r = c(x)
            outs.append([np.array(r[o]) for o in c.outputs])
        results[dev] = outs  # outs[사진번호][출력번호]
    return names, results


def report(prec):
    names, res = probe_outputs(prec)
    print(f"\n===== {prec.upper()} 모델: 층별 상대 오차 (NPU vs CPU, 사진 3장 평균, 작을수록 비슷) =====")
    print(f"{'#':>3s} {'종류':12s} {'오차':>8s}  층 이름")
    first_bad = None
    for i, (name, kind) in enumerate(names):
        errs = []
        for k in range(len(X)):
            a, b = res["NPU"][k][i], res["CPU"][k][i]
            errs.append(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))  # 상대 오차: 차이의 크기 / 기준의 크기
        e = float(np.mean(errs))
        if first_bad is None and e > 0.05:
            first_bad = (i, name, e)
        print(f"{i:3d} {kind:12s} {e:8.4f}  {name[-48:]}")
    print("처음으로 오차 5%를 넘은 층:", first_bad if first_bad else "없음")


report("int8")
report("fp16")  # 대조군: NPU 에서 정확도가 정상인 모델
