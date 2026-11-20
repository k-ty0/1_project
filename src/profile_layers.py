# INT8/FP32 모델이 각 장치에서 층별로 어떻게 실행되는지 OpenVINO 프로파일로 확인한다.
import collections
import numpy as np
import openvino as ov
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 폴더

core = ov.Core()
x = np.random.rand(1, 3, 640, 640).astype(np.float32)
M = str(ROOT / "models" / "yolo11n_{}_openvino_model" / "yolo11n.xml")

def profile(dev, prec):
    c = core.compile_model(M.format(prec), dev, {"PERF_COUNT": True, "PERFORMANCE_HINT": "LATENCY"})
    req = c.create_infer_request()
    for _ in range(5):
        req.infer({0: x})  # 준비 운동
    by_type, by_exec, n_layers = collections.Counter(), collections.Counter(), 0
    total = 0.0
    iters = 20
    for _ in range(iters):
        req.infer({0: x})
        for p in req.get_profiling_info():
            t = p.real_time.total_seconds() * 1000 / iters  # 평균 ms
            total += t
            by_type[p.node_type] += t
            by_exec[p.exec_type] += t
            n_layers += 1 if _ == 0 else 0
    return n_layers, total, by_type, by_exec

for dev in ["CPU", "GPU", "NPU"]:
    for prec in ["fp32", "int8"]:
        try:
            n, total, by_type, by_exec = profile(dev, prec)
            print(f"\n##### {dev} / {prec.upper()}  layers={n}  sum of layer times={total:.2f}ms")
            print("  time by layer type :", [(k, round(v, 2)) for k, v in by_type.most_common(5)])
            print("  time by exec kernel:", [(k[:44], round(v, 2)) for k, v in by_exec.most_common(4)])
        except Exception as e:
            print(f"\n##### {dev} / {prec.upper()}  profiling FAILED: {str(e).splitlines()[0][:100]}")
