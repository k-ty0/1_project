# 내장 그래픽/NPU에 FP32 계산을 억지로 시켜 보고, 기본 FP16 계산과 속도를 비교한다.
import statistics, time
import numpy as np
import openvino as ov
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 폴더

core = ov.Core()
x = np.random.rand(1, 3, 640, 640).astype(np.float32)
xml = str(ROOT / "models" / "yolo11n_fp32_openvino_model" / "yolo11n.xml")
from devices import available, has  # 이 PC에 없는 장치는 건너뛴다

print("이 PC에서 인식된 장치:", available())
for d in ("GPU", "NPU"):
    if has(d):
        print(f"{d} name:", core.get_property(d, "FULL_DEVICE_NAME"))
        print(f"{d} supported precisions:", core.get_property(d, "OPTIMIZATION_CAPABILITIES"))
    else:
        print(f"{d}: 이 PC에는 없어서 건너뜁니다.")

def bench(dev, hint):
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if hint:
        cfg["INFERENCE_PRECISION_HINT"] = hint
    c = core.compile_model(xml, dev, cfg)
    for _ in range(10):
        c(x)
    meds = []
    for _ in range(5):
        ts = []
        for _ in range(60):
            t = time.perf_counter(); c(x); ts.append((time.perf_counter() - t) * 1000)
        meds.append(statistics.median(ts))
    return statistics.mean(meds), statistics.stdev(meds)

for dev in [d for d in ["GPU", "NPU"] if has(d)]:
    for hint in [None, "f16", "f32"]:
        try:
            m, s = bench(dev, hint)
            print(f"{dev} FP32-model hint={hint}: {m:.2f}ms (std {s:.2f})", flush=True)
        except Exception as e:
            print(f"{dev} FP32-model hint={hint}: FAILED -> {str(e).splitlines()[0][:110]}", flush=True)
