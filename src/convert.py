"""YOLO 모델을 OpenVINO 형식(FP32, FP16)으로 변환하는 스크립트."""
from pathlib import Path
import shutil

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent.parent / "models"  # 모델 저장 폴더 (git에는 안 올라감)
MODELS.mkdir(exist_ok=True)

# 1) 원본 모델 받기: 처음 실행하면 Ultralytics 공식 서버에서 자동으로 내려받는다
pt_path = MODELS / "yolo11n.pt"
model = YOLO(str(pt_path))  # 파일이 없으면 다운로드됨

# 2) 변환할 두 가지 정밀도 (half=True 이면 FP16)
for name, use_half in [("fp32", False), ("fp16", True)]:
    out = Path(model.export(format="openvino", half=use_half, imgsz=640))  # 변환 실행
    target = MODELS / f"yolo11n_{name}_openvino_model"
    if target.exists():
        shutil.rmtree(target)  # 이전 결과가 있으면 지우고 새로 저장
    shutil.move(str(out), str(target))  # 이름을 fp32/fp16로 구분해서 이동
    print(f"[완료] {name} -> {target}")
