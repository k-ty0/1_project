"""YOLO 모델을 OpenVINO INT8(정수 압축) 형식으로 변환하는 스크립트."""
from pathlib import Path
import shutil

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent.parent / "models"

model = YOLO(str(MODELS / "yolo11n.pt"))  # convert.py 에서 받아둔 원본 모델

# data: 보정에 쓸 대표 사진 모음 (처음 실행 시 Ultralytics 공식 서버에서 자동 다운로드)
# quantize=8 : 숫자를 8비트 정수(INT8)로 압축
out = Path(model.export(format="openvino", quantize=8, data="coco128.yaml", imgsz=640))

target = MODELS / "yolo11n_int8_openvino_model"
if out.resolve() != target.resolve():  # 이미 원하는 이름으로 저장됐으면 옮길 필요 없음
    if target.exists():
        shutil.rmtree(target)  # 이전 결과가 있으면 지움
    shutil.move(str(out), str(target))
print(f"[완료] int8 -> {target}")
