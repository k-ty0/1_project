# 다른 PC에서 실행하기

이 프로젝트는 인텔 Core Ultra 5 225H 노트북 한 대에서 만들고 잰 것입니다. 다른 PC에서 실행할 때 알아 둘 점을 정리했습니다.

> **다른 PC에서 실제로 실행해 본 적은 없습니다.** 아래는 코드를 읽어서 확인한 것과, 이 노트북에서 "장치가 없는 상황"을 흉내 내어 시험한 것입니다.

## 1. 먼저 장치부터 확인하기

OpenVINO가 이 PC에서 어떤 장치를 인식하는지 확인합니다. 이 노트북에서는 `['CPU', 'GPU', 'NPU']`가 나옵니다.

```powershell
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

## 2. 장치별로 되는 것

| 장치 | 동작 조건 |
|---|---|
| CPU | 대체로 됩니다. 다만 OpenVINO는 인텔 CPU용이라 **AMD 등 다른 CPU는 확인하지 못했습니다.** |
| 내장 그래픽(GPU) | **인텔 그래픽**에서만 됩니다. NVIDIA나 AMD 그래픽은 OpenVINO의 GPU로 쓸 수 없습니다. |
| NPU | **인텔 Core Ultra 계열**에서만 되고, 드라이버가 설치되어 있어야 합니다. |

## 3. 스크립트가 장치가 없을 때 하는 일

`src/devices.py`가 이 PC에서 인식되는 장치를 확인합니다. 없는 장치를 쓰려고 하면 안내 문구를 출력하고 **CPU로 대신 실행**합니다.

| 스크립트 | 장치가 없을 때 | 시험한 것 |
|---|---|---|
| `crowd_demo.py` | 내장 그래픽이 없으면 CPU로 대신 실행 | 없는 장치를 골라 CPU로 바뀌는 것까지 **시험함** |
| `compare_model_size.py`, `sweep_conf_imgsz.py`, `eval_shanghaitech.py` | 내장 그래픽이 없으면 CPU로 실행하고, 속도 측정은 이 PC에 있는 장치만 잼 | 문법 검사만 함 |
| `benchmark.py` | 지원하지 않는 장치는 건너뛰고 계속함 (원래부터 이렇게 되어 있음) | 이 노트북에서만 실행함 |
| `diagnose_npu_int8.py`, `layerwise_npu_int8.py` | NPU 전용 진단이라 NPU가 없으면 안내만 하고 끝냄 | 끝내는 부분만 **시험함** |
| `check_compute_precision.py` | 없는 장치는 건너뜀 | 문법 검사만 함 |
| `profile_layers.py` | 장치마다 실패를 처리하도록 되어 있음 (이번에 고치지 않음) | 이 노트북에서만 실행함 |

시험하지 못한 것: 장치가 실제로 없는 PC에서 위 스크립트들을 처음부터 끝까지 돌려 보는 것, `plot_results.py`가 장치가 빠진 결과 파일로 그래프를 그리는 것.

## 4. 처음 해 볼 순서

1. 위 1번의 명령으로 장치를 확인합니다.
2. [README의 "실행 방법"](../README.md) 순서를 따라 합니다. 모델(`models/`)과 데이터(`data/`)는 저장소에 없어서 변환 스크립트로 다시 만들고, 데이터셋은 직접 내려받아야 합니다.
3. 내장 그래픽이 없는 PC에서 데모를 CPU로 직접 지정하려면 이렇게 합니다.

```powershell
python src/crowd_demo.py --device intel:cpu
```

## 5. 결과 숫자는 PC마다 다릅니다

- README의 속도와 정확도는 **이 노트북에서 잰 값**입니다.
- "CPU에서 INT8이 약 4.2배 빠르다"는 이 CPU에서 확인한 값이며, **다른 CPU에서도 같은 이득이 나오는지는 모릅니다.**
- "NPU에서만 INT8 정확도가 떨어진다"는 이 NPU에서만 확인한 현상입니다.
