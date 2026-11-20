"""이 PC에서 OpenVINO가 인식하는 장치를 확인하고, 없는 장치 대신 CPU를 쓰게 해 주는 도우미.

내장 그래픽(GPU)은 인텔 그래픽에서만, NPU는 인텔 Core Ultra 계열에서만 인식된다.
다른 PC에서도 스크립트가 오류 없이 돌아가도록, 없는 장치는 CPU로 바꾸고 안내 문구를 출력한다.
"""
import openvino as ov


def available():
    """이 PC에서 OpenVINO가 인식하는 장치 목록 (예: ['CPU', 'GPU', 'NPU'])"""
    return ov.Core().available_devices


def has(device):
    """'GPU' 같은 장치가 이 PC에 있는지 (여러 개면 'GPU.0' 처럼 보이는 것도 인정한다)"""
    base = device.upper().replace("INTEL:", "")
    return any(d == base or d.startswith(base + ".") for d in available())


def ov_device(preferred="GPU"):
    """OpenVINO 장치 이름. 선호 장치(GPU/NPU)가 있으면 그것을, 없으면 CPU를 돌려준다."""
    base = preferred.upper().replace("INTEL:", "")
    if has(base):
        return base
    print(f"[안내] 이 PC에는 OpenVINO {base} 장치가 없어 CPU로 대신 실행합니다. (인식된 장치: {available()})", flush=True)
    return "CPU"


def ultra_device(preferred="GPU"):
    """Ultralytics 에 넘기는 장치 이름 ('intel:gpu', 'intel:cpu' 형태)"""
    return "intel:" + ov_device(preferred).lower()


def require(device, why):
    """꼭 그 장치가 있어야 의미 있는 스크립트용: 없으면 이유를 알리고 깔끔하게 끝낸다."""
    if not has(device):
        raise SystemExit(f"[안내] 이 스크립트는 {device} 장치가 있는 PC에서만 의미가 있습니다 ({why}). "
                         f"이 PC에서 인식된 장치: {available()}")
