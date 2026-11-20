# 프로젝트: YOLO 객체 탐지 + OpenVINO 최적화 (사람 수 세기·혼잡도 알림)

## 프로젝트 목적
- YOLO로 영상 속 "사람"을 탐지하고, 사람 수에 따라 혼잡도(여유/보통/혼잡)를 표시하고 알림을 띄운다.
- 같은 모델을 PyTorch 원본과 OpenVINO(FP32, FP16, INT8)로 돌려 속도·정확도·모델 크기를 비교한다.
- 포트폴리오용 개인 프로젝트이며, 마감은 2026-11-20 17:50이다.

## 개발 환경
- Windows 11, Python 3.12, Intel Core Ultra 5 225H (CPU, 내장 그래픽, NPU 사용 가능)
- 가상환경은 `C:\Users\lenovo\venvs\yolo-openvino`에 있다. (D: 드라이브에서는 가상환경 생성이 멈춰서 C:에 만들었다.) 파이썬 실행은 `C:\Users\lenovo\venvs\yolo-openvino\Scripts\python.exe`로 한다.
- 주요 라이브러리: ultralytics, openvino, nncf, matplotlib

## 작업 규칙
- 작업은 한 단계씩 진행하고, 각 단계에서 무엇을 왜 하는지 설명한다.
- 커밋과 푸시는 반드시 사용자에게 허락을 받은 뒤에만 한다.
- 작업 브랜치는 `feat/yolo-openvino-crowd`이다. 원래 브랜치(main 등)는 직접 수정하지 않는다.
- 이 폴더는 git이 소유자 확인을 못 하는 드라이브(D:)에 있다. git 명령은 `git -c safe.directory=D:/1_project ...` 형태로 실행한다. 전역 설정은 바꾸지 않는다.

## 보안 규칙
- API 키, 토큰, 비밀번호는 코드에 직접 쓰지 않는다. 필요하면 `.env`에 두고 git에는 올리지 않는다.
- 모델과 데이터셋은 공식 출처(Ultralytics, 인텔)에서만 받는다.
- 개인이 찍힌 영상이나 촬영본은 git에 올리지 않는다. (`.gitignore`에 등록되어 있음)
- 푸시 전에 올라가는 파일 목록을 확인해서 비밀 값과 개인정보가 없는지 점검한다.

## 폴더 구조 (계획)
- `src/` : 탐지, 인원 수 세기, 혼잡도 판단 코드
- `benchmark/` : 속도·정확도 측정 스크립트와 결과 그래프
- `models/` : 변환한 모델 (git에 올리지 않음)
- `videos/` : 테스트 영상 (git에 올리지 않음)

## 추가 메모 (사용자가 직접 작성)

