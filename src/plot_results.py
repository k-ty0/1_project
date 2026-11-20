"""benchmark/results.json 을 읽어 비교 그래프(PNG)를 그린다."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmark"
rows = json.loads((OUT / "results.json").read_text(encoding="utf-8"))

# 글자/배경 색 (검은 글자, 흰 배경) 과 장치별 색 (색각 이상에도 구분되는 검증된 3색)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"CPU": "#2a78d6", "GPU": "#eb6834", "NPU": "#1baf7a"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    """눈금선은 옅게, 위·오른쪽 테두리는 없앤다."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def get(model, dev, key):
    for r in rows:
        if r["model"] == model and r["device"] == dev and key in r:
            return r[key]
    return None


# ---- 그래프 1: 모델별·장치별 속도(FPS) ----
groups = ["PyTorch", "OpenVINO-FP32", "OpenVINO-FP16", "OpenVINO-INT8"]
labels = ["PyTorch\n(원본)", "OpenVINO\nFP32", "OpenVINO\nFP16", "OpenVINO\nINT8"]
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
w = 0.26
for j, dev in enumerate(["CPU", "GPU", "NPU"]):
    xs, ys, es = [], [], []
    for i, g in enumerate(groups):
        v = get(g, dev, "fps")
        if v is not None:
            xs.append(i + (j - 1) * w)
            ys.append(v)
            es.append(get(g, dev, "fps_std") or 0)  # 5회 반복의 흔들림(표준편차)
    # yerr: 막대 위의 가는 선은 5회 반복 측정의 흔들림 범위
    ax.bar(xs, ys, width=w - 0.03, color=COLOR[dev], yerr=es,
           error_kw=dict(ecolor=INK, elinewidth=1, capsize=3),
           label={"CPU": "CPU", "GPU": "내장 그래픽(GPU)", "NPU": "NPU"}[dev])
    for x, y, e in zip(xs, ys, es):
        ax.text(x, y + e + 2.5, f"{y:.0f}", ha="center", va="bottom", fontsize=9, color=INK)  # 오차 막대 위에 값 표시
ax.set_xticks(range(len(groups)), labels)
ax.set_ylabel("초당 처리 장수 (FPS, 클수록 빠름)")
ax.set_title("YOLO11n 모델 계산 속도: 형식 × 장치 (5라운드 평균, 가는 선=흔들림 범위)", loc="left", fontsize=13, fontweight="bold", pad=34)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)  # 범례를 그래프 위쪽 바깥에 둬서 막대와 안 겹치게
style(ax)
fig.tight_layout()
fig.savefig(OUT / "fps_by_device.png", facecolor="white")
plt.close(fig)

# ---- 그래프 2: CPU에서의 속도·정확도·크기 (단위가 달라 3개로 나눠 그린다) ----
cpu = [(g, lab) for g, lab in zip(groups, labels)]
panels = [("fps", "속도 (FPS, 클수록 빠름)", "{:.0f}"),
          ("map50_95", "정확도 (mAP50-95, 클수록 정확)", "{:.3f}"),
          ("size_mb", "모델 크기 (MB, 작을수록 가벼움)", "{:.1f}")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=150)
for ax, (key, title, fmt) in zip(axes, panels):
    vals = [get(g, "CPU", key) for g, _ in cpu]
    errs = [get(g, "CPU", "fps_std") or 0 for g, _ in cpu] if key == "fps" else [0] * 4  # 속도만 오차 막대 표시
    bars = ax.bar(range(4), vals, width=0.6, color=COLOR["CPU"],
                  yerr=errs if key == "fps" else None,  # 흔들림 값이 있는 속도 그래프에만 오차 막대
                  error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, (v + e) * 1.02, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(4), [l.replace("\n", " ").replace("OpenVINO ", "OV ") for _, l in cpu], rotation=20, ha="right", fontsize=8)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, (max(vals) + max(errs)) * 1.15)
    style(ax)
fig.suptitle("CPU에서 원본 대비 OpenVINO 최적화 효과", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "cpu_tradeoff.png", facecolor="white")
print("저장 완료:", OUT / "fps_by_device.png", OUT / "cpu_tradeoff.png")

# ---- 그래프 3: 장치별 정확도 (FP16으로 계산해도, INT8로 압축해도 정확도가 유지되는지) ----
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
for j, dev in enumerate(["CPU", "GPU", "NPU"]):
    xs, ys = [], []
    for i, g in enumerate(groups[1:]):  # OpenVINO 3종만 (PyTorch는 CPU 한 가지라 제외)
        v = get(g, dev, "map50_95")
        if v is not None:
            xs.append(i + (j - 1) * w)
            ys.append(v)
    ax.bar(xs, ys, width=w - 0.03, color=COLOR[dev], label={"CPU": "CPU", "GPU": "내장 그래픽(GPU)", "NPU": "NPU"}[dev])
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ + 0.008, f"{y_:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(range(3), labels[1:])
ax.set_ylabel("정확도 (mAP50-95, 클수록 정확)")
ax.set_ylim(0, 0.62)
ax.set_title("장치별 정확도 비교 (coco128): NPU의 INT8만 크게 떨어짐", loc="left", fontsize=13, fontweight="bold", pad=34)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
style(ax)
fig.tight_layout()
fig.savefig(OUT / "map_by_device.png", facecolor="white")
print("저장 완료:", OUT / "map_by_device.png")
