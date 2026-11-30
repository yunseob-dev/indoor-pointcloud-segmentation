"""`results/` 산출물로 README용 그래프를 그린다.

학습을 다시 돌리지 않고 런별 `metrics.csv`(에폭별 지표)와 `train.log`(best 에폭
클래스별 IoU)만 읽는다.

사용:
    uv run --extra viz python scripts/plot_results.py
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

#: 표시 순서 = 비교표 순서. 색은 이 순서로 고정한다(모델이 빠져도 남은 모델 색이 바뀌지 않는다).
MODELS = [
    ("pointnet", "PointNet", "#257de0"),
    ("dgcnn", "DGCNN", "#f47230"),
    ("pointnet2", "PointNet++", "#00b894"),
    ("point_transformer", "Point Transformer", "#f2a600"),
]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"
#: 단일 색상 순차 램프(밝음 → 어두움). 값이 클수록 진하다.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

_IOU_LINE = re.compile(r"IoU\[(\w+)\] = ([\d.]+|n/a)")


def read_metrics(run: Path) -> list[dict[str, float]]:
    with (run / "metrics.csv").open(encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_best_class_iou(run: Path) -> dict[str, float]:
    """`train.log`에서 `best epoch:` 다음에 찍힌 클래스별 IoU를 읽는다."""
    lines = (run / "train.log").read_text(encoding="utf-8").splitlines()
    start = max(i for i, ln in enumerate(lines) if ln.startswith("best epoch:"))
    out = {}
    for ln in lines[start + 1:]:
        m = _IOU_LINE.search(ln)
        if not m:
            break
        out[m.group(1)] = float("nan") if m.group(2) == "n/a" else float(m.group(2))
    if not out:
        raise ValueError(f"{run / 'train.log'}에 best 에폭 클래스별 IoU가 없다")
    return out


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=10, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_curves(root: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ends = []
    for key, name, color in MODELS:
        rows = read_metrics(root / key)
        ep = [r["epoch"] for r in rows]
        miou = [r["mIoU"] for r in rows]
        ax.plot(ep, miou, color=color, linewidth=2, solid_capstyle="round",
                solid_joinstyle="round", label=name)
        best = max(range(len(miou)), key=miou.__getitem__)
        # best 에폭 표시점: 표면색 링으로 선에서 떼어 낸다.
        ax.plot(ep[best], miou[best], "o", markersize=7, color=color,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ends.append((miou[-1], name, miou[best]))
    # 선 끝 직접 라벨. 끝값이 붙어 있으면 겹치지 않게 최소 간격으로 민다.
    ends.sort()
    placed = []
    for y, name, best in ends:
        y_txt = max(y, placed[-1] + 0.022) if placed else y
        placed.append(y_txt)
        ax.annotate(f"{name}  {best:.3f}", xy=(30, y), xytext=(31, y_txt),
                    color=TEXT, fontsize=10, va="center",
                    arrowprops={"arrowstyle": "-", "color": GRID, "linewidth": 1})
    ax.set_xlim(1, 30)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_ylim(0.3, 0.62)
    ax.set_xlabel("epoch", color=TEXT_2, fontsize=10)
    ax.set_ylabel("val mIoU (Area 5)", color=TEXT_2, fontsize=10)
    ax.set_title("Validation mIoU per epoch  ·  dot = best epoch, label = best mIoU",
                 color=TEXT, fontsize=12, loc="left", pad=12)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9, ncols=2)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.subplots_adjust(left=0.09, right=0.75, top=0.88, bottom=0.12)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def _ink_on(hex_color: str) -> str:
    """칸 배경 밝기에 따라 글자를 흰색/거의 검정으로 고른다."""
    r, g, b = to_rgb(hex_color)
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else TEXT


def plot_class_iou(root: Path, out: Path) -> None:
    per_model = [read_best_class_iou(root / key) for key, _, _ in MODELS]
    classes = list(per_model[0])
    grid = [[m[c] for m in per_model] for c in classes]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(7.2, 6.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    # 칸 사이 표면색 간격.
    ax.set_xticks([x - 0.5 for x in range(1, len(MODELS))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(classes))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for y, row in enumerate(grid):
        best = max(range(len(row)), key=row.__getitem__)
        for x, v in enumerate(row):
            bg = matplotlib.colors.to_hex(cmap(v))
            ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color=_ink_on(bg), fontweight="bold" if x == best else "normal")
    ax.set_xticks(range(len(MODELS)), [name for _, name, _ in MODELS])
    ax.set_yticks(range(len(classes)), classes)
    ax.xaxis.tick_top()
    ax.tick_params(colors=TEXT, labelsize=10, length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Per-class IoU at best epoch (S3DIS Area 5)  ·  bold = best per class",
                 color=TEXT, fontsize=12, loc="left", pad=34)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.86, bottom=0.03)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/s3dis_area5")
    ap.add_argument("--out", default="docs/images")
    a = ap.parse_args(argv)
    root, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_curves(root, out / "miou_curves.png")
    plot_class_iou(root, out / "class_iou.png")
    print(f"saved: {out / 'miou_curves.png'}, {out / 'class_iou.png'}")


if __name__ == "__main__":
    main()
