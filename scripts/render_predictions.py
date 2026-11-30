"""S3DIS 방 하나에 대해 입력 RGB · 정답 · 모델별 예측을 나란히 렌더링한다.

학습된 체크포인트(`best.pt`)로 방의 블록 전부를 추론하고, 블록을 방 좌표로 이어 붙여
한 장의 그림으로 만든다. 체크포인트는 저장소에 넣지 않으므로 `--ckpt`로 경로 규칙을 준다.

사용:
    uv run --extra viz python scripts/render_predictions.py \\
        --data datas/s3dis --room Area_5_office_1 \\
        --ckpt "runs/s3dis_{model}/best.pt"
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

from pcseg.contracts.classes import S3DIS_SCHEMA
from pcseg.data.s3dis import expand_blocks
from pcseg.models import build_model

MODELS = [
    ("pointnet", "PointNet"),
    ("dgcnn", "DGCNN"),
    ("pointnet2", "PointNet++"),
    ("point_transformer", "Point Transformer"),
]
TEXT = "#191919"
TEXT_2 = "#666666"
SURFACE = "#ffffff"
CEILING = S3DIS_SCHEMA.names.index("ceiling")


def load_room(root: Path, room: str) -> tuple[np.ndarray, np.ndarray]:
    """방의 블록들을 ``(블록 수, 4096, 9)`` 데이터와 ``(블록 수, 4096)`` 라벨로 읽는다."""
    index, rooms = expand_blocks(root)
    by_file: dict[Path, list[int]] = {}
    for (path, i), r in zip(index, rooms, strict=True):
        if r == room:
            by_file.setdefault(path, []).append(i)
    if not by_file:
        sample = sorted({r for r in rooms if r.startswith("Area_5_")})[:8]
        raise ValueError(f"방 {room!r}이 없다. 예: {sample}")
    data, labels = [], []
    for path, idx in by_file.items():
        with h5py.File(path, "r") as f:
            data.append(np.asarray(f["data"][sorted(idx)], dtype=np.float32))
            labels.append(np.asarray(f["label"][sorted(idx)], dtype=np.int64))
    return np.concatenate(data), np.concatenate(labels)


def room_coords(data: np.ndarray) -> np.ndarray:
    """블록들을 실제 축척의 방 좌표로 되돌린다.

    6:9 채널은 방 크기로 나눈 정규화 좌표라 방 형태는 맞지만 가로세로 비율이 1이 된다.
    0:3은 블록 로컬 좌표(실제 m 단위, 블록마다 원점이 다름)다. 같은 블록 안에서
    ``로컬 = 정규화 × 방 크기 + 블록 오프셋``이므로, 블록별로 평균을 뺀 두 값의 기울기가
    곧 방 크기다. 그 크기를 곱해 축척을 되살린다.
    """
    local, norm = data[..., 0:3], data[..., 6:9]
    dl = local - local.mean(axis=1, keepdims=True)
    dn = norm - norm.mean(axis=1, keepdims=True)
    scale = (dl * dn).sum(axis=(0, 1)) / np.maximum((dn * dn).sum(axis=(0, 1)), 1e-12)
    return (norm * scale).reshape(-1, 3)


@torch.no_grad()
def predict(model: torch.nn.Module, data: np.ndarray, batch: int = 8) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(data), batch):
        logits = model(torch.from_numpy(data[s:s + batch]))
        out.append(logits.argmax(-1).numpy())
    return np.concatenate(out)


def _scatter(ax, xyz, colors, title, subtitle=None) -> None:
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=0.6, linewidths=0,
               depthshade=False)
    ext = xyz.max(0) - xyz.min(0)
    ax.set_box_aspect(ext)
    ax.view_init(elev=72, azim=-62)
    ax.set_axis_off()
    ax.set_title(title, color=TEXT, fontsize=12, pad=-2)
    if subtitle:
        ax.text2D(0.5, 0.93, subtitle, transform=ax.transAxes, ha="center",
                  color=TEXT_2, fontsize=9)


def render_gif(xyz, gt, pred, palette, out: str, room: str, frames: int = 36) -> None:
    """정답과 예측을 나란히 놓고 z축으로 한 바퀴 돌리는 GIF를 만든다."""
    fig = plt.figure(figsize=(9, 4.6), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    axes = []
    for i, (title, colors) in enumerate([("Ground truth", palette[gt]),
                                         ("Point Transformer", palette[pred])]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.set_facecolor(SURFACE)
        _scatter(ax, xyz, colors, title)
        axes.append(ax)
    fig.suptitle(f"S3DIS {room} · ceiling hidden", color=TEXT_2, fontsize=10, y=0.06)
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.05, wspace=0)
    images = []
    for k in range(frames):
        for ax in axes:
            ax.view_init(elev=55, azim=-62 + 360 * k / frames)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=SURFACE)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
    plt.close(fig)
    images[0].save(out, save_all=True, append_images=images[1:], duration=110, loop=0,
                   optimize=True)
    print(f"saved: {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datas/s3dis")
    ap.add_argument("--room", default="Area_5_office_1")
    ap.add_argument("--ckpt", required=True,
                    help="체크포인트 경로 규칙. {model}이 pointnet/dgcnn/pointnet2/"
                         "point_transformer로 바뀐다.")
    ap.add_argument("--out", default="docs/images/predictions.png")
    ap.add_argument("--max-points", type=int, default=120_000,
                    help="그림에 찍을 최대 점 수(무작위 추출). 추론은 전체 점으로 한다.")
    ap.add_argument("--gif", default=None,
                    help="주면 정답 vs Point Transformer 회전 GIF도 이 경로에 만든다.")
    a = ap.parse_args(argv)

    data, gt = load_room(Path(a.data), a.room)
    xyz = room_coords(data)
    rgb = np.clip(data[..., 3:6].reshape(-1, 3), 0, 1)
    gt = gt.reshape(-1)
    palette = np.array([matplotlib.colors.to_rgb(c) for c in S3DIS_SCHEMA.colors])

    preds = {}
    for key, name in MODELS:
        model = build_model(key, num_classes=len(S3DIS_SCHEMA), in_channels=9)
        state = torch.load(a.ckpt.format(model=key), map_location="cpu")
        model.load_state_dict(state)
        p = predict(model, data).reshape(-1)
        preds[name] = p
        print(f"{name}: acc {(p == gt).mean():.4f}")

    # 천장을 빼야 방 안이 보인다. 어느 패널이든 같은 점을 뺀다(정답 기준).
    keep = np.flatnonzero(gt != CEILING)
    rng = np.random.default_rng(0)
    if len(keep) > a.max_points:
        keep = np.sort(rng.choice(keep, a.max_points, replace=False))

    fig = plt.figure(figsize=(15, 9.8), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    panels = [("Input (RGB)", rgb, None), ("Ground truth", palette[gt], None)]
    panels += [(name, palette[p], f"point accuracy {(p == gt).mean():.3f}")
               for name, p in preds.items()]
    for i, (title, colors, sub) in enumerate(panels):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        ax.set_facecolor(SURFACE)
        _scatter(ax, xyz[keep], colors[keep], title, sub)

    present = sorted(set(np.unique(gt[keep])) |
                     set().union(*(np.unique(p[keep]) for p in preds.values())))
    handles = [Patch(color=S3DIS_SCHEMA.colors[c], label=S3DIS_SCHEMA.names[c])
               for c in present]
    leg = fig.legend(handles=handles, loc="lower center", ncols=len(handles),
                     frameon=False, fontsize=10, handlelength=1.2, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.suptitle(f"S3DIS {a.room} (held-out Area 5) · ceiling hidden",
                 color=TEXT, fontsize=14, x=0.02, ha="left", y=0.99)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.91, bottom=0.06, wspace=0.0, hspace=0.08)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved: {a.out}")

    if a.gif:
        sub = keep if len(keep) <= 50_000 else np.sort(rng.choice(keep, 50_000, replace=False))
        render_gif(xyz[sub], gt[sub], preds["Point Transformer"][sub], palette, a.gif, a.room)


if __name__ == "__main__":
    main()
