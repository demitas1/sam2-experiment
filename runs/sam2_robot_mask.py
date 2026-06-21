#!/usr/bin/env python3
"""
SAM2 移動ロボット マスク生成ワークフロー

facebookresearch/sam2 を使い、定点カメラ映像から移動ロボットの連番マスクを生成する。
  - モデルは SAM2.1（sam2.1_hiera_*.pt / configs/sam2.1/*.yaml）
  - 本番モデルは Hiera-Base+。崩れ区間だけ Large で取り直すハイブリッドも可（--model large）
  - CUDA 利用時は bfloat16 autocast
  - 長尺向け CPU offload フラグ（--offload）

【重要】実行は必ずこの runs/ ディレクトリ（= clone した sam2/ を含まない場所）から。
  リポジトリのルート直下から実行すると clone した sam2/ がパッケージを隠して RuntimeError になる。

SAM2 本体・チェックポイントの場所は既定でリポジトリルート直下の sam2/ を見る。
別の場所に置く場合は環境変数 SAM2_DIR で上書きできる。

使い方（サブコマンド）:
  # 0. 動画 → 連番JPEG
  python sam2_robot_mask.py frames --video input.mp4 --out frames

  # 1. 自動トラッキング（section 3）: フレーム0でロボットを点指定し全フレーム伝播
  python sam2_robot_mask.py track --frames frames --out output_masks --point 960 540

  # 2. 崩れ自動検出（section 5）
  python sam2_robot_mask.py detect --masks output_masks

  # 3. 崩れ区間の再トラッキング（section 4）: 直前の正常フレームから上書き
  python sam2_robot_mask.py retrack --frames frames --masks output_masks \
        --start 76 --point 880 520 --max-frame 100

  # 4. 半自動（section 5.4）: 自動トラッキング → 崩れ検出 → 重心流用で区間再トラッキング
  python sam2_robot_mask.py semiauto --frames frames --masks output_masks --point 960 540

  # 5. 確認用オーバーレイ（section 4.4）
  python sam2_robot_mask.py overlay --frames frames --masks output_masks --out overlay

  # 6. マスク仕上げ（section 6）
  python sam2_robot_mask.py finalize --masks output_masks --out final_masks
"""
import argparse
import os
import subprocess
import sys

import numpy as np

# このスクリプトは <repo>/runs/ に置かれている前提。リポジトリルートを起点に sam2/ を探す。
# 別の場所に SAM2 を置く場合は環境変数 SAM2_DIR で上書きする。
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAM2_DIR = os.environ.get("SAM2_DIR", os.path.join(PROJECT, "sam2"))
CKPT_DIR = os.path.join(SAM2_DIR, "checkpoints")

# SAM2.1 のモデル名 → (config パッケージ内パス, チェックポイント)
MODELS = {
    "tiny":      ("configs/sam2.1/sam2.1_hiera_t.yaml",  "sam2.1_hiera_tiny.pt"),
    "small":     ("configs/sam2.1/sam2.1_hiera_s.yaml",  "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large":     ("configs/sam2.1/sam2.1_hiera_l.yaml",  "sam2.1_hiera_large.pt"),
}
OBJ_ID = 1


# --------------------------------------------------------------------------
# 共通: predictor 構築・マスク保存
# --------------------------------------------------------------------------
def build_predictor(model="base_plus"):
    """SAM2 video predictor を構築する（遅延 import で起動を軽く保つ）。"""
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    cfg, ckpt_name = MODELS[model]
    ckpt = os.path.join(CKPT_DIR, ckpt_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[model] {model}  device={device}", file=sys.stderr)
    return build_sam2_video_predictor(cfg, ckpt, device=device), device


def save_mask(mask_dir, frame_idx, logit_tensor):
    """logit テンソル(>0 を前景)をグレースケールPNG(前景=255)で保存。"""
    from PIL import Image

    mask_np = (logit_tensor > 0.0).cpu().numpy().squeeze().astype(np.uint8) * 255
    Image.fromarray(mask_np, mode="L").save(
        os.path.join(mask_dir, f"{frame_idx:05d}.png")
    )


def _autocast_ctx(device):
    import torch

    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext

    return nullcontext()


# --------------------------------------------------------------------------
# section 2.3: 動画 → 連番JPEG
# --------------------------------------------------------------------------
def cmd_frames(args):
    os.makedirs(args.out, exist_ok=True)
    cmd = [
        "ffmpeg", "-i", args.video, "-q:v", "2",
        "-start_number", "0", os.path.join(args.out, "%05d.jpg"),
    ]
    print("[ffmpeg]", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    n = len([f for f in os.listdir(args.out) if f.lower().endswith(".jpg")])
    print(f"{n} frames -> {args.out}")


# --------------------------------------------------------------------------
# section 3: 自動トラッキング
# --------------------------------------------------------------------------
def _add_prompt(predictor, state, frame_idx, points, labels, box):
    kwargs = dict(inference_state=state, frame_idx=frame_idx, obj_id=OBJ_ID)
    if box is not None:
        kwargs["box"] = np.array(box, dtype=np.float32)
    if points:
        kwargs["points"] = np.array(points, dtype=np.float32)
        kwargs["labels"] = np.array(labels, dtype=np.int32)
    predictor.add_new_points_or_box(**kwargs)


def cmd_track(args):
    import torch

    os.makedirs(args.out, exist_ok=True)
    predictor, device = build_predictor(args.model)

    points = [args.point] if args.point else []
    labels = [1] if args.point else []
    box = args.box

    with torch.inference_mode(), _autocast_ctx(device):
        state = predictor.init_state(
            video_path=args.frames,
            offload_video_to_cpu=args.offload,
            offload_state_to_cpu=args.offload,
        )
        _add_prompt(predictor, state, args.start, points, labels, box)

        n = 0
        for frame_idx, _obj_ids, masks in predictor.propagate_in_video(state):
            save_mask(args.out, frame_idx, masks[0])
            n += 1
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"saved {n} masks -> {args.out}  (peak VRAM {peak:.2f} GiB)")
    else:
        print(f"saved {n} masks -> {args.out}")


# --------------------------------------------------------------------------
# section 4: 崩れ区間の再トラッキング（手動指定で上書き）
# --------------------------------------------------------------------------
def cmd_retrack(args):
    import torch

    if not os.path.isdir(args.masks):
        sys.exit(f"マスクディレクトリが無い: {args.masks}（先に track を実行）")
    predictor, device = build_predictor(args.model)

    points = [args.point] if args.point else []
    labels = [1] if args.point else []
    box = args.box

    with torch.inference_mode(), _autocast_ctx(device):
        state = predictor.init_state(
            video_path=args.frames,
            offload_video_to_cpu=args.offload,
            offload_state_to_cpu=args.offload,
        )
        _add_prompt(predictor, state, args.start, points, labels, box)

        # 順方向に再伝播（max_frame まで上書き、以降は触らない）
        for frame_idx, _ids, masks in predictor.propagate_in_video(
            state, start_frame_idx=args.start
        ):
            if args.max_frame is not None and frame_idx > args.max_frame:
                break
            save_mask(args.masks, frame_idx, masks[0])
            print(f"[fwd] re-saved {frame_idx}", file=sys.stderr)

        # 逆方向（時間を遡って上書き）
        if args.reverse:
            for frame_idx, _ids, masks in predictor.propagate_in_video(
                state, start_frame_idx=args.start, reverse=True
            ):
                if args.min_frame is not None and frame_idx < args.min_frame:
                    break
                save_mask(args.masks, frame_idx, masks[0])
                print(f"[rev] re-saved {frame_idx}", file=sys.stderr)
    print(f"retrack done around frame {args.start}")


# --------------------------------------------------------------------------
# section 5: 崩れの自動検出
# --------------------------------------------------------------------------
def detect_broken_frames(mask_dir, area_threshold=0.3, centroid_threshold=80):
    import cv2

    files = sorted(f for f in os.listdir(mask_dir) if f.endswith(".png"))
    broken, prev_area, prev_centroid = [], None, None

    for fname in files:
        idx = int(os.path.splitext(fname)[0])
        mask = cv2.imread(os.path.join(mask_dir, fname), cv2.IMREAD_GRAYSCALE)
        fg = mask > 128
        area = int(fg.sum())

        if area == 0:  # 前景消失（ロスト）は即崩れ
            broken.append(idx)
            print(f"frame {idx}: 前景消失 → 崩れ")
            prev_area, prev_centroid = area, None
            continue

        ys, xs = np.nonzero(fg)
        centroid = (xs.mean(), ys.mean())
        is_broken = False

        if prev_area is not None and prev_area > 0:
            rate = abs(area - prev_area) / prev_area
            if rate > area_threshold:
                is_broken = True
                print(f"frame {idx}: 面積変化率 {rate:.2f} → 崩れ疑い")

        if prev_centroid is not None:
            dist = np.hypot(centroid[0] - prev_centroid[0],
                            centroid[1] - prev_centroid[1])
            if dist > centroid_threshold:
                is_broken = True
                print(f"frame {idx}: 重心移動 {dist:.1f}px → 崩れ疑い")

        if is_broken:
            broken.append(idx)
        prev_area, prev_centroid = area, centroid

    return broken


def group_into_segments(broken_frames, gap=3):
    if not broken_frames:
        return []
    broken_frames = sorted(broken_frames)
    segments = [[broken_frames[0], broken_frames[0]]]
    for f in broken_frames[1:]:
        if f - segments[-1][1] <= gap:
            segments[-1][1] = f
        else:
            segments.append([f, f])
    return segments


def cmd_detect(args):
    broken = detect_broken_frames(args.masks, args.area_th, args.centroid_th)
    segments = group_into_segments(broken, args.gap)
    print(f"\n崩れフレーム数: {len(broken)}")
    print(f"崩れ区間: {segments}")


# --------------------------------------------------------------------------
# section 5.4: 半自動ワークフロー（重心流用で区間再トラッキング）
# --------------------------------------------------------------------------
def get_point_for_frame(mask_dir, frame_idx):
    """直前の正常マスクの重心を座標として流用する。"""
    import cv2

    mask = cv2.imread(
        os.path.join(mask_dir, f"{frame_idx:05d}.png"), cv2.IMREAD_GRAYSCALE
    )
    if mask is None:
        raise ValueError(f"frame {frame_idx} のマスクが読めない")
    fg = mask > 128
    if fg.sum() == 0:
        raise ValueError(f"frame {frame_idx} も前景なし。手動指定が必要")
    ys, xs = np.nonzero(fg)
    return [float(xs.mean()), float(ys.mean())]


def cmd_semiauto(args):
    import torch

    os.makedirs(args.masks, exist_ok=True)
    predictor, device = build_predictor(args.model)

    # ① 全体を自動トラッキング
    print("=== 1st pass: 自動トラッキング ===")
    with torch.inference_mode(), _autocast_ctx(device):
        state = predictor.init_state(
            video_path=args.frames,
            offload_video_to_cpu=args.offload,
            offload_state_to_cpu=args.offload,
        )
        _add_prompt(predictor, state, 0, [args.point], [1], None)
        for frame_idx, _ids, masks in predictor.propagate_in_video(state):
            save_mask(args.masks, frame_idx, masks[0])

    # ② 崩れ検出
    print("=== 崩れ検出 ===")
    broken = detect_broken_frames(args.masks, args.area_th, args.centroid_th)
    segments = group_into_segments(broken, args.gap)
    print(f"崩れ区間: {segments}")

    # ③ 各区間を直前の正常フレームの重心から再トラッキング
    for start, end in segments:
        restart = max(0, start - 2)
        try:
            point = get_point_for_frame(args.masks, restart)
        except ValueError as e:
            print(f"  区間[{start},{end}] スキップ（{e}）。手動 retrack が必要")
            continue
        print(f"=== 再トラッキング: frame {restart}〜{end + 5}  point={point} ===")
        with torch.inference_mode(), _autocast_ctx(device):
            state = predictor.init_state(
                video_path=args.frames,
                offload_video_to_cpu=args.offload,
                offload_state_to_cpu=args.offload,
            )
            _add_prompt(predictor, state, restart, [point], [1], None)
            for frame_idx, _ids, masks in predictor.propagate_in_video(
                state, start_frame_idx=restart
            ):
                if frame_idx > end + 5:
                    break
                save_mask(args.masks, frame_idx, masks[0])
    print("semiauto done")


# --------------------------------------------------------------------------
# section 4.4: 確認用オーバーレイ
# --------------------------------------------------------------------------
def cmd_overlay(args):
    import cv2

    os.makedirs(args.out, exist_ok=True)
    n = 0
    for fname in sorted(os.listdir(args.masks)):
        if not fname.endswith(".png"):
            continue
        idx = os.path.splitext(fname)[0]
        frame = cv2.imread(os.path.join(args.frames, f"{idx}.jpg"))
        mask = cv2.imread(os.path.join(args.masks, fname), cv2.IMREAD_GRAYSCALE)
        if frame is None or mask is None:
            continue
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        overlay = frame.copy()
        overlay[mask > 128] = (0, 0, 255)
        blended = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        cv2.imwrite(os.path.join(args.out, f"{idx}.jpg"), blended)
        n += 1
    print(f"overlay {n} -> {args.out}")


# --------------------------------------------------------------------------
# section 6: マスク仕上げ
# --------------------------------------------------------------------------
def cmd_finalize(args):
    import cv2

    os.makedirs(args.out, exist_ok=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    n = 0
    for fname in sorted(os.listdir(args.masks)):
        if not fname.endswith(".png"):
            continue
        mask = cv2.imread(os.path.join(args.masks, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if args.erode > 0:
            mask = cv2.erode(mask, kernel, iterations=args.erode)
        if args.feather > 0:
            k = args.feather * 2 + 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        cv2.imwrite(os.path.join(args.out, fname), mask)
        n += 1
    print(f"finalized {n} -> {args.out}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="SAM2 robot mask workflow")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_model(sp):
        sp.add_argument("--model", default="base_plus", choices=list(MODELS),
                        help="本番は base_plus。崩れ区間だけ large で取り直すなら large")
        sp.add_argument("--offload", action="store_true",
                        help="長尺で VRAM が苦しい場合に CPU offload を有効化")

    sp = sub.add_parser("frames", help="動画→連番JPEG")
    sp.add_argument("--video", required=True)
    sp.add_argument("--out", default="frames")
    sp.set_defaults(func=cmd_frames)

    sp = sub.add_parser("track", help="自動トラッキング(section 3)")
    sp.add_argument("--frames", required=True)
    sp.add_argument("--out", default="output_masks")
    sp.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"))
    sp.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    sp.add_argument("--start", type=int, default=0, help="指定を行うフレーム")
    add_model(sp)
    sp.set_defaults(func=cmd_track)

    sp = sub.add_parser("retrack", help="崩れ区間の再トラッキング(section 4)")
    sp.add_argument("--frames", required=True)
    sp.add_argument("--masks", default="output_masks")
    sp.add_argument("--start", type=int, required=True, help="直前の正常フレーム")
    sp.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"))
    sp.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    sp.add_argument("--max-frame", type=int, default=None)
    sp.add_argument("--min-frame", type=int, default=None)
    sp.add_argument("--reverse", action="store_true")
    add_model(sp)
    sp.set_defaults(func=cmd_retrack)

    sp = sub.add_parser("detect", help="崩れ自動検出(section 5)")
    sp.add_argument("--masks", default="output_masks")
    sp.add_argument("--area-th", type=float, default=0.3)
    sp.add_argument("--centroid-th", type=float, default=80)
    sp.add_argument("--gap", type=int, default=3)
    sp.set_defaults(func=cmd_detect)

    sp = sub.add_parser("semiauto", help="半自動(section 5.4)")
    sp.add_argument("--frames", required=True)
    sp.add_argument("--masks", default="output_masks")
    sp.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"), required=True)
    sp.add_argument("--area-th", type=float, default=0.3)
    sp.add_argument("--centroid-th", type=float, default=80)
    sp.add_argument("--gap", type=int, default=3)
    add_model(sp)
    sp.set_defaults(func=cmd_semiauto)

    sp = sub.add_parser("overlay", help="確認用オーバーレイ(section 4.4)")
    sp.add_argument("--frames", required=True)
    sp.add_argument("--masks", default="output_masks")
    sp.add_argument("--out", default="overlay")
    sp.set_defaults(func=cmd_overlay)

    sp = sub.add_parser("finalize", help="マスク仕上げ(section 6)")
    sp.add_argument("--masks", default="output_masks")
    sp.add_argument("--out", default="final_masks")
    sp.add_argument("--feather", type=int, default=2)
    sp.add_argument("--erode", type=int, default=1)
    sp.set_defaults(func=cmd_finalize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
