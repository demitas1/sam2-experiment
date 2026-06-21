"""
SAM2 最小動作確認スクリプト（Hiera-Small）
- 同梱サンプル notebooks/videos/bedroom（200フレーム）を使用
- 1フレーム目に点を1つ打ち、全フレームへ伝播
- マスクを PNG で出力（out_masks_small/）
- VRAM ピークを報告
"""
import os
import time
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

# このスクリプトは <repo>/runs/ に置かれている前提。リポジトリルートを起点に sam2/ を探す。
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAM2_DIR = os.environ.get("SAM2_DIR", os.path.join(PROJECT, "sam2"))
FRAME_DIR = os.path.join(SAM2_DIR, "notebooks", "videos", "bedroom")
OUT_DIR = os.path.join(PROJECT, "out_masks_small")
CKPT = os.path.join(SAM2_DIR, "checkpoints", "sam2.1_hiera_small.pt")
CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"  # hydra のパッケージ内相対パス

os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda")
print("device:", device, torch.cuda.get_device_name(0))

t0 = time.time()
predictor = build_sam2_video_predictor(CFG, CKPT, device=device)
print(f"model loaded in {time.time()-t0:.1f}s")

frame_names = sorted(
    [f for f in os.listdir(FRAME_DIR) if f.lower().endswith((".jpg", ".jpeg"))]
)
print(f"{len(frame_names)} frames in {FRAME_DIR}")

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    state = predictor.init_state(video_path=FRAME_DIR)

    # 1フレーム目（フレーム0）に正例の点を1つ打つ
    # bedroom サンプルの対象物あたりの座標
    points = np.array([[210, 350]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    _, obj_ids, mask_logits = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=0,
        obj_id=1,
        points=points,
        labels=labels,
    )
    print("added prompt on frame 0, obj_ids:", obj_ids)

    # 全フレーム伝播
    t1 = time.time()
    n_saved = 0
    for frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
        mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8) * 255
        Image.fromarray(mask).save(os.path.join(OUT_DIR, f"{frame_idx:05d}.png"))
        n_saved += 1
    dt = time.time() - t1

print(f"propagated + saved {n_saved} masks in {dt:.1f}s "
      f"({n_saved/dt:.1f} fps)")
peak = torch.cuda.max_memory_allocated() / 1024**3
print(f"peak VRAM allocated: {peak:.2f} GiB")
print("output:", OUT_DIR)
