# SAM2 移動ロボット マスク生成

定点カメラで撮影した移動ロボット映像から、Blender 3Dメッシュ合成用の連番マスクを
[facebookresearch/sam2](https://github.com/facebookresearch/sam2) で生成するためのツール群。

- 本番モデル: **Hiera-Base+**（精度と省メモリのバランスが良い）。崩れ区間だけ Large で取り直すハイブリッドも可
- メインスクリプト: [`runs/sam2_robot_mask.py`](runs/sam2_robot_mask.py)（サブコマンド型 CLI）

### 動作要件

- CUDA 対応 GPU を推奨（CPU でも動作するが大幅に遅い）
- VRAM の目安: Hiera-Base+ のワーキングセットは約 8GB。VRAM が少ない場合は `--offload` 併用で軽減できる
- PyTorch は使用する CUDA 環境に合わせて導入する（例: Ampere 世代なら CUDA 12.1 ビルド）

---

## 1. セットアップ

リポジトリのルートで以下を実行する。`venv/`・clone する `sam2/`・チェックポイントは
このルート直下に配置する想定（`.gitignore` で除外済み）。

```bash
# Python 仮想環境
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip

# PyTorch（CUDA 環境に合わせて選択。例は CUDA 12.1 ビルド）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# SAM2 本体
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e ".[notebooks]"

# チェックポイント（SAM2.1 全4モデル）
cd checkpoints && ./download_ckpts.sh && cd ..
```

動作確認:

```bash
./venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 例: 2.5.1+cu121 True <GPU 名> と表示されれば OK
```

### ⚠️ 実行時の重要な注意

**スクリプトは必ず `runs/` ディレクトリ（= clone した `sam2/` を含まない場所）から実行する。**
リポジトリのルート直下から実行すると、clone した `sam2/` フォルダが Python パッケージ
`sam2` を隠してしまい `RuntimeError` になる。

```bash
cd runs                                  # ← ここから実行する
../venv/bin/python sam2_robot_mask.py ...
```

> 推論時に出る `cannot import name '_C'` 警告は**無害**（CUDA拡張の穴埋め後処理がスキップ
> されるだけで、マスク結果に影響しない）。

---

## 2. 使い方（CLI）

`runs/` から `../venv/bin/python sam2_robot_mask.py <サブコマンド> [オプション]` で実行する。
以下では `P=../venv/bin/python` とする。

### 全体の流れ

```
① frames    動画→連番JPEG
      ↓
② track     1フレーム目でロボット指定→全フレーム自動伝播
      ↓
③ overlay   元映像にマスクを重ねて崩れを目視確認
   detect   崩れフレームを統計量で自動検出
      ↓
④ retrack / semiauto   崩れ区間だけ取り直す
      ↓
⑤ finalize  合成向けにエッジを仕上げる
      ↓
   Blender レンダーと合成ソフトで重ねる
```

### ① frames — 動画を連番JPEGに分解

```bash
$P sam2_robot_mask.py frames --video input.mp4 --out frames
```

### ② track — 自動トラッキング

1フレーム目でロボットを点（または矩形）で指定し、全フレームへ伝播してマスクPNGを出力する。

```bash
# 点で指定（x y、画像座標）
$P sam2_robot_mask.py track --frames frames --out output_masks --point 960 540

# 矩形で指定（x1 y1 x2 y2）
$P sam2_robot_mask.py track --frames frames --out output_masks --box 880 480 1040 640

# 長尺で VRAM が苦しい場合は CPU offload
$P sam2_robot_mask.py track --frames frames --out output_masks --point 960 540 --offload
```

主なオプション:

| オプション | 説明 |
|---|---|
| `--point X Y` | 前景点（ロボット上の座標） |
| `--box X1 Y1 X2 Y2` | バウンディングボックス指定 |
| `--start N` | 指定を行うフレーム番号（既定 0） |
| `--model {tiny,small,base_plus,large}` | 既定 `base_plus` |
| `--offload` | 動画・状態を CPU にオフロード（長尺向け） |

### ③ 崩れの確認

```bash
# 目視確認用オーバーレイ（前景を赤半透明で重ねた画像）
$P sam2_robot_mask.py overlay --frames frames --masks output_masks --out overlay

# 統計量で崩れフレームを自動検出（面積急変・重心ジャンプ・前景消失）
$P sam2_robot_mask.py detect --masks output_masks --area-th 0.3 --centroid-th 80
# → 崩れ区間 [[78, 86], [150, 154], ...] が表示される
```

`detect` の閾値は映像ごとに調整する（`--area-th` 面積変化率 / `--centroid-th` 重心移動px / `--gap` 区間結合間隔）。

### ④ 崩れ区間の取り直し

**方法A（手動）** — 崩れの直前の正常フレームでロボット座標を指定して上書き:

```bash
$P sam2_robot_mask.py retrack --frames frames --masks output_masks \
    --start 76 --point 880 520 --max-frame 100
```

| オプション | 説明 |
|---|---|
| `--start N` | 再指定フレーム（崩れ直前の正常フレーム推奨） |
| `--point X Y` / `--box ...` | そのフレームでのロボット位置 |
| `--max-frame M` | 順方向はこのフレームまで上書き（後半を壊さない） |
| `--reverse` `--min-frame M` | 逆方向（時間を遡って）にも上書き |
| `--model large` | 崩れ区間だけ高精度 Large で取り直すハイブリッド運用 |

**方法B（半自動）** — track→detect→直前重心を流用した区間 retrack を一括実行:

```bash
$P sam2_robot_mask.py semiauto --frames frames --masks output_masks --point 960 540
```

> 崩れが広範囲だと直前フレームの重心も信頼できない。その区間は手動 `retrack` で取り直す。

### ⑤ finalize — マスク仕上げ

合成前にノイズ除去・侵食・フェザーでエッジを整える。

```bash
$P sam2_robot_mask.py finalize --masks output_masks --out final_masks --feather 2 --erode 1
```

出力 `final_masks/` を元フレームのアルファとして合成し、アルファ付き連番PNG / ProRes 4444 で
書き出せば、合成ソフトで最前面レイヤーとして扱える。

---

## 3. 合成でのレイヤー構成

```
[ロボットRGBA（元フレーム × final_masks）]  ← 最前面
[Blender 3Dメッシュ レンダー]              ← 中間
[実写映像]                                 ← 最背面
```
