# NOTES.md — 開発ログ・補足メモ

## 環境構築 + 最小動作確認

### 動作確認した参考環境
- GPU: RTX 3060 12GB / capability (8,6) = sm_86 Ampere
- ドライバが CUDA 12.x 以降に対応していれば cu121 ビルドで問題なし
- Python 3.12 / ffmpeg 導入済み

### 構築したもの（すべてリポジトリルート直下）
- `venv/` … Python 仮想環境
  - torch **2.5.1+cu121** / torchvision 0.20.1+cu121 / numpy 2.4.4 で動作確認
  - SAM-2 を `pip install -e ".[notebooks]"` で導入
- `sam2/` … facebookresearch/sam2 を clone（editable インストール元）
- `sam2/checkpoints/*.pt` … SAM2.1 全4モデル
  - `sam2.1_hiera_{tiny,small,base_plus,large}.pt`
  - config は `configs/sam2.1/sam2.1_hiera_{t,s,b+,l}.yaml`（パッケージ内 hydra パス）

### 動作確認（Hiera-Small）
- スクリプト: `runs/test_video_small.py`
- 入力: 同梱サンプル `sam2/notebooks/videos/bedroom`（200フレーム, 960x540）
- 結果: 1フレーム目に点1つ → 全200フレーム伝播 → PNG 出力 `out_masks_small/`
  - **propagate 19.4s（10.3 fps）/ peak VRAM 3.15 GiB**（上記参考環境での実測）
  - 全フレームに前景マスクあり（伝播 OK）

### ハマりどころ（重要）
1. **clone 先が `sam2/` でパッケージ名と衝突する。**
   リポジトリルート直下から `python script.py` を実行すると、スクリプトの
   ディレクトリ（=ルート）が sys.path[0] に入り、中の `sam2/`
   リポジトリが本物のパッケージを隠して `RuntimeError` になる。
   → **対策: スクリプトは `runs/` などサブディレクトリに置き、そこから実行する。**
2. `_C` import 警告（"Skipping the post-processing step..."）が出るが**無害**。
   CUDA 拡張を未ビルドなだけ。マスク結果には影響しない。穴埋め後処理だけ制限。

### 実行テンプレ
```bash
cd runs
../venv/bin/python test_video_small.py   # 中立 cwd から実行すること
```

---

## 本番ワークフロー

設計ドキュメントの section 3〜6 を CLI として実装した。

### 成果物: `runs/sam2_robot_mask.py`（サブコマンド型 CLI）
SAM2.1 命名・本番 Base+・bfloat16 autocast・CPU offload フラグを反映済み。
全サブコマンドを bedroom サンプルで動作検証済み（下記すべて完走）:

| サブコマンド | 対応 section | 内容 |
|---|---|---|
| `frames`   | 2.3 | 動画→連番JPEG（ffmpeg ラッパ） |
| `track`    | 3   | 自動トラッキング（点 or box 指定→全フレーム伝播） |
| `detect`   | 5   | 崩れ自動検出（面積変化率・重心移動・消失）→区間化 |
| `retrack`  | 4   | 崩れ区間を直前正常フレームから再トラッキング上書き（順/逆方向, max/min-frame） |
| `semiauto` | 5.4 | track→detect→重心流用で区間 retrack を一括 |
| `overlay`  | 4.4 | 元フレームにマスク赤半透明オーバーレイ（崩れ目視確認用） |
| `finalize` | 6   | open + erode + GaussianBlur で合成向け仕上げ |

### ベンチ（bedroom 200フレーム 960x540, Base+, 上記参考環境）
- track: peak VRAM **3.36 GiB**（HD ではこれより増えるので本番映像で要再計測）
- モデルロード 1秒未満、伝播は Small と同等オーダー

### 使い方例（本番想定の一連の流れ）
```bash
cd runs
P=../venv/bin/python
$P sam2_robot_mask.py frames  --video input.mp4 --out frames
$P sam2_robot_mask.py track   --frames frames --out output_masks --point 960 540
$P sam2_robot_mask.py overlay --frames frames --masks output_masks --out overlay  # 目視
$P sam2_robot_mask.py detect  --masks output_masks                                # 崩れ当たり付け
# 崩れがあれば手動 or 半自動で取り直し
$P sam2_robot_mask.py retrack --frames frames --masks output_masks --start 76 --point 880 520 --max-frame 100
#   または: semiauto で一括（座標は直前重心を流用）
$P sam2_robot_mask.py semiauto --frames frames --masks output_masks --point 960 540
# 崩れ区間だけ Large で取り直すハイブリッド: retrack に --model large を付ける
$P sam2_robot_mask.py finalize --masks output_masks --out final_masks
```

### 未実施・今後
- 実映像で track→検出閾値(`--area-th`/`--centroid-th`)のチューニングが必要
  （bedroom は滑らかに動く対象でないので検出が多めに出る＝想定内）。
- HD 実映像での Base+ VRAM/速度の実測。
- `_C` 警告（穴埋め後処理スキップ）は引き続き無害。気になるなら CUDA 拡張ビルドも可。
- `runs/wf_*`・`out_masks_small/` は検証用の使い捨て出力（削除可）。
