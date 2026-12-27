# GDSC NeuMF — 全部實驗結果彙整

預測目標 `ln_ic50`，242,036 列、969 細胞株、295 藥物。所有實驗 seed 42、CPU、
Huber loss (δ=1.0)、Adam lr 1e-3、ReduceLROnPlateau、batch 1024、early stopping
patience 10、weight decay 1e-5（只加在 embedding）。

本檔涵蓋到 2026-12-21 為止的全部實驗。`RESULTS.md` 是 v1 當時的舊版記錄，只涵蓋
最上面那一組，兩者數字一致，但結論以本檔為準。

---

## 1. 三種切分

| 切分 | 來源 | train / val / test | test 中沒看過的實體 |
|---|---|---|---|
| **warm start**（`given_random`） | **使用者自己切好的** `GDSC_Final_Dataset`，原樣使用（Stratified Random Pair Split、70/15/15） | 169,425 / 36,306 / 36,305 | 無 |
| **unseen cell line**（`unseen_cell`） | 延伸分析：把三個檔union後改以細胞株分組 80/10/10 | 193,022 / 24,372 / 24,642 | 97 個細胞株 |
| **unseen drug**（`unseen_drug`） | 延伸分析：把三個檔union後改以藥物分組 80/10/10 | 191,187 / 26,002 / 24,847 | 29 個藥物 |

兩個冷啟動切分的 validation 本身也是冷的（val 的實體與 train 不重疊），所以
early stopping 是在冷啟動條件下選模型，不是偷看 warm start 的表現。

## 2. 六種設定

| 代號 | 說明 |
|---|---|
| `global mean` | baseline：全部預測訓練集平均 |
| `per-drug mean` | baseline：預測該藥在訓練集的平均 |
| `additive cell+drug` | baseline：μ + b_cell + b_drug，ridge 最小平方解（α=1.0） |
| **v1 NeuMF** | 原始雙塔模型。藥物只有 ID embedding，冷啟動時用同 pathway 的平均 embedding 補值 |
| **v2 ②（dd=0）** | 藥物塔加入側資訊（putative_target multi-hot + pathway one-hot），無 drug dropout |
| **v2 ②＋③（dd=0.3）** | 同上，另加 drug dropout 0.3 |
| **v2 ②＋③（dd=0.5）** | 同上，drug dropout 0.5 |

v2 的側資訊共 124 維：97 個「至少出現在 2 個藥」的 target token multi-hot、
`__TARGET_UNKNOWN__`（39 個藥，即資料中 `target_missing=1` 的 27,872 列）、
`__TARGET_RARE__`（74 個藥，target 有寫但都是只出現一次的自由文字）、
24 維 pathway one-hot、`__PATHWAY_UNKNOWN__`（0 個藥）。182 個藥至少有一個共享
target token。沒有使用任何外部資料。

v2 冷啟動的處理方式與 v1 不同：沒看過的藥直接把 ID embedding 歸零（正好是
drug dropout 訓練時模擬的狀態），整個表示改由側資訊編碼器產生，不再用
同 pathway 平均 embedding 補值。細胞株側則維持 v1 的 `tcga_desc` 組平均補值。

---

## 3. 主表：各設定 × 各切分 × 各指標（test set）

RMSE 與 MAE 越低越好，R² 與相關係數越高越好。「未跑」代表該組合沒有執行。

### 3.1 warm start（使用者自己的切分）

| 設定 | RMSE ↓ | MAE ↓ | R² ↑ | 每藥 Pearson ↑ | 每藥 Spearman ↑ |
|---|---|---|---|---|---|
| global mean | 2.7631 | 2.0980 | −0.0000 | n/a | n/a |
| per-drug mean | 1.4677 | 1.1075 | 0.7179 | n/a | n/a |
| additive cell+drug | 1.1750 | 0.8712 | 0.8192 | 0.6375 | 0.6266 |
| **v1 NeuMF** | **0.8922** | **0.6559** | **0.8957** | 0.7784 | 0.7660 |
| v2 ②（dd=0） | 0.9032 | 0.6625 | 0.8932 | 0.7762 | 0.7639 |
| v2 ②＋③（dd=0.3） | 0.9378 | 0.6974 | 0.8848 | **0.7843** | **0.7714** |
| v2 ②＋③（dd=0.5） | 未跑 | 未跑 | 未跑 | 未跑 | 未跑 |

### 3.2 unseen cell line

| 設定 | RMSE ↓ | MAE ↓ | R² ↑ | 每藥 Pearson ↑ | 每藥 Spearman ↑ |
|---|---|---|---|---|---|
| global mean | 2.7810 | 2.1278 | −0.0020 | n/a | n/a |
| per-drug mean | 1.5227 | 1.1324 | 0.6996 | n/a | n/a |
| additive cell+drug | 1.5242 | 1.1334 | 0.6990 | n/a | n/a |
| v1 NeuMF | 1.3869 | 1.0178 | 0.7508 | 0.4437 | 0.4222 |
| v2 ②（dd=0） | 未跑 | 未跑 | 未跑 | 未跑 | 未跑 |
| **v2 ②＋③（dd=0.3）** | **1.3738** | **1.0177** | **0.7555** | **0.4505** | **0.4245** |
| v2 ②＋③（dd=0.5） | 未跑 | 未跑 | 未跑 | 未跑 | 未跑 |

### 3.3 unseen drug

| 設定 | RMSE ↓ | MAE ↓ | R² ↑ | 每藥 Pearson ↑ | 每藥 Spearman ↑ |
|---|---|---|---|---|---|
| global mean | 2.4333 | 1.9982 | −0.0864 | n/a | n/a |
| per-drug mean | 2.4333 | 1.9982 | −0.0864 | n/a | n/a |
| **additive cell+drug** | **2.2638** | **1.8737** | **0.0597** | 0.6658 | 0.6562 |
| v1 NeuMF | 2.6858 | 1.9845 | −0.3235 | **0.7027** | **0.6923** |
| v2 ②（dd=0） | 2.3461 | 1.9155 | −0.0098 | 0.6141 | 0.6016 |
| v2 ②＋③（dd=0.3） | 2.3374 | 1.8888 | −0.0024 | 0.6468 | 0.6430 |
| v2 ②＋③（dd=0.5） | 2.3980 | 1.9214 | −0.0550 | 0.6507 | 0.6444 |

`n/a`：該模型在每個藥內的預測是常數，組內相關係數無定義。`unseen_cell` 的
additive baseline 也落入這種情況，因為沒看過的細胞株 `b_cell = 0`。
每藥相關係數只計入樣本數 ≥ 5 的藥：warm start 與 unseen cell 為 295 個藥，
unseen drug 為 29 個藥。

---

## 4. 單表彙整（簡報用，R² 與每藥 Pearson）

| 設定 | warm start R² | unseen cell R² | unseen drug R² | warm start Pear | unseen cell Pear | unseen drug Pear |
|---|---|---|---|---|---|---|
| additive cell+drug | 0.8192 | 0.6990 | **0.0597** | 0.6375 | n/a | 0.6658 |
| v1 NeuMF | **0.8957** | 0.7508 | −0.3235 | 0.7784 | 0.4437 | **0.7027** |
| v2 ②（dd=0） | 0.8932 | 未跑 | −0.0098 | 0.7762 | 未跑 | 0.6141 |
| v2 ②＋③（dd=0.3） | 0.8848 | **0.7555** | −0.0024 | **0.7843** | **0.4505** | 0.6468 |
| v2 ②＋③（dd=0.5） | 未跑 | 未跑 | −0.0550 | 未跑 | 未跑 | 0.6507 |

---

## 5. 訓練過程數據

| 設定 | 切分 | best epoch | 總 epoch | 訓練秒數 | 訓練集 in-sample R² |
|---|---|---|---|---|---|
| v1 NeuMF | warm start | 24 | 35 | 141 | 0.9450 |
| v1 NeuMF | unseen cell | 1 | 12 | 49 | 0.8427 |
| v1 NeuMF | unseen drug | 15 | 26 | 114 | 0.9328 |
| v2 ②（dd=0） | warm start | 51 | 62 | 387 | 0.9524 |
| v2 ②（dd=0） | unseen drug | 14 | 25 | 168 | 0.9072 |
| v2 ②＋③（dd=0.3） | warm start | 67 | 78 | 514 | 0.9348 |
| v2 ②＋③（dd=0.3） | unseen cell | 8 | 19 | 133 | 0.8599 |
| v2 ②＋③（dd=0.3） | unseen drug | 0 | 11 | 75 | 0.8116 |
| v2 ②＋③（dd=0.5） | unseen drug | 0 | 11 | 72 | 0.7753 |

兩件事值得在報告裡誠實交代：

- **v1 unseen cell（best epoch 1）與 v2 dd≥0.3 unseen drug（best epoch 0）都是
  第一個 epoch 就是最好的**，之後 validation RMSE 一路上升。意思是在這些冷啟動
  設定下，模型後續學到的東西幾乎都無法泛化到沒看過的實體，early stopping 等於
  挑了一個訓練得很淺的模型。
- **v2 加入 drug dropout 後 in-sample R² 明顯下降**（warm start 0.9524 → 0.9348，
  unseen drug 0.9072 → 0.8116），這正是 dropout 當正則化的預期行為。

---

## 6. 各設定差異說明

**② putative_target multi-hot 做了什麼。** v1 的藥物塔只有 ID embedding，一個
沒看過的藥就只能拿同 pathway 的藥的平均 embedding 硬補，而 pathway 只有 24 類、
顆粒度太粗，補出來的潛力值位置是錯的。② 把 `putative_target` 字串拆成 97 維
共享 target multi-hot，讓模型能從「這個藥打 EGFR」這種資訊直接算出一個藥物表示。
缺失有明確處理：真正 Unknown 與「有寫但是一次性自由文字」分別有自己的旗標，
不會默默變成全零而和其他藥混淆。只出現一次的 token 刻意不收，因為那等同藥物 ID，
對沒看過的藥沒有任何泛化能力。

**③ drug dropout 做了什麼。** 訓練時每個 batch 以機率 p 整個「藥」為單位把 ID
embedding 與 ID bias 歸零（同一個藥在同一個 batch 內一致地冷掉），並用 1/(1−p)
回放大。這等於在訓練階段就逼模型練習「只靠側資訊預測」，而不是等到推論時才
第一次遇到這種情況。

**兩者的分工從 ablation 看得很清楚：**

| | 修好絕對尺度（R²） | 保住組內排序（Pearson） | warm start 代價 |
|---|---|---|---|
| ② 單獨 | **做了幾乎全部**（−0.3235 → −0.0098） | 反而掉（0.7027 → 0.6141） | 幾乎無（0.8957 → 0.8932） |
| ③ 疊加 0.3 | 再小幅改善（→ −0.0024） | **救回**（→ 0.6468） | 明顯（→ 0.8848） |
| ③ 疊加 0.5 | 反而變差（→ −0.0550） | 幾乎沒再進步（→ 0.6507） | 未跑 |

---

## 7. 結論

**unseen drug 的校準問題已經修復，但模型並沒有贏過加法 baseline。** v1 在冷藥
情況下的 R² 是 −0.3235，比直接猜全域平均（−0.0864）還差；加入 target multi-hot
後變成 −0.0024 到 −0.0098，等於與「猜測試集平均」打平，RMSE 也從 2.686 降到
2.337。但 additive baseline 仍然以 RMSE 2.2638、R² 0.0597 小幅領先。報告的正確
措辭是「校準問題已修復、冷啟動下與加法 baseline 大致打平」，不是「贏過 baseline」。

**排序與校準之間存在真實取捨。** v1 的每藥 Pearson 0.7027 是在尺度完全錯掉的
情況下取得的（排序對、位置錯）；v2 把位置拉回來之後，Pearson 落到 0.6141（只有
②）或 0.6468（②＋③），與 baseline 的 0.6658 相當。這不是調參失誤，而是同一個
藥物表示被迫同時負責「這個藥大致多毒」與「哪些細胞株對它比較敏感」的結果。

**warm start 的退步由 ③ 負責，不是 ②。** 只加側資訊時 warm start 的 R² 從
0.8957 只掉到 0.8932（RMSE 0.892 → 0.903），幾乎看不出來；加上 drug dropout 0.3
才掉到 0.8848（RMSE → 0.938）。合理解釋是在 warm start 根本不需要冷啟動能力，
drug dropout 純粹成了過強的正則化。

**unseen cell line 小幅改善。** 1.3869 → 1.3738、R² 0.7508 → 0.7555。藥物側資訊
對細胞株冷啟動本來就不該有大作用，這個幅度符合預期。

**正式設定尚未選定，兩個候選並列：**

- **候選 A：只有 ②（dd=0）。** 若主結果是 warm-start 切分、冷啟動只當延伸分析，
  這個較適合：warm start 幾乎無損（R² 0.8932），冷啟動校準一樣修好（−0.0098），
  故事也最單純（「加入藥物側資訊就修好了冷啟動的校準」）。缺點是冷啟動的組內
  排序最差（Pearson 0.6141）。還缺 unseen cell line 的數字。
- **候選 B：②＋③（dd=0.3）。** 若要強調模型在冷啟動下的實用性，這個較適合：
  三種切分都跑齊了，冷啟動 R² 最好（−0.0024）、排序也救回一部分（0.6468），
  且 warm start 的每藥相關係數反而是全部設定中最高的（0.7843 / 0.7714）。代價是
  warm start 的 RMSE/R² 最差（0.9378 / 0.8848）。

選定之後需要補跑的格子：候選 A 缺 unseen cell line；候選 B 已齊全。

---

## 8. 檔案位置

| 設定 | 結果 | 圖 |
|---|---|---|
| v1 NeuMF | `results/metrics.json`、`results/train_log.txt`、`results/artifacts.npz` | `figures/` |
| v2 ②（dd=0） | `results_v2_dd00/` | `figures_v2_dd00/` |
| v2 ②＋③（dd=0.3） | `results_v2/` | `figures_v2/` |
| v2 ②＋③（dd=0.5） | `results_v2_dd50/` | `figures_v2_dd50/` |

程式碼：

- `src/neumf.py`、`src/train.py` — v1，未改動
- `src/drug_features.py` — ② 藥物側資訊建構
- `src/neumf_v2.py` — ②＋③ 的模型（`NeuMFSide`）
- `src/train_v2.py` — v2 訓練驅動程式，`--drug-dropout` 控制 ③，
  環境變數 `GDSC_V2_TAG` 控制輸出目錄
- `src/data_splits.py`、`src/baselines.py`、`src/metrics.py`、`src/figures.py` — 共用，未改動

重跑指令：

```powershell
# 候選 A：只有 ②
$env:GDSC_V2_TAG="_dd00"; .venv\Scripts\python.exe -I src\train_v2.py --drug-dropout 0.0

# 候選 B：②＋③
$env:GDSC_V2_TAG=""; .venv\Scripts\python.exe -I src\train_v2.py --drug-dropout 0.3
```
