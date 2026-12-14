# C0203｜助教場口頭報告講稿、Live Demo 操作與常問 Q&A（資工四甲 第 G2 組）

- **報告時間**：8 分鐘報告與 Demo ＋ 10 分鐘 Q&A
- **對應簡報**：`RSNA_C0203_TA.pptx` / `RSNA_C0203_TA.pdf`（9 頁：8 主頁 ＋ 1 備用頁）
- **Demo 程式**：`demo_app.py`（`http://127.0.0.1:7860`）
- **語速基準**：約每分鐘 230–250 字正常口語，預留切畫面與實機操作緩衝

---

## 一、節奏與分工總覽（合計 8:00）

| 頁次 | 主講 | 時間 | 主題 |
|---|---|---|---|
| P1–P2 | 洪偉城 | 1:00 | 封面與 `G2_code/` 程式架構資料流 |
| P3 | 林政維 | 0:50 | `prep.py` 前處理與防洩漏切分 |
| P4 | 楊程宇 | 0:50 | CP1 官方評分實作與推論／網頁安全設計 |
| P5 | 洪偉城 | 1:00 | CP2 YOLO11m、ConvNeXt TTA 與 WBF 實作 |
| P6–P7 | 呂昊宸 | 1:50 | CP3 `transforms.v2`、座標融合與 `mergeW.py` |
| P8 + 實機 | 全員分工 | 2:30 | 現場 Live Demo（`demo_app.py` + VS Code） |
| P9 | 備用頁 | — | 三階段工程設定總表（Q&A 查表用） |

---

## 二、逐頁口頭講稿（P1–P7）

### P1｜封面（洪偉城｜0:20）

> 助教好，我們是資工四甲第 G2 組。這場報告我們聚焦在程式碼架構、訓練與後處理實作細節，最後會留 2 分半鐘直接操作我們整合好的三階段互動網頁 Demo 與 GPU 即時推論。

### P2｜程式架構與端到端資料流（洪偉城｜0:40）

> 左邊是我們提交的 `G2_code/` 目錄結構，分成三個獨立又可銜接的模組：`CP1_baseline` 是程宇的 Faster R-CNN 與評估網頁、`CP2_yolo_convnext` 是我的 5-fold YOLO＋ConvNeXt、`CP3_fasterrcnn` 是昊宸的雙骨幹擴增與融合。
>
> 右邊是最終 **0.20877** 的端到端串接路徑：先由 `prep.py` 把 DICOM 轉成 512 PNG 並做病人三類分層；接著分兩路平行訓練——2A 產出 CP2 的 `william.csv`（0.191），2B 產出 CP3 的 `f4raw.csv`（0.199）；最後在 Step 3 經由 `mergeW.py` 做排名對齊與 IoU > 0.3 合併得到最終提交檔。整套管線在單張 **8GB 顯卡**上即可完整重現。接下來請政維講前處理程式碼。

### P3｜前處理與防洩漏切分實作（林政維｜0:50）

> 我負責說明 `prep.py` 的三個實作細節：
> 1. **第一是 DICOM 轉檔加速**：讀進原始 1024 灰階像素後，先套用 `CLAHE(clipLimit=2.0, tileGridSize=(8,8))` 拉開肺部白影對比，再用 `INTER_AREA` 縮小到 512×512，搭配 Python 多核 `Pool` 批次轉完全部 29,684 張影像。
> 2. **第二是邊界框無損換算**：YOLO 端把 `(x, y, w, h)` 直接除以 1024 轉成 `[0, 1]` 正規化中心座標；Faster R-CNN 端乘上 `SCALE=0.5` 轉成 `[x1, y1, x2, y2]`。
> 3. **第三最關鍵是防止 Data Leakage**：在原始 CSV 裡，有多個病灶框的病人會出現多列，如果直接切 train/val 會造成同一病人同時出現在訓練與驗證集。所以我先做 `drop_duplicates("patientId")` 去重，再以三類別做 `StratifiedKFold(5, random_state=42)`，確保每一折三類比例完全一致。交給程宇講評分與推論安全。

### P4｜CP1 實作：官方評分與安全推論管線（楊程宇｜0:50）

> 左邊是 `rsna_metrics.py` 的核心實作：先計算 `box_iou`，接著做 **Greedy Matching**——把所有預測框按信心由高到低排序，高分框優先搶還沒被配對的 Ground Truth；只要最佳 IoU 達標就把該 GT 放進 `matched[pid]` 集合避免重複計算 TP，沒配到就記為 FP。後續 CP2 跟 CP3 也都完整實作了官方 8 個 IoU 門檻（0.40–0.75）的平均分數。
>
> 右上角是 `train.py` 的實作重點：替換 `FastRCNNPredictor(..., num_classes=2)` 做遷移學習，搭配 SGD 與 AMP，推論驗證前一定呼叫 `model.eval()` 與 `torch.no_grad()`。
>
> 右下角是網頁 Demo 設計：後端加上執行緒鎖防止多執行緒同時存取 GPU 衝突，而且後端一次回傳原始框，前端拉門檻直接重繪免重跑模型；我們也把原本 CP1 的 `app.py` 升級成整合三階段並排、換切片與即時 DICOM 推論的 `demo_app.py`，等下會直接操作給助教看。交給偉城。

### P5｜CP2 實作：YOLO11m + ConvNeXt 與 5-fold WBF（洪偉城｜1:00）

> CP2 的程式碼刻意寫得很乾淨，三個核心檔案各有重點：
> - 左上 `train_det.py` 整個檔案只有 **25 行**：在 Windows 上一定要加 `if __name__ == "__main__":` 避免多進程重複 import；訓練參數上刻意把 `hsv_h=0, hsv_s=0, degrees=0, mosaic=0` 全關掉，因為四圖拼接會破壞胸腔左右肺的相對解剖位置，只保留左右翻轉 `fliplr=0.5`。
> - 左下 `train_cls.py` 是 ConvNeXt-Tiny 三分類，用 AdamW (`wd=0.05`) + OneCycleLR + label smoothing 訓練；推論加上 `torch.no_grad()` 與 `autocast`，同時做原圖與水平翻轉 `x.flip(3)` 的 softmax 平均 TTA。
> - 右上 `ensemble.py` 把 5 折的偵測與分類預測先存成 `.pkl` 快取，之後調後處理只要 **3 秒鐘**：先用 `weighted_boxes_fusion(iou_thr=0.4)` 合併五折框，再由 5 折分類平均把關（`< 0.25` 直接留空），留 `conf >= 0.03` 並往中心縮框 0.8 倍，就重現 **0.19070**。交給昊宸。

### P6｜CP3 實作：`transforms.v2` 擴增與座標融合（呂昊宸｜1:00）

> 我這邊用 PyTorch 原生 `torchvision.transforms.v2` 解決 Faster R-CNN 擴增最容易踩的坑。看左上角程式碼：只要把框包裝成 `tv_tensors.BoundingBoxes`，做隨機水平翻轉、平移縮放時框就會自動跟著影像同步變換；最後一行一定要接 **`SanitizeBoundingBoxes(min_size=4)`**，把平移出畫面或縮到小於 4 像素的退化框濾掉，不然訓練時會直接出現 **Loss NaN**。同支腳本也用 `--arch` 統一控管 FRCNN v1、v2 與 RetinaNet 的消融比較。
>
> 左下角是 `flip_preds.py` 與 `pp3.py`：把測試圖水平翻轉推論後，立刻用 `x1' = W - x2, x2' = W - x1` 還原座標並存成 `.pkl`；接著 `pp3.py` 一次讀入 v1/v2 原圖加翻轉共 **4 份 `.pkl`**，把重疊框依信心加權平均座標、取前 `K=2` 個框、縮框 0.86 倍再除以 `SCALE` 還原回 1024px，單邊就拿到 **0.19910**。

### P7｜跨架構合併：`mergeW.py` 排名對齊核心（呂昊宸｜0:50）

> 最後是拿到 **0.20877** 的關鍵腳本 `mergeW.py`，核心只有三步：
> - **Step 1 是 Rank-Mapping**：因為 Faster R-CNN 分數集中在 0.5 到 0.9，YOLO WBF 壓在 0.03 到 0.6，我們先各自把所有預測框由高到低排序，把 YOLO 第 $r$ 高分直接映射成 Faster R-CNN 第 $r$ 高分，消除兩邊尺度差異。
> - **Step 2 是 IoU 配對**：用 `torchvision.ops.box_iou` 算兩邊框的 IoU 矩陣，凡是 `IoU > 0.3` 就配對成同一個病灶群組，而且每個框只配一次避免重複合併。
> - **Step 3 是加權融合**：群內分數相加、座標按分數加權平均，最後取前 2 框且分數 `>= 0.45`。這樣兩邊都有畫到的共識框分數會加倍且座標更準，只有單邊畫到的雜訊框分數減半自然就被濾掉。右下角也附上完整端到端 CLI 指令。接下來我們直接進入現場 2 分半鐘 Live Demo！

---

## 三、P8＋現場 Live Demo 操作與口白（2:30｜切換至 `http://127.0.0.1:7860`）

### 上台前 1 分鐘準備清單
1. 啟動伺服器（**必須使用 `.venv`**）：
   ```powershell
   .venv\Scripts\python.exe demo_app.py
   ```
2. 瀏覽器開啟 `http://127.0.0.1:7860`（若 7860 被佔用可設 `$env:PORT=7861`；全程可離線執行）。
3. **預熱 GPU**：先切到分頁 ③ 按一次 `⚡ 抽一張「高機率肺炎」DICOM 即時跑`，讓 `cuda:0` 先載入 `ConvNeXt-Tiny` 與 `YOLO11m` 權重（首次約 3–5 秒，之後皆 < 1 秒），再切回分頁 ①「三階段並排」待命。
4. **選配 CP1 提交檔**：若要讓 Stage 1 顯示楊程宇的 `0.13139`，將該 CSV 複製到專案根目錄命名為 `cp1_submission.csv`（或 `CP1_baseline/submission.csv`）後重啟；未放置則自動使用 `submission_yolo_cls_s0.95.csv`（`0.12748`）。

---

### 【0:00–0:50】分頁 ①：三階段模型並排比較 ＋ 換切片（主操作：楊程宇）
- **操作動作**：停在「三階段並排」＋「三階段演進案例」，用滾輪或 `→` 切 2–3 張
  > 「助教請看，這是我們整合三個階段的本機展示網頁。畫面三欄同步顯示 **Stage 1 基準**、**Stage 2 CP2 (0.191)** 跟 **Stage 3 最終合併 (0.209)**。我們也實作了類似放射科檢視器的操作，可以用滑鼠滾輪或鍵盤方向鍵快速換切片，上方條也能即時調亮度、對比或灰階反相，同時讀取原始 DICOM 的 AP/PA 體位與性別年齡。」
- **操作動作**：點「跨架構互補 (117)」→ 切「單圖疊加檢視」→ 勾選開關 CP2 / FRCNN / 最終合併，拉動底部 `0.45` 門檻桿
  > 「我切到『跨架構互補』案例並改用單圖疊加檢視，可以看到青虛線是 YOLO、藍虛線是 Faster R-CNN，橘實線是合併後的結果；拉動下方門檻拉桿可以即時濾出雙架構高把握共識框。」

### 【0:50–1:40】分頁 ②：驗證集調參與即時官方 mAP（主操作：楊程宇）
- **操作動作**：切分頁 ②，停在「Not Normal 誤框陷阱」
  > 「第二個分頁載入了 Fold 0 全部 5,337 張驗證集，橘實線是醫師標註、青虛線是預測框，右上方會用前端即時重算 **官方 8 個 IoU 門檻平均 mAP**。像這張是典型的 Not Normal 陷阱——」
- **操作動作**：點「刻意放寬（示範誤框變 0 分）」→ 再點「CP2 最佳 (0.25/0.03/0.80)」
  > 「只要點刻意放寬把 `t_cls` 降到 0.05，馬上出現誤框、官方 mAP 直接變紅字 **0.0000**；切回 CP2 最佳門檻 `0.25`，ConvNeXt 就把誤框擋下來。」
- **操作動作**：點「陽性雙框命中」，慢慢把 `shrink` 從 `1.00` 拉到 `0.80`
  > 「換到陽性雙框案例，拉動 `shrink` 從 1.00 往 0.80 縮框，可以看到預測框更貼合醫師標註，右上角單張 mAP 與下方表格的 GT IoU 也同步上升。」

### 【1:40–2:15】分頁 ③：單張 DICOM 即時 GPU 推論（主講：洪偉城）
- **操作動作**：切分頁 ③，點「⚡ 抽一張高機率肺炎 DICOM 即時跑」
  > 「最後一個分頁是真正的現場 GPU 即時推論，不是讀快取。我點一下現場從測試集抽一張原始 `.dcm` 檔——後端在記憶體解碼、做 CLAHE、以 `model.eval()` 和 `torch.no_grad()` 跑 **ConvNeXt-Tiny (含 TTA)＋YOLO11m**。右上角可以看到正在用 `cuda:0`，1 秒內就跑出三分類機率條與預測框，而且一樣可以拉下方拉桿即時濾框，也支援直接上傳任意 `.dcm/.png/.jpg`。」

### 【2:15–2:30】VS Code 快速收尾進 Q&A（主講：呂昊宸）
- **操作動作**：切回簡報第 8 頁或 VS Code 開著 `ensemble.py` / `mergeW.py`
  > 「我們的 `ensemble.py` 和 `mergeW.py` 都開在 VS Code 裡隨時可以檢視；簡報第 8 頁右側也列了每位組員各自負責的檔案清單，接下來 10 分鐘 Q&A 歡迎助教直接指定程式碼或模型細節提問！」

---

## 四、助教場常問 Q&A 完整攻防題庫（10 分鐘 Q&A）

### Q1｜`prep.py` 怎麼確保沒有 Data Leakage？為什麼要先 `drop_duplicates("patientId")`？
- **對應檔案**：`CP2_yolo_convnext/prep.py`｜**主答**：林政維
- **標準回答**：  
  > 在 RSNA 官方標註檔裡，如果一位病人肺部有 2 個以上病灶框，CSV 中同一位 `patientId` 就會佔據多列。若直接用列（row）切 `train/val`，同一位病人的 X 光片會同時出現在訓練集與驗證集造成嚴重的 Data Leakage。因此我在切分前先呼叫 `df_class.drop_duplicates("patientId")` 確保每位病人只剩一筆代表紀錄，再用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 依三類別（Normal / Not Normal / Opacity）做病人層級分層切分。

### Q2｜原始 1024px DICOM 縮到 512px 時，YOLO 與 Faster R-CNN 的邊界框座標怎麼換算才不會偏移？
- **對應檔案**：`CP2_yolo_convnext/prep.py` / `CP3_fasterrcnn/code/pp3.py`｜**主答**：林政維 / 呂昊宸
- **標準回答**：  
  > 因為原始 DICOM 固定為 `1024×1024`，縮放到 `512×512` 時是等比例 `SCALE = 0.5`（使用 `cv2.INTER_AREA` 避免縮圖混疊）。在 **YOLO** 端我們直接將 `(x, y, w, h)` 轉成 `[0, 1]` 相對比例座標，例如 `(x + w/2) / 1024`，本身就具備解析度無關性；在 **Faster R-CNN** 端訓練時是將原座標乘上 `SCALE = 0.5` 轉為 `[x1, y1, x2, y2]`，最後在 `pp3.py` 輸出 Kaggle 提交檔前再統一除以 `SCALE` 還原回 1024px 尺度，確保與官方標準完全對齊。

### Q3｜`rsna_metrics.py` 的 Greedy Matching 與官方 8-IoU mAP 怎麼實作？一個 GT 被兩個預測框覆蓋怎麼算？
- **對應檔案**：`CP1_baseline/rsna_metrics.py`｜**主答**：楊程宇
- **標準回答**：  
  > 核心流程完全依照 Kaggle 官方規範：首先固定將所有預測框依信心分數**由高到低排序**（`ranked.sort(key=lambda r: r[0], reverse=True)`），確保高把握框優先搶配額；接著對每個 IoU 門檻 `t ∈ {0.40, 0.45, ..., 0.75}` 遍歷預測框，找出同張圖片中還不在 `matched[pid]` 集合裡、IoU 最大的 GT。只要 `best_iou >= iou_thr` 就計入 1 個 TP 並把該 GT 索引加入 `matched[pid]`；如果同一顆 GT 被第二個重疊的預測框覆蓋到，因為 GT 已被鎖定，第二個框就會被記為 FP，這也是為什麼後處理與 NMS/WBF 消除重複框這麼重要的原因。

### Q4｜`train_det.py` 為什麼關掉 `mosaic`、`degrees`、`hsv`？Windows 為什麼要包 `if __name__ == "__main__":`？
- **對應檔案**：`CP2_yolo_convnext/train_det.py`｜**主答**：洪偉城
- **標準回答**：  
  > 第一，針對醫療影像特性：`mosaic` 會把四張胸腔 X 光裁切拼接，直接破壞左右肺葉、縱膈腔與肋骨的相對解剖空間結構；旋轉（`degrees=0`）與色彩變換（`hsv_h=0, hsv_s=0`）對固定體位的灰階 X 光沒有益處反而混淆方向與對比，因此只保留符合左右肺對稱性的 `fliplr=0.5`。第二，因為 Windows 的 Python 多進程 DataLoader 採用 `spawn` 而非 Linux 的 `fork`，子進程會重新匯入主腳本，若不包 `if __name__ == "__main__":` 會遞迴開訓練行程導致記憶體爆炸。

### Q5｜`train_cls.py` 的水平翻轉 TTA 怎麼寫？推論時怎麼確保 BatchNorm/Dropout 與顯存安全？
- **對應檔案**：`CP2_yolo_convnext/train_cls.py`｜**主答**：洪偉城
- **標準回答**：  
  > 在 `predict(model, loader)` 上方先加上 `@torch.no_grad()` 關閉梯度計算圖、節省顯存並防止反向傳播污染，函式一開始強制呼叫 `model.eval()` 鎖定 BatchNorm running stats 並關閉 Dropout；接著在 `with torch.autocast("cuda"):` 下分別對原張量 `x` 與水平翻轉張量 `x.flip(3)` 計算 `softmax(1)` 機率，最後相加除以 2 轉回 CPU，就能穩定提升三分類準確度。

### Q6｜`ensemble.py` 的 WBF 參數（`iou_thr=0.4`, `skip_box_thr=0.01`）與 `.pkl` 快取設計的用意是什麼？
- **對應檔案**：`CP2_yolo_convnext/ensemble.py`｜**主答**：洪偉城
- **標準回答**：  
  > 在多折集成上，相較傳統 NMS 直接丟棄重疊框，**WBF（Weighted Boxes Fusion）** 會保留所有 IoU 大於 `0.4` 的預測框並按信心分數加權平均出更精準的框位置，`skip_box_thr=0.01` 則先清掉極低分雜訊、但仍保留足夠多候選框給後面的 `conf` 門檻調整。另外我們刻意先把 5 折偵測與分類預測存成 `.pkl` 快取檔，讓後續測試 `t_cls`、`conf` 與 `shrink` 參數組合時不用每次重跑 10 個模型推論，只需 **3 秒**即可完成後處理並產出提交檔。

### Q7｜`train_baseline.py` 為什麼改用 `torchvision.transforms.v2` 與 `SanitizeBoundingBoxes(min_size=4)`？沒加會怎樣？
- **對應檔案**：`CP3_fasterrcnn/code/train_baseline.py`｜**主答**：呂昊宸
- **標準回答**：  
  > 傳統 `transforms`（v1）只處理影像，若做平移或縮放時沒同步更新 bbox 座標會直接錯位；改用 `transforms.v2` 後，只要把框封裝成 `tv_tensors.BoundingBoxes`，影像跟邊界框就會自動執行完全一致的幾何變換。最後一定要串接 `T.SanitizeBoundingBoxes(min_size=4)`，因為隨機平移或縮小後，可能出現寬高 ≤ 0 或被截到 < 4px 的退化框，Faster R-CNN 計算 RPN / RoI regression loss 時會除到零直接產生 **Loss NaN**。

### Q8｜`flip_preds.py` 水平翻轉推論後座標怎麼還原？為什麼 `x1'` 是用 `W - x2` 而不是 `W - x1`？
- **對應檔案**：`CP3_fasterrcnn/code/flip_preds.py` / `pp3.py`｜**主答**：呂昊宸
- **標準回答**：  
  > 影像沿著垂直中線水平翻轉後，原本在右側邊界 `x2` 的點會鏡射變成新框的左側邊界，而原本左側 `x1` 會變成右側邊界，因此還原時必須左右對調：`x1' = W - x2`、`x2' = W - x1`（`y1, y2` 不變），才能保持正確的 `x1' < x2'` 格式與原圖對齊。還原後再存成 `.pkl` 讓 `pp3.py` 與原圖預測做 4-way 加權座標融合。

### Q9｜`mergeW.py` 的 Rank-Mapping 怎麼對齊兩邊分數？`IoU > 0.3` 與 `taken` 集合的作用是什麼？
- **對應檔案**：`CP3_fasterrcnn/code/mergeW.py`｜**主答**：呂昊宸
- **標準回答**：  
  > 因為兩套架構分數分佈完全不同（FRCNN 集中在 `0.5–0.9`，YOLO WBF 壓在 `0.03–0.6`），不能直接取平均。第一步 **Rank-Mapping** 先把 FRCNN 所有預測框由高到低排序成參考分佈 `ours`，再依 YOLO 框分數名次 `order` 對應取 `ours[:len(wall)]`，讓兩邊分數落在相同尺度；第二步計算 `box_iou` 矩陣，當 `iou[j, i] > 0.3` 且該目標尚未被配對（`i not in taken`）時就歸為同一病灶群組，用 `taken` 集合確保一對一配對不重複疊加；第三步群內分數相加、座標按分數加權平均，只取分數 `>= 0.45` 的前 2 框，讓共識框加倍放大、單邊雜訊自然減半被淘汰。

### Q10｜`demo_app.py` 為什麼拉門檻完全不會卡頓？多執行緒推論與沒有 CP1 CSV 時怎麼處理？
- **對應檔案**：`demo_app.py`｜**主答**：楊程宇
- **標準回答**：  
  > `demo_app.py` 採用原生 `ThreadingHTTPServer` 與零外部網頁框架設計：在分頁 ①② 中，後端於啟動時載入折 0 的 5,337 張驗證集快取及三階段測試集提交結果，一次把候選框 JSON 傳給瀏覽器，因此拉動 `t_cls`、`conf`、`shrink` 與重算 8-IoU 官方 mAP 完全在前端即時運算、零延遲。分頁 ③ 現場 GPU 推論則用全域 `MODEL_LOCK` 執行緒鎖保護 `ensure_models_loaded()` 與模型推論，避免多請求同時讀寫 CUDA 崩潰；另外若根目錄未放入 `cp1_submission.csv`，程式會自動退回載入本機現有的 `submission_yolo_cls_s0.95.csv`（`0.12748`）作為 Stage 1 對照。

---

## 五、組員 Q&A 程式碼認領速查表（對應簡報第 8 頁）

| 組員 | 貢獻比例 | 負責核心檔案（助教指定提問對應） |
|---|---|---|
| **洪偉城**（組長） | 30% | `CP2_yolo_convnext/{prep.py, train_det.py, train_cls.py, ensemble.py}` |
| **呂昊宸** | 28% | `CP3_fasterrcnn/code/{train_baseline.py, flip_preds.py, pp3.py, mergeW.py}` |
| **楊程宇** | 22% | `CP1_baseline/{train.py, rsna_metrics.py, app.py}`、`demo_app.py` |
| **林政維** | 20% | EDA 統計、病人層級切分驗證、冠軍解法與報告架構 |
