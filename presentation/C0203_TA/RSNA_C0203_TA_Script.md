# C0203｜助教場口頭報告講稿、Live Demo 操作與常問 Q&A（資工四甲 第 G2 組）

- **報告時間**：8 分鐘報告與 Demo ＋ 10 分鐘 Q&A
- **對應簡報**：`RSNA_C0203_TA.pptx` / `RSNA_C0203_TA.pdf`（9 頁：8 主頁 ＋ 1 備用頁）
- **Demo 程式**：`demo_app.py`（`http://127.0.0.1:7860`）
- **語速基準**：一般口語大約每分鐘 230～250 字，切畫面和實機操作的時間已經算進去

---

## 一、節奏與分工總覽（合計 8:00）

| 頁次 | 主講 | 時間 | 主題 |
|---|---|---|---|
| P1～P2 | 洪偉城 | 1:00 | 封面與 `G2_code/` 程式架構資料流 |
| P3 | 林政維 | 0:50 | `prep.py` 前處理與防洩漏切分 |
| P4 | 楊程宇 | 0:50 | CP1 評分實作與推論／網頁安全設計 |
| P5 | 洪偉城 | 1:00 | CP2 YOLO11m、ConvNeXt TTA 與 WBF 實作 |
| P6～P7 | 呂昊宸 | 1:50 | CP3 `transforms.v2`、座標融合與 `mergeW.py` |
| P8 + 實機 | 全員分工 | 2:30 | 現場 Live Demo（`demo_app.py` + VS Code） |
| P9 | 備用頁 | 無 | 三階段工程設定總表（Q&A 查表用） |

---

## 二、逐頁口頭講稿（P1～P7）

### P1｜封面（洪偉城｜0:20）

> 助教好，我們是資工四甲第 G2 組。這場我們主要講程式架構，還有訓練和後處理的實作細節。最後留 2 分半，直接操作我們整合好的三階段網頁，也會現場用 GPU 跑推論。

### P2｜程式架構與端到端資料流（洪偉城｜0:40）

> 左邊是我們交的 `G2_code/` 目錄，分成三個模組，可以各自跑，也接得起來：`CP1_baseline` 是程宇的 Faster R-CNN 和評估網頁，`CP2_yolo_convnext` 是我的 5-fold YOLO 加 ConvNeXt，`CP3_fasterrcnn` 是昊宸的雙骨幹擴增和融合。
>
> 右邊是最後 0.20877 那份結果的完整路徑。第一步把 DICOM 轉成 512 的 PNG，按病人三類分層切分，CP2 用的是 `prep.py`，CP3 用自己的 `preprocess.py`。接著兩條線分開訓練：2A 是 CP2，產出 `william.csv`，0.191；2B 是 CP3，產出 `f4raw.csv`，0.199。最後 Step 3 用 `mergeW.py` 做排名對齊，IoU 大於 0.3 的框合併，得到最後的提交檔。整套在一張 8GB 的顯卡上就能重現。接下來請政維講前處理。

### P3｜前處理與防洩漏切分實作（林政維｜0:50）

> 我講 `prep.py` 裡的三個細節：
> 1. DICOM 轉檔。讀進原始 1024 的灰階像素後，先用 `CLAHE(clipLimit=2.0, tileGridSize=(8,8))` 把肺部白影的對比拉開，再用 `INTER_AREA` 縮到 512×512。用 Python 的 `Pool` 多核心一起跑，29,684 張一次轉完。
> 2. 框的座標換算。YOLO 這邊把 `(x, y, w, h)` 除以 1024，變成 `[0, 1]` 的正規化中心座標。Faster R-CNN 那邊是在 CP3 的 `train_baseline.py` 裡乘上 `SCALE=0.5`，轉成 `[x1, y1, x2, y2]`。
> 3. 最重要的是防止 Data Leakage。原始 CSV 裡，有好幾個框的病人會佔好幾列，直接切 train/val 的話，同一個病人可能同時出現在訓練集和驗證集。所以我先用 `drop_duplicates("patientId")` 去重，再按三個類別做 `StratifiedKFold(5, random_state=42)`，讓每一折的三類比例都一樣。
>
> 接下來交給程宇講評分和推論。

### P4｜CP1 實作：評分程式與安全推論管線（楊程宇｜0:50）

> 左邊是 `rsna_metrics.py` 的核心。先算 `box_iou`，然後做 Greedy Matching：所有預測框按信心從高到低排，分數高的先去配還沒被配走的 Ground Truth。最佳 IoU 有達標，就把那個 GT 放進 `matched[pid]`，避免重複算 TP；沒配到就算 FP。CP1 這支是單一 IoU 0.4 加 101 點內插的 AP，官方那種 8 個 IoU 門檻（0.40 到 0.75）的平均，是 CP2 的 `metric.py` 和 CP3 的 `train_baseline.py` 才實作的。
>
> 右上角是 `train.py`：把 head 換成 `FastRCNNPredictor(..., num_classes=2)` 做遷移學習，用 SGD 加 AMP。推論和驗證前一定會呼叫 `model.eval()` 和 `torch.no_grad()`。
>
> 右下角是網頁的設計。原本 CP1 的 `app.py` 後端有執行緒鎖，避免兩個請求同時搶 GPU；後端一次把原始框傳給前端，拉門檻時前端自己重畫，不用重跑模型。後來我們照這個做法寫了 `demo_app.py`，把三個階段並排、換切片、即時 DICOM 推論都整合進去，等一下會直接操作給助教看。交給偉城。

### P5｜CP2 實作：YOLO11m + ConvNeXt 與 5-fold WBF（洪偉城｜1:00）

> CP2 的程式我盡量寫得很短，主要三個檔案：
> - 左上的 `train_det.py` 整個只有 25 行。在 Windows 上一定要包 `if __name__ == "__main__":`，原因等一下 Q&A 可以細講。訓練參數裡 `hsv_h=0, hsv_s=0, degrees=0, mosaic=0` 全部關掉，因為 mosaic 把四張圖拼在一起，會打亂左右肺的相對位置，只留左右翻轉 `fliplr=0.5`。
> - 左下的 `train_cls.py` 是 ConvNeXt-Tiny 三分類，用 AdamW (`wd=0.05`) 加 OneCycleLR 和 label smoothing。推論時包 `torch.no_grad()` 和 `autocast`，原圖跟水平翻轉 `x.flip(3)` 各算一次 softmax 再平均，這就是 TTA。
> - 右上的 `ensemble.py` 先把 5 折的偵測和分類結果存成 `.pkl`，之後調後處理只要 3 秒。流程是先用 `weighted_boxes_fusion(iou_thr=0.4)` 合併五折的框，5 折分類機率平均後小於 0.25 就整張留空，再留 `conf >= 0.03` 的框，往中心縮成 0.8 倍，就能重現 0.19070。
>
> 交給昊宸。

### P6｜CP3 實作：`transforms.v2` 擴增與座標融合（呂昊宸｜1:00）

> Faster R-CNN 做擴增，最容易出錯的是框沒跟著圖一起動，我用 PyTorch 原生的 `torchvision.transforms.v2` 處理。看左上角：只要把框包成 `tv_tensors.BoundingBoxes`，翻轉、平移、縮放的時候框會自動跟著圖變。最後一定要接 `SanitizeBoundingBoxes(min_size=4)`，把移出畫面或縮到小於 4 像素的框丟掉，不然訓練可能直接報錯，或者 loss 變成 NaN。同一支程式用 `--arch` 切換 FRCNN v1、v2 和 RetinaNet，消融比較都用它跑。
>
> 左下角是 `flip_preds.py` 和 `pp3.py`。測試圖水平翻轉推論完，馬上用 `x1' = W - x2, x2' = W - x1` 把座標換回來，存成 `.pkl`。`pp3.py` 一次讀 v1、v2 的原圖和翻轉，總共 4 份 `.pkl`，重疊的框按信心加權平均座標，取前 `K=2` 個，縮成 0.86 倍，再除以 `SCALE` 換回 1024 的尺度。光這一邊就有 0.19910。

### P7｜跨架構合併：`mergeW.py` 排名對齊核心（呂昊宸｜0:50）

> 最後是拿到 0.20877 的 `mergeW.py`，核心就三步：
> - Step 1，Rank-Mapping。Faster R-CNN 的分數大多在 0.5 到 0.9，YOLO 經過 WBF 只有 0.03 到 0.6。我們先把兩邊所有框各自從高到低排，YOLO 第 $r$ 高的分數，直接換成 Faster R-CNN 第 $r$ 高的分數，這樣兩邊就在同一個尺度上。
> - Step 2，IoU 配對。用 `torchvision.ops.box_iou` 算兩邊框的 IoU 矩陣，`IoU > 0.3` 就算同一個病灶，而且每個框只配一次，不會重複合併。
> - Step 3，加權融合。同一組的分數相加，座標按分數加權平均，最後取前 2 框、分數 `>= 0.45` 的。兩邊都畫到的框分數會疊上去，座標也比較準；只有一邊畫到的，分數等於砍半，大多會被濾掉。
>
> 右下角有完整的指令可以從頭跑一遍。接下來直接進 2 分半的 Live Demo。

---

## 三、P8＋現場 Live Demo 操作與口白（2:30｜切換至 `http://127.0.0.1:7860`）

### 上台前 1 分鐘準備清單
1. 啟動伺服器（一定要用 `.venv`）：
   ```powershell
   .venv\Scripts\python.exe demo_app.py
   ```
2. 瀏覽器打開 `http://127.0.0.1:7860`（7860 被佔用的話可以設 `$env:PORT=7861`；全程不需要網路）。
3. 預熱 GPU：先切到分頁 ③ 按一次 `⚡ 抽一張「高機率肺炎」DICOM 即時跑`，讓 `cuda:0` 先載入 `ConvNeXt-Tiny` 和 `YOLO11m` 的權重（第一次大約 3 到 5 秒，之後都在 1 秒內），再切回分頁 ①「三階段並排」等著。
4. CP1 提交檔（可選）：如果要讓 Stage 1 顯示楊程宇的 0.13139，把那份 CSV 複製到專案根目錄或 `submissions/`，命名為 `cp1_submission.csv`，然後重啟。沒放的話，程式會自動改用 `submissions/submission_yolo_cls_s0.95.csv`（0.12748）。

---

### 【0:00～0:50】分頁 ①：三階段模型並排比較 ＋ 換切片（主操作：楊程宇）
- **操作**：停在「三階段並排」＋「三階段演進案例」，用滾輪或 `→` 換 2、3 張
  > 「助教請看，這是我們把三個階段整合起來的本機網頁。三欄同時顯示 Stage 1 基準、Stage 2 的 CP2（0.191）和 Stage 3 最後合併的結果（0.209）。操作方式參考放射科的看片軟體，滾輪或方向鍵可以換張，上面那條可以調亮度、對比，或是反相，也會讀出 DICOM 裡的 AP/PA 拍攝方向和病人的性別年齡。」
- **操作**：點「跨架構互補 (117)」→ 切「單圖疊加檢視」→ 勾選開關 CP2 / FRCNN / 最終合併，拉底部 `0.45` 門檻桿
  > 「我切到『跨架構互補』這組，改成單圖疊加。青色虛線是 YOLO，藍色虛線是 Faster R-CNN，橘色實線是合併後的結果。拉下面的門檻，就能看到哪些是兩邊都有把握的框。」

### 【0:50～1:40】分頁 ②：驗證集調參與即時官方 mAP（主操作：楊程宇）
- **操作**：切分頁 ②，停在「Not Normal 誤框陷阱」
  > 「第二個分頁放的是 Fold 0 全部 5,337 張驗證集。橘色實線是醫師標註，青色虛線是預測框，右上角用前端即時算官方 8 個 IoU 門檻的平均 mAP。這張是很典型的 Not Normal 陷阱。」
- **操作**：點「刻意放寬（示範誤框變 0 分）」→ 再點「CP2 最佳 (0.25/0.03/0.80)」
  > 「我點『刻意放寬』，把 `t_cls` 降到 0.05，馬上就多出誤框，mAP 直接變紅字 0.0000。切回 CP2 最佳的門檻 `0.25`，ConvNeXt 就把這個誤框擋掉了。」
- **操作**：點「陽性雙框命中」，慢慢把 `shrink` 從 `1.00` 拉到 `0.80`
  > 「換到有兩個病灶的陽性片，把 `shrink` 從 1.00 慢慢拉到 0.80，可以看到預測框越來越貼近醫師標註，右上角這張的 mAP 和下面表格裡的 GT IoU 也跟著上升。」

### 【1:40～2:15】分頁 ③：單張 DICOM 即時 GPU 推論（主講：洪偉城）
- **操作**：切分頁 ③，點「⚡ 抽一張高機率肺炎 DICOM 即時跑」
  > 「最後這個分頁是現場用 GPU 跑的，不是讀快取。我點一下，它會從測試集抽一張原始的 `.dcm`。後端在記憶體裡解碼、做 CLAHE，在 `model.eval()` 和 `torch.no_grad()` 底下跑 ConvNeXt-Tiny（含 TTA）和 YOLO11m。右上角顯示用的是 `cuda:0`，1 秒內就出來三分類的機率條和預測框。下面的拉桿一樣可以即時濾框，也可以直接上傳任何 `.dcm`、`.png`、`.jpg`。」

### 【2:15～2:30】VS Code 快速收尾進 Q&A（主講：呂昊宸）
- **操作**：切回簡報第 8 頁，或切到 VS Code 開著的 `ensemble.py` / `mergeW.py`
  > 「`ensemble.py` 和 `mergeW.py` 都開在 VS Code 裡，隨時可以看。簡報第 8 頁右邊也列了每個人負責哪些檔案。接下來 10 分鐘 Q&A，助教可以直接指定程式碼或模型細節來問。」

---

## 四、助教場可能被問的 Q&A（10 分鐘 Q&A）

### Q1｜`prep.py` 怎麼確保沒有 Data Leakage？為什麼要先 `drop_duplicates("patientId")`？
- **對應檔案**：`CP2_yolo_convnext/prep.py`｜**主答**：林政維
- **回答**：
  > RSNA 的標註檔裡，一個病人如果有 2 個以上的框，同一個 `patientId` 就會佔好幾列。直接按列切 `train/val` 的話，同一個病人的 X 光可能同時出現在訓練集和驗證集，這就是 Data Leakage。所以切之前我先用 `df_class.drop_duplicates("patientId")`，讓每個病人只剩一筆，再用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 按三個類別（Normal / Not Normal / Opacity）在病人層級分層切。

### Q2｜原始 1024px DICOM 縮到 512px 時，YOLO 與 Faster R-CNN 的邊界框座標怎麼換算才不會偏移？
- **對應檔案**：`CP2_yolo_convnext/prep.py` / `CP3_fasterrcnn/code/train_baseline.py`、`pp3.py`｜**主答**：林政維 / 呂昊宸
- **回答**：
  > 原始 DICOM 固定是 `1024×1024`，縮到 `512×512` 是等比例縮，`SCALE = 0.5`。CP2 的 `prep.py` 用 `cv2.INTER_AREA` 縮圖，比較不會有鋸齒；CP3 的 `preprocess.py` 是用 PIL 的 bilinear。座標的部分，YOLO 直接把 `(x, y, w, h)` 換成 `[0, 1]` 的比例，例如 `(x + w/2) / 1024`，所以跟解析度無關。Faster R-CNN 在 `train_baseline.py` 讀標註時把座標乘上 `SCALE`，轉成 `[x1, y1, x2, y2]`；輸出提交檔前，`pp3.py` 再除以 `SCALE` 換回 1024 的尺度，跟官方格式對齊。

### Q3｜`rsna_metrics.py` 的 Greedy Matching 怎麼實作？跟官方 8-IoU 分數有什麼不同？一個 GT 被兩個預測框蓋到怎麼算？
- **對應檔案**：`CP1_baseline/rsna_metrics.py`（官方 8-IoU 版本在 `CP2_yolo_convnext/metric.py`、`CP3_fasterrcnn/code/train_baseline.py`）｜**主答**：楊程宇
- **回答**：
  > 先把所有預測框按信心從高到低排（`ranked.sort(key=lambda r: r[0], reverse=True)`），讓分數高的先配。接著一個一個看預測框，在同一張圖裡找還不在 `matched[pid]` 裡、IoU 最大的 GT。只要 `best_iou >= iou_threshold` 就算 1 個 TP，把那個 GT 加進 `matched[pid]`；沒有就算 FP。所以同一個 GT 如果被兩個重疊的框蓋到，第一個框配走之後 GT 就被鎖住了，第二個框只能算 FP，這也是後處理一定要用 NMS 或 WBF 去掉重複框的原因。
  >
  > 要說清楚的是，CP1 這支預設 IoU 門檻是 0.4，算的是 101 點內插的 AP，比較像快速檢查用的指標。官方的算法是 IoU 0.40 到 0.75 共 8 個門檻、每個門檻算 TP / (TP + FP + FN) 再平均，這個在 CP2 的 `metric.py`（`THRESHOLDS = np.arange(0.40, 0.76, 0.05)`）和 CP3 的 `train_baseline.py` 裡才有。

### Q4｜`train_det.py` 為什麼關掉 `mosaic`、`degrees`、`hsv`？Windows 為什麼要包 `if __name__ == "__main__":`？
- **對應檔案**：`CP2_yolo_convnext/train_det.py`｜**主答**：洪偉城
- **回答**：
  > 先講增強。`mosaic` 會把四張胸部 X 光切開拼在一起，左右肺、縱膈腔和肋骨的相對位置就亂掉了。X 光是固定體位的灰階片，旋轉（`degrees=0`）和色彩變換（`hsv_h=0, hsv_s=0`）幫不上忙，反而會干擾方向和對比，所以只留左右翻轉 `fliplr=0.5`。
  >
  > 再講 Windows。Windows 的多進程是 `spawn`，不像 Linux 用 `fork`，子進程啟動時會重新 import 主程式。沒有包 `if __name__ == "__main__":` 的話，子進程一 import 又會跑到 `train()`，又想開新的 DataLoader worker，Python 會直接丟 `RuntimeError`，訓練根本跑不起來。

### Q5｜`train_cls.py` 的水平翻轉 TTA 怎麼寫？推論時怎麼確保 BatchNorm/Dropout 與顯存安全？
- **對應檔案**：`CP2_yolo_convnext/train_cls.py`｜**主答**：洪偉城
- **回答**：
  > `predict(model, loader)` 上面加了 `@torch.no_grad()`，不建計算圖，省顯存，也不會不小心更新到梯度。函式一開始先 `model.eval()`，BatchNorm 改用 running stats，Dropout 也關掉。然後在 `with torch.autocast("cuda"):` 裡，原圖 `x` 和水平翻轉的 `x.flip(3)` 各算一次 `softmax(1)`，加起來除以 2，再轉回 CPU。

### Q6｜`ensemble.py` 的 WBF 參數（`iou_thr=0.4`, `skip_box_thr=0.01`）與 `.pkl` 快取設計的用意是什麼？
- **對應檔案**：`CP2_yolo_convnext/ensemble.py`｜**主答**：洪偉城
- **回答**：
  > 傳統 NMS 遇到重疊的框會直接丟掉分數低的。WBF 不丟，IoU 大於 `0.4` 的框會按信心加權平均，合成一個位置比較準的框。`skip_box_thr=0.01` 先把分數極低的雜訊清掉，但還留夠多的候選框，給後面的 `conf` 門檻去調。`.pkl` 快取是因為調 `t_cls`、`conf`、`shrink` 的時候不想每次都重跑 10 個模型，先把 5 折偵測和分類的結果存起來，後處理跑一次只要 3 秒。

### Q7｜`train_baseline.py` 為什麼改用 `torchvision.transforms.v2` 與 `SanitizeBoundingBoxes(min_size=4)`？沒加會怎樣？
- **對應檔案**：`CP3_fasterrcnn/code/train_baseline.py`｜**主答**：呂昊宸
- **回答**：
  > 舊版的 `transforms` 只會處理影像，平移或縮放時框沒有跟著更新，位置就對不上了。換成 `transforms.v2`，把框包成 `tv_tensors.BoundingBoxes`，圖和框就會做一模一樣的幾何變換。最後串 `T.SanitizeBoundingBoxes(min_size=4)`，是因為隨機平移或縮小之後，有些框會被推出畫面、或寬高小於 4 像素。寬高變 0 的框，torchvision 的 Faster R-CNN 在訓練時會直接報錯；很小的框則會讓 box regression 裡取 log 的那一項很不穩，容易出現 Loss NaN。

### Q8｜`flip_preds.py` 水平翻轉推論後座標怎麼還原？為什麼 `x1'` 是用 `W - x2` 而不是 `W - x1`？
- **對應檔案**：`CP3_fasterrcnn/code/flip_preds.py` / `pp3.py`｜**主答**：呂昊宸
- **回答**：
  > 圖沿著中間的垂直線左右翻過來之後，原本框的右邊界 `x2` 會變成新的左邊界，左邊界 `x1` 會變成右邊界。所以換回來的時候左右要對調：`x1' = W - x2`、`x2' = W - x1`，`y1, y2` 不變，這樣才能維持 `x1' < x2'`，也跟原圖對得上。換回來之後存成 `.pkl`，讓 `pp3.py` 跟原圖的預測一起做 4 份加權座標融合。

### Q9｜`mergeW.py` 的 Rank-Mapping 怎麼對齊兩邊分數？`IoU > 0.3` 與 `taken` 集合的作用是什麼？
- **對應檔案**：`CP3_fasterrcnn/code/mergeW.py`｜**主答**：呂昊宸
- **回答**：
  > 兩套架構的分數分佈差很多，FRCNN 大多在 `0.5` 到 `0.9`，YOLO 經過 WBF 只有 `0.03` 到 `0.6`，不能直接平均。第一步 Rank-Mapping：把 FRCNN 所有框的分數從高到低排，當作參考分佈 `ours`；再照 YOLO 框分數的名次 `order`，依序填入 `ours[:len(wall)]`，兩邊就在同一個尺度上了。第二步算 `box_iou` 矩陣，`iou[j, i] > 0.3` 而且那個框還沒被配過（`i not in taken`），就歸成同一個病灶。`taken` 的作用是確保一對一，同一個框不會被疊兩次。第三步同一組的分數相加、座標按分數加權平均，只留分數 `>= 0.45` 的前 2 框。兩邊都畫到的框分數會疊上去，只有一邊畫到的大概只剩一半分數，通常過不了門檻。

### Q10｜`demo_app.py` 為什麼拉門檻完全不會卡頓？多執行緒推論與沒有 CP1 CSV 時怎麼處理？
- **對應檔案**：`demo_app.py`｜**主答**：楊程宇
- **回答**：
  > `demo_app.py` 用的是 Python 內建的 `ThreadingHTTPServer`，沒有用任何網頁框架。分頁 ① 和 ② 的資料在啟動時就載好了：fold 0 的 5,337 張驗證集，加上三個階段的測試集提交結果，候選框一次用 JSON 傳給瀏覽器。之後拉 `t_cls`、`conf`、`shrink`，還有重算 8-IoU 的 mAP，都是前端自己算，所以不會卡。分頁 ③ 的 GPU 推論用全域的 `MODEL_LOCK` 鎖住 `ensure_models_loaded()` 和推論，避免好幾個請求同時用 CUDA 出錯。如果根目錄和 `submissions/` 都沒有 `cp1_submission.csv`，程式會自動改讀 `submissions/submission_yolo_cls_s0.95.csv`（0.12748）當 Stage 1 對照。

---

## 五、組員 Q&A 程式碼認領速查表（對應簡報第 8 頁）

| 組員 | 貢獻比例 | 負責核心檔案（助教指定提問對應） |
|---|---|---|
| **洪偉城**（組長） | 30% | `CP2_yolo_convnext/{prep.py, train_det.py, train_cls.py, ensemble.py}` |
| **呂昊宸** | 28% | `CP3_fasterrcnn/code/{train_baseline.py, flip_preds.py, pp3.py, mergeW.py}` |
| **楊程宇** | 22% | `CP1_baseline/{train.py, rsna_metrics.py, app.py}`、`demo_app.py` |
| **林政維** | 20% | EDA 統計、病人層級切分驗證、冠軍解法與報告架構 |
