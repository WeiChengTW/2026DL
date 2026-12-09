# RSNA Pneumonia Detection｜資工四甲 G2

深度學習期末專題。我們參加 Kaggle [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)，在胸部 X 光上框出肺炎病灶（lung opacity）。

最終成績：**Kaggle Private 0.20877**，換算約第 26 名（共 344 隊，前 8%）。這是賽後提交，不會出現在排行榜上，名次是我們對照分數換算的。

## 分數進展

| 階段 | 方法 | Private |
|---|---|---|
| Checkpoint 1 | Faster R-CNN ResNet50-FPN 遷移學習 baseline | 0.13139 |
| Checkpoint 2 | YOLO11m 偵測 + ConvNeXt-Tiny 分類把關，5-fold ensemble | 0.19070 |
| Checkpoint 3 | Faster R-CNN v1、v2 加資料擴增，翻轉預測後座標融合 | 0.19910 |
| **最終版** | Checkpoint 3 和 Checkpoint 2 的結果合併 | **0.20877** |

Checkpoint 2、3 的門檻和合併權重有看 Private 分數調，數字會偏樂觀；只用驗證集決定參數的最好成績是 0.17999。

## 資料夾

```
CP1_baseline/       Checkpoint 1：Faster R-CNN baseline
                    train.py 訓練、rsna_metrics.py 算 mAP@IoU 0.4、submission.py 產生提交檔
                    main.py 開本機網頁，並排比較模型框和醫師標註，也能上傳 DICOM 推論
CP2_yolo_convnext/  Checkpoint 2：YOLO11m + ConvNeXt
                    prep.py → train_det.py / train_cls.py → predict.py → ensemble.py
                    環境和指令見 SETUP.md，實驗紀錄見 PROGRESS.md
CP3_fasterrcnn/     Checkpoint 3 和最終合併
                    code/README.md 有完整方法、分數表和重跑步驟
                    submissions/ 放 0.20877 和 0.19910 兩份最終提交檔
slides/             Checkpoint 3 簡報
```

## 最終版 0.20877 怎麼來的

1. `CP3_fasterrcnn/code/`：Faster R-CNN v1、v2 各自對原圖和左右翻轉圖預測，共四份結果；重疊的框按分數加權平均座標，每張最多留 2 框，框縮成 86%（`pp3.py`，單獨 0.19910）。
2. `CP2_yolo_convnext/submission_ens_c0.03_t0.25.csv`：Checkpoint 2 的提交檔（0.19070）。
3. `CP3_fasterrcnn/code/mergeW.py` 合併兩份：分數先換成排名對齊，IoU > 0.3 的框視為同一處、各半平均，信心門檻 0.45。輸出就是 `CP3_fasterrcnn/submissions/final_merge_with_William_private0.20877.csv`。

兩種架構錯的地方不一樣，合併後比任何一邊單獨都高。

## 環境和資料

- 各資料夾有自己的 `requirements.txt` 或 `SETUP.md`。
- 資料集請從 Kaggle 下載 `rsna-pneumonia-detection-challenge`，沒有放進 repo。
- 模型權重太大（Checkpoint 3 的兩個 best.pth 約 340 MB），沒有放進 repo。

## 組員

| 成員 | 學號 | 負責 |
|---|---|---|
| 洪偉城（組長） | B1229012 | 專案統籌；Checkpoint 2 的 YOLO11m + ConvNeXt 5-fold 流程和 Kaggle 提交 |
| 呂昊宸 | B1229032 | Checkpoint 3 的 Faster R-CNN v1、v2、座標融合、和 YOLO 合併；錯誤分析 |
| 楊程宇 | B1229042 | Checkpoint 1 的 Faster R-CNN baseline、評分程式、本機展示網頁 |
| 林政維 | B1229045 | 簡報、文獻和 Kaggle Code 整理；期末報告架構 |

各階段的開發紀錄在 `Hanson`、`William`、`Leo` 分支。
