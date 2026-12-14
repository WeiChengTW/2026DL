"""RSNA Pneumonia Detection — 升級版現場 Demo 網頁（三階段對照 + 放射科檢視器 + 即時推論）

啟動方式：
    .venv\\Scripts\\python.exe demo_app.py
瀏覽器開啟：
    http://127.0.0.1:7860

支援選配 CP1 提交檔：
    若將楊程宇的 CP1 submission.csv 放到專案根目錄或 `submissions/` 命名為 `cp1_submission.csv`
    （或 `CP1_baseline/submission.csv`），程式會自動載入為 Stage 1 (0.13139)；
    否則自動使用本機現有的單模型無縮框基準 `submissions/submission_yolo_cls_s0.95.csv` (0.12748) 作為 Stage 1 對照。
"""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import random
import threading
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parent
DATA_PNG = ROOT / "data" / "png512"
DATA_RSNA = ROOT / "data" / "rsna"
RUNS_DIR = ROOT / "runs"
ZIP_PATH = ROOT / "G2_code.zip"

CLASSES = ["Lung Opacity", "No Lung Opacity / Not Normal", "Normal"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

STATE: dict = {}
META_CACHE: dict[str, dict] = {}
MODEL_LOCK = threading.Lock()
MODELS: dict = {"loaded": False, "device": None, "det": None, "cls": None}


def parse_pred_string(s: str) -> list[list[float]]:
    if not isinstance(s, str) or not s.strip():
        return []
    parts = s.strip().split()
    out = []
    for i in range(0, len(parts) - 4, 5):
        out.append([float(parts[i]), float(parts[i + 1]), float(parts[i + 2]),
                    float(parts[i + 3]), float(parts[i + 4])])
    return out


def load_submission_csv(source, is_zip_member: bool = False) -> dict[str, list[list[float]]]:
    if is_zip_member:
        if not ZIP_PATH.is_file():
            return {}
        with zipfile.ZipFile(ZIP_PATH) as zf:
            if source not in zf.namelist():
                return {}
            df = pd.read_csv(io.BytesIO(zf.read(source))).fillna("")
    else:
        p = Path(source)
        if not p.is_file():
            return {}
        df = pd.read_csv(p).fillna("")
    return {str(pid): parse_pred_string(ps) for pid, ps in zip(df["patientId"], df["PredictionString"])}


def read_dicom_meta(pid: str, split: str) -> dict:
    key = f"{split}:{pid}"
    if key in META_CACHE:
        return META_CACHE[key]
    folder = "stage_2_train_images" if split == "train" else "stage_2_test_images"
    dcm_path = DATA_RSNA / folder / f"{pid}.dcm"
    meta = {"view": "—", "sex": "—", "age": "—"}
    if dcm_path.is_file():
        try:
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            meta["view"] = str(getattr(ds, "ViewPosition", "—") or "—")
            meta["sex"] = str(getattr(ds, "PatientSex", "—") or "—")
            age = str(getattr(ds, "PatientAge", "—") or "—")
            meta["age"] = f"{age} 歲" if age.isdigit() else age
        except Exception:
            pass
    META_CACHE[key] = meta
    return meta


def load_all_data():
    print("[Demo] Loading validation & 3-stage test caches...", flush=True)

    # 1. Validation (fold 0, 5,337 images)
    folds_df = pd.read_csv(DATA_PNG / "folds.csv")
    val_df = folds_df[folds_df["fold"] == 0].copy()

    labels_df = pd.read_csv(DATA_RSNA / "stage_2_train_labels.csv")
    gt_boxes: dict[str, list[list[float]]] = {}
    for r in labels_df[labels_df["Target"] == 1].itertuples():
        gt_boxes.setdefault(r.patientId, []).append([float(r.x), float(r.y), float(r.width), float(r.height)])

    val_probs_df = pd.read_csv(RUNS_DIR / "cls_f0" / "val_probs.csv")
    val_probs = dict(zip(val_probs_df["patientId"], val_probs_df["p_opacity"].astype(float)))

    with open(RUNS_DIR / "det_f0_yolo11m" / "val_f0_preds_iou0.2.pkl", "rb") as f:
        raw_val_preds = pickle.load(f)

    val_items = []
    val_by_id = {}
    for r in val_df.itertuples():
        pid = r.patientId
        p_op = float(val_probs.get(pid, 0.0))
        preds = [[float(c), float(x), float(y), float(w), float(h)] for c, x, y, w, h in raw_val_preds.get(pid, [])]
        preds.sort(key=lambda b: -b[0])
        gts = gt_boxes.get(pid, [])
        top_conf = preds[0][0] if preds else 0.0
        item = {
            "id": pid,
            "cls": r.cls,
            "target": int(r.Target),
            "p_opacity": round(p_op, 4),
            "gt": gts,
            "preds": preds[:8],
            "top_conf": round(top_conf, 4),
            "n_gt": len(gts),
        }
        val_items.append(item)
        val_by_id[pid] = item

    not_normal_traps = sorted(
        [x for x in val_items if x["cls"] == "No Lung Opacity / Not Normal" and 0.15 <= x["p_opacity"] <= 0.65 and x["top_conf"] >= 0.08],
        key=lambda x: -x["p_opacity"]
    )
    pos_two_box = sorted(
        [x for x in val_items if x["target"] == 1 and x["n_gt"] == 2 and x["p_opacity"] >= 0.65 and len(x["preds"]) >= 2],
        key=lambda x: -x["top_conf"]
    )
    pos_borderline = sorted(
        [x for x in val_items if x["target"] == 1 and 0.18 <= x["p_opacity"] <= 0.42 and x["top_conf"] >= 0.04],
        key=lambda x: x["p_opacity"]
    )
    normal_clean = sorted(
        [x for x in val_items if x["cls"] == "Normal" and x["p_opacity"] < 0.08],
        key=lambda x: -x["top_conf"]
    )

    # 2. Test set 3-stage comparison
    # Stage 1: Prefer user's CP1 submission if placed; else use local fold-0 baseline (0.12748)
    cp1_candidates = [
        (ROOT / "cp1_submission.csv", "Stage 1｜CP1 Baseline (0.13139)"),
        (ROOT / "submissions" / "cp1_submission.csv", "Stage 1｜CP1 Baseline (0.13139)"),
        (ROOT / "CP1_baseline" / "submission.csv", "Stage 1｜CP1 Baseline (0.13139)"),
        (ROOT / "submissions" / "submission_yolo_cls_s0.95.csv", "Stage 1｜單模型基準 (0.12748)"),
        (ROOT / "submission_yolo_cls_s0.95.csv", "Stage 1｜單模型基準 (0.12748)"),
    ]
    sub_s1, s1_label = {}, "Stage 1｜單模型基準"
    for p, lbl in cp1_candidates:
        if p.is_file():
            sub_s1 = load_submission_csv(p, is_zip_member=False)
            s1_label = lbl
            break

    cp2_path = ROOT / "submissions" / "submission_ens_c0.03_t0.25.csv"
    if not cp2_path.is_file():
        cp2_path = ROOT / "submission_ens_c0.03_t0.25.csv"
    sub_cp2 = load_submission_csv(cp2_path, is_zip_member=False)
    sub_cp3_frcnn = load_submission_csv("G2_code/CP3_fasterrcnn/submissions/leo_only_fasterrcnn_private0.19910.csv", is_zip_member=True)
    sub_final = load_submission_csv("G2_code/CP3_fasterrcnn/submissions/final_merge_with_William_private0.20877.csv", is_zip_member=True)

    cls_test_dfs = []
    for k in range(5):
        p = RUNS_DIR / f"cls_f{k}" / "test_probs.csv"
        if p.is_file():
            cls_test_dfs.append(pd.read_csv(p).set_index("patientId")["p_opacity"])
    test_probs = pd.concat(cls_test_dfs, axis=1).mean(axis=1).to_dict() if cls_test_dfs else {}

    test_ids = sorted(set(sub_final.keys()) | set(sub_cp2.keys()) | set(sub_cp3_frcnn.keys()) | set(sub_s1.keys()))
    test_items = []
    test_by_id = {}
    for pid in test_ids:
        b_s1 = sub_s1.get(pid, [])
        b_cp2 = sub_cp2.get(pid, [])
        b_frcnn = sub_cp3_frcnn.get(pid, [])
        b_final = sub_final.get(pid, [])
        # Evolution case: Stage 1 missed or differs from Stage 2/3, and Final has boxes
        evolved = (len(b_s1) == 0 and len(b_final) > 0) or (len(b_s1) != len(b_final) and len(b_final) > 0)
        complementary = (len(b_cp2) > 0) != (len(b_frcnn) > 0) and len(b_final) > 0
        both_agree = len(b_cp2) > 0 and len(b_frcnn) > 0 and len(b_final) > 0
        it = {
            "id": pid,
            "p_opacity": round(float(test_probs.get(pid, 0.0)), 4),
            "stage1": b_s1,
            "cp2": b_cp2,
            "cp3_frcnn": b_frcnn,
            "final": b_final,
            "evolved": evolved,
            "complementary": complementary,
            "both_agree": both_agree,
            "has_any": bool(b_s1 or b_cp2 or b_frcnn or b_final),
        }
        test_items.append(it)
        test_by_id[pid] = it

    STATE["val_items"] = val_items
    STATE["val_by_id"] = val_by_id
    STATE["presets"] = {
        "not_normal_trap": [x["id"] for x in not_normal_traps[:60]],
        "pos_two_box": [x["id"] for x in pos_two_box[:60]],
        "pos_borderline": [x["id"] for x in pos_borderline[:60]],
        "normal_clean": [x["id"] for x in normal_clean[:60]],
        "all_val": [x["id"] for x in val_items],
    }
    STATE["test_items"] = test_items
    STATE["test_by_id"] = test_by_id
    STATE["s1_label"] = s1_label
    STATE["summary"] = {
        "val_count": len(val_items),
        "test_count": len(test_items),
        "s1_label": s1_label,
        "test_s1_pos": sum(1 for x in test_items if x["stage1"]),
        "test_cp2_pos": sum(1 for x in test_items if x["cp2"]),
        "test_frcnn_pos": sum(1 for x in test_items if x["cp3_frcnn"]),
        "test_final_pos": sum(1 for x in test_items if x["final"]),
        "test_evolved": sum(1 for x in test_items if x["evolved"]),
        "test_complementary": sum(1 for x in test_items if x["complementary"]),
    }
    print(f"[Demo] Ready! Val={len(val_items)}, Test={len(test_items)}, S1='{s1_label}'", flush=True)


def ensure_models_loaded():
    if MODELS["loaded"]:
        return
    with MODEL_LOCK:
        if MODELS["loaded"]:
            return
        import torch
        import torch.nn as nn
        from torchvision.models import convnext_tiny
        from ultralytics import YOLO

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        det = YOLO(str(RUNS_DIR / "det_f0_yolo11m" / "weights" / "best.pt"))
        cls_model = convnext_tiny(weights=None)
        cls_model.classifier[2] = nn.Linear(cls_model.classifier[2].in_features, len(CLASSES))
        cls_model.load_state_dict(torch.load(RUNS_DIR / "cls_f0" / "best.pt", map_location=device, weights_only=True))
        cls_model.to(device).eval()

        MODELS.update({"device": device, "det": det, "cls": cls_model, "loaded": True})


def decode_uploaded_image(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, int, int, dict]:
    fname = (filename or "").lower()
    is_dcm = fname.endswith(".dcm") or (len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM")
    meta = {"view": "—", "sex": "—", "age": "—"}
    if is_dcm:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes))
        meta["view"] = str(getattr(ds, "ViewPosition", "—") or "—")
        meta["sex"] = str(getattr(ds, "PatientSex", "—") or "—")
        age = str(getattr(ds, "PatientAge", "—") or "—")
        meta["age"] = f"{age} 歲" if age.isdigit() else age
        arr = ds.pixel_array
        if arr.ndim == 3:
            arr = arr[0]
        arr = arr.astype(np.float32)
        if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            arr = arr.max() - arr
        lo, hi = float(arr.min()), float(arr.max())
        arr = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8) if hi > lo else np.zeros_like(arr, dtype=np.uint8)
        orig_h, orig_w = arr.shape[:2]
        img512 = cv2.resize(CLAHE.apply(arr), (512, 512), interpolation=cv2.INTER_AREA)
    else:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("無法解碼上傳影像（請上傳 .dcm / .png / .jpg）")
        orig_h, orig_w = gray.shape[:2]
        img512 = cv2.resize(CLAHE.apply(gray), (512, 512), interpolation=cv2.INTER_AREA)
    return img512, orig_w, orig_h, meta


def run_live_inference(raw_bytes: bytes, filename: str) -> dict:
    import torch

    ensure_models_loaded()
    img512, orig_w, orig_h, meta = decode_uploaded_image(raw_bytes, filename)
    device = MODELS["device"]

    x = torch.from_numpy(img512).float().div(255.0).unsqueeze(0).expand(3, -1, -1).clone()
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0).to(device)

    with MODEL_LOCK, torch.no_grad():
        if device.type == "cuda":
            with torch.autocast("cuda"):
                p = (MODELS["cls"](x).softmax(1) + MODELS["cls"](x.flip(3)).softmax(1)) / 2
        else:
            p = (MODELS["cls"](x).softmax(1) + MODELS["cls"](x.flip(3)).softmax(1)) / 2
        probs = p[0].float().cpu().tolist()

        bgr = cv2.cvtColor(img512, cv2.COLOR_GRAY2BGR)
        res = MODELS["det"].predict(bgr, imgsz=512, conf=0.01, iou=0.2, verbose=False)[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            scale = 1024.0 / 512.0
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                boxes.append([float(c), float(x1 * scale), float(y1 * scale),
                              float((x2 - x1) * scale), float((y2 - y1) * scale)])
        boxes.sort(key=lambda b: -b[0])

    ok, png_buf = cv2.imencode(".png", img512)
    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii") if ok else ""

    return {
        "filename": filename,
        "orig_size": f"{orig_w}×{orig_h}",
        "meta": meta,
        "device": str(device),
        "probs": {
            "Lung Opacity": round(probs[0], 4),
            "Not Normal": round(probs[1], 4),
            "Normal": round(probs[2], 4),
        },
        "p_opacity": round(probs[0], 4),
        "preds": boxes[:10],
        "image_b64": f"data:image/png;base64,{b64}",
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RSNA Pneumonia Detection — G2 三階段互動 Demo</title>
<style>
  :root {
    --navy: #0D2538; --navy2: #16384F; --teal: #0E7A6E; --teal-l: #9FD8D0;
    --coral: #C84B28; --blue: #2563EB; --amber: #D97706;
    --bg: #F3F6F9; --card: #FFFFFF; --text: #1E293B; --muted: #5B6B7C; --border: #D4DFE6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Microsoft JhengHei", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header {
    background: var(--navy); color: #fff; padding: 12px 22px;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  }
  header h1 { margin: 0; font-size: 19px; }
  header .sub { font-size: 12px; color: var(--teal-l); margin-top: 2px; }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--navy2); color: #cbd5e1; border: 1px solid #2a526e;
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 700; font-size: 13px;
  }
  .tab-btn.active { background: var(--coral); color: #fff; border-color: var(--coral); }
  .tab-btn:hover:not(.active) { background: #1f4b68; color: #fff; }

  /* Global Radiology Viewer Toolbar */
  .viewer-bar {
    background: #102a3f; color: #e2e8f0; padding: 8px 22px;
    display: flex; align-items: center; gap: 16px; flex-wrap: wrap; font-size: 12.5px;
    border-bottom: 1px solid #1e425e;
  }
  .viewer-bar label { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
  .viewer-bar input[type=range] { width: 95px; accent-color: var(--teal-l); }
  .viewer-bar .vbtn {
    background: #1d435f; color: #fff; border: 1px solid #336285;
    padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 700;
  }
  .viewer-bar .vbtn.on { background: var(--teal); border-color: var(--teal-l); }
  .kbd-hint { margin-left: auto; font-size: 11.5px; color: #94a3b8; }

  main { max-width: 1420px; margin: 16px auto; padding: 0 18px 30px; }
  .panel { display: none; }
  .panel.active { display: block; }

  .grid { display: grid; grid-template-columns: 560px 1fr; gap: 18px; align-items: start; }
  @media (max-width: 1080px) { .grid { grid-template-columns: 1fr; } }

  .tri-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }
  @media (max-width: 980px) { .tri-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; box-shadow: 0 2px 8px rgba(13,37,56,.05);
  }
  .card h2 {
    margin: 0 0 10px; font-size: 15.5px; color: var(--navy);
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }

  .canvas-wrap {
    position: relative; width: 100%; aspect-ratio: 1;
    background: #0a141d; border-radius: 10px; overflow: hidden; margin: 0 auto;
  }
  .canvas-inner {
    position: relative; width: 100%; height: 100%; transform-origin: center center; transition: transform .12s;
  }
  .canvas-inner img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .canvas-inner svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }

  .meta-strip {
    display: flex; gap: 12px; flex-wrap: wrap; justify-content: center;
    background: #f1f5f9; border-radius: 8px; padding: 6px 10px; margin-top: 8px;
    font-size: 12px; color: var(--navy); font-weight: 600;
  }
  .meta-strip span b { color: var(--teal); }

  .slice-nav {
    display: flex; align-items: center; gap: 10px; margin-top: 10px;
    background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
  }
  .slice-nav input[type=range] { flex: 1; accent-color: var(--coral); cursor: pointer; }

  .legend { display: flex; gap: 14px; flex-wrap: wrap; justify-content: center; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .legend span { display: inline-flex; align-items: center; gap: 5px; font-weight: 600; }
  .dot { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }

  .controls { display: flex; flex-direction: column; gap: 12px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .btn {
    background: #eef3f6; color: var(--navy); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 8px; cursor: pointer; font-weight: 700; font-size: 12.5px;
  }
  .btn:hover { background: #dce7ee; }
  .btn.primary { background: var(--teal); color: #fff; border-color: var(--teal); }
  .btn.coral { background: var(--coral); color: #fff; border-color: var(--coral); }
  .btn.navy { background: var(--navy); color: #fff; border-color: var(--navy); }
  input[type=text].search-id {
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px;
    font-family: Consolas, monospace; font-size: 12px; width: 220px;
  }

  .slider-box { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }
  .slider-row { margin-bottom: 8px; }
  .slider-row:last-child { margin-bottom: 0; }
  .slider-lbl { display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 700; color: var(--navy); margin-bottom: 3px; }
  .slider-lbl .val { color: var(--coral); font-family: Consolas, monospace; font-size: 13.5px; }
  .slider-box input[type=range] { width: 100%; accent-color: var(--teal); cursor: pointer; }

  .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .kpi { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 9px 10px; text-align: center; }
  .kpi .num { font-size: 24px; font-weight: 800; font-family: Consolas, monospace; color: var(--navy); }
  .kpi .lbl { font-size: 11px; color: var(--muted); font-weight: 600; margin-top: 2px; }
  .kpi.good { background: #e6f4f2; border-color: var(--teal); }
  .kpi.good .num { color: var(--teal); }
  .kpi.bad { background: #fdf1ed; border-color: var(--coral); }
  .kpi.bad .num { color: var(--coral); }

  .badge { display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 700; }
  .b-pos { background: #fdf1ed; color: var(--coral); border: 1px solid #f0b8a8; }
  .b-nn  { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .b-nor { background: #e6f4f2; color: var(--teal); border: 1px solid #9fd8d0; }

  .box-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }
  .box-table th { background: var(--navy); color: #fff; text-align: left; padding: 5px 8px; }
  .box-table td { padding: 5px 8px; border-bottom: 1px solid #e2e8f0; font-family: Consolas, monospace; }

  .chk-row { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; font-size: 12.5px; font-weight: 700; }
  .chk-row label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }

  .prob-bar-wrap { margin-bottom: 8px; }
  .prob-bar-hdr { display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 700; margin-bottom: 3px; }
  .prob-track { height: 10px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }
  .prob-fill { height: 100%; border-radius: 99px; transition: width .25s; }

  .dropzone {
    border: 2px dashed var(--teal); border-radius: 10px; padding: 18px; text-align: center;
    background: #f0f9f8; cursor: pointer;
  }
  .dropzone:hover { background: #e0f2ef; }
</style>
</head>
<body>
<header>
  <div>
    <h1>RSNA Pneumonia Detection — 資工四甲 G2 三階段互動 Demo</h1>
    <div class="sub">Stage 1 基準 (0.131) → Stage 2 5-fold YOLO+ConvNeXt (0.19070) → Stage 3 Faster R-CNN 融合＋跨架構合併 (0.20877，第 26 / 344 名)</div>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('stages', this)">① 三階段模型並排比較（換切片）</button>
    <button class="tab-btn" onclick="switchTab('val', this)">② 驗證集調參與官方 mAP</button>
    <button class="tab-btn" onclick="switchTab('live', this)">③ 單張 DICOM 即時推論</button>
  </div>
</header>

<!-- Global Radiology Image Controls -->
<div class="viewer-bar">
  <label>亮度 <input type="range" id="v-bright" min="50" max="180" value="100" oninput="applyViewerFX()"></label>
  <label>對比 <input type="range" id="v-contrast" min="50" max="220" value="100" oninput="applyViewerFX()"></label>
  <label>縮放 <input type="range" id="v-zoom" min="100" max="220" value="100" oninput="applyViewerFX()"></label>
  <button class="vbtn" id="btn-invert" onclick="toggleInvert()">灰階反相 (Invert)</button>
  <button class="vbtn on" id="btn-labels" onclick="toggleLabels()">顯示分數標籤</button>
  <button class="vbtn" onclick="resetViewerFX()">重設視角</button>
  <span class="kbd-hint">快捷鍵：鍵盤 ← / → 或滑鼠滾輪在影像上快速換切片</span>
</div>

<main>
<!-- ==================== TAB 1: 3-STAGE SIDE-BY-SIDE + OVERLAY ==================== -->
<section id="tab-stages" class="panel active">
  <!-- Top Control Bar -->
  <div class="card" style="margin-bottom:14px;">
    <div class="row" style="justify-content:space-between;">
      <div class="row">
        <button class="btn coral" onclick="loadTestFilter('evolved')">三階段演進案例</button>
        <button class="btn primary" onclick="loadTestFilter('complementary')">跨架構互補 (117)</button>
        <button class="btn" onclick="loadTestFilter('both_agree')">雙架構共識陽性</button>
        <button class="btn" onclick="loadTestFilter('all')">全部 3,000 張測試片</button>
      </div>
      <div class="row">
        <button class="btn navy" id="btn-mode-tri" onclick="setStageView('tri')">三階段並排 (Side-by-Side)</button>
        <button class="btn" id="btn-mode-ovl" onclick="setStageView('overlay')">單圖疊加檢視</button>
      </div>
    </div>

    <div class="slice-nav">
      <button class="btn" onclick="stepTest(-1)">◀ 上一張</button>
      <input type="range" id="sl-test-slice" min="0" max="100" value="0" oninput="jumpTest(parseInt(this.value))">
      <button class="btn" onclick="stepTest(1)">下一張 ▶</button>
      <button class="btn" onclick="randomTest()">🎲 隨機</button>
      <input type="text" class="search-id" id="test-search" placeholder="輸入 patientId 前幾碼跳轉..." onkeydown="if(event.key==='Enter') searchTestId()">
      <span id="test-idx-info" style="font-size:12.5px; font-weight:700; color:var(--navy); min-width:110px; text-align:right;"></span>
    </div>

    <div class="meta-strip" id="test-meta-strip">載入中...</div>
  </div>

  <!-- VIEW A: 3-Stage Side-by-Side -->
  <div id="view-tri" class="tri-grid">
    <div class="card">
      <h2><span id="hdr-s1">Stage 1｜單模型基準</span><span class="badge b-nn" id="cnt-s1">0 框</span></h2>
      <div class="canvas-wrap" onwheel="wheelStep(event, 'test')">
        <div class="canvas-inner"><img class="stage-img" alt="Stage 1"><svg id="svg-s1" viewBox="0 0 1024 1024"></svg></div>
      </div>
      <div class="legend"><span><i class="dot" style="border:3px dashed #D97706"></i> Stage 1 單模型無縮框</span></div>
    </div>

    <div class="card">
      <h2><span>Stage 2｜CP2 5-fold YOLO+Cls (0.19070)</span><span class="badge b-nor" id="cnt-s2">0 框</span></h2>
      <div class="canvas-wrap" onwheel="wheelStep(event, 'test')">
        <div class="canvas-inner"><img class="stage-img" alt="Stage 2"><svg id="svg-s2" viewBox="0 0 1024 1024"></svg></div>
      </div>
      <div class="legend"><span><i class="dot" style="border:3px dashed #14B8A6"></i> CP2 5-fold WBF + ConvNeXt</span></div>
    </div>

    <div class="card" style="border-color:var(--coral); border-width:1.5px;">
      <h2><span style="color:var(--coral)">Stage 3｜CP3 最終合併 (0.20877)</span><span class="badge b-pos" id="cnt-s3">0 框</span></h2>
      <div class="canvas-wrap" onwheel="wheelStep(event, 'test')">
        <div class="canvas-inner"><img class="stage-img" alt="Stage 3"><svg id="svg-s3" viewBox="0 0 1024 1024"></svg></div>
      </div>
      <div class="legend">
        <span><i class="dot" style="border:2.5px dashed #3B82F6"></i> CP3 Faster R-CNN (0.199)</span>
        <span><i class="dot" style="border:3.5px solid #EA580C"></i> 最終合併 (0.20877)</span>
      </div>
    </div>
  </div>

  <!-- VIEW B: Single Overlay Mode -->
  <div id="view-ovl" class="grid" style="display:none; margin-bottom:16px;">
    <div class="card">
      <h2><span>三階段單圖疊加對照</span><span id="test-tag" class="badge b-pos">跨架構互補</span></h2>
      <div class="canvas-wrap" onwheel="wheelStep(event, 'test')">
        <div class="canvas-inner"><img class="stage-img" alt="Overlay"><svg id="svg-ovl" viewBox="0 0 1024 1024"></svg></div>
      </div>
      <div class="legend">
        <span><i class="dot" style="border:3px dashed #D97706"></i> Stage 1</span>
        <span><i class="dot" style="border:3px dashed #14B8A6"></i> Stage 2 CP2</span>
        <span><i class="dot" style="border:3px dashed #3B82F6"></i> CP3 FRCNN</span>
        <span><i class="dot" style="border:3.5px solid #EA580C"></i> 最終合併</span>
      </div>
    </div>
    <div class="card">
      <h2>疊加圖層開關</h2>
      <div class="chk-row" style="margin-bottom:14px;">
        <label><input type="checkbox" id="chk-s1" checked onchange="renderTest()"> <span style="color:#D97706">Stage 1 基準</span></label>
        <label><input type="checkbox" id="chk-cp2" checked onchange="renderTest()"> <span style="color:#0E7A6E">Stage 2 CP2 (0.191)</span></label>
        <label><input type="checkbox" id="chk-frcnn" checked onchange="renderTest()"> <span style="color:#2563EB">CP3 FRCNN (0.199)</span></label>
        <label><input type="checkbox" id="chk-final" checked onchange="renderTest()"> <span style="color:#C84B28">最終合併 (0.209)</span></label>
      </div>
      <p style="font-size:12.5px; color:var(--muted); line-height:1.6;">
        可在同一張 X 光上自由勾選不同階段模型，直接觀察邊界框如何從單模型收斂到 4-way 座標融合與跨架構合併的精準位置。
      </p>
    </div>
  </div>

  <!-- Bottom Filter & Table -->
  <div class="card">
    <div style="display:grid; grid-template-columns: 360px 1fr; gap:18px; align-items:start;">
      <div class="slider-box">
        <div class="slider-row">
          <div class="slider-lbl"><span>Stage 3 最終合併門檻（正式提交為 0.45）</span><span class="val" id="lbl-test-thr">0.45</span></div>
          <input type="range" id="sl-test-thr" min="0.00" max="0.90" step="0.01" value="0.45" oninput="renderTest()">
        </div>
        <div style="font-size:11.5px; color:var(--muted); margin-top:6px;">
          拉高門檻可觀察只留高把握雙架構共識框；拉低可看邊緣候選框。
        </div>
      </div>
      <div>
        <table class="box-table" style="margin-top:0;">
          <thead><tr><th>模型階段</th><th>Score</th><th>x, y, w, h (1024px)</th></tr></thead>
          <tbody id="test-table-body"></tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<!-- ==================== TAB 2: VALIDATION ==================== -->
<section id="tab-val" class="panel">
  <div class="grid">
    <div class="card">
      <h2>
        <span>驗證集 X 光（Fold 0，共 5,337 張）</span>
        <span id="val-cls-badge" class="badge b-nn">載入中...</span>
      </h2>
      <div class="canvas-wrap" onwheel="wheelStep(event, 'val')">
        <div class="canvas-inner">
          <img id="val-img" alt="X-ray">
          <svg id="val-svg" viewBox="0 0 1024 1024"></svg>
        </div>
      </div>
      <div class="legend">
        <span><i class="dot" style="border:3px solid #EA580C; background:rgba(234,88,12,.15)"></i> 醫師標註 Ground Truth</span>
        <span><i class="dot" style="border:3px dashed #14B8A6; background:rgba(20,184,166,.12)"></i> CP2 模型預測框（過門檻＋縮框）</span>
      </div>
      <div class="meta-strip" id="val-meta-strip"></div>
    </div>

    <div class="controls">
      <div class="card">
        <h2>經典案例與換切片控制</h2>
        <div class="row" style="margin-bottom:8px;">
          <button class="btn coral" onclick="loadPreset('not_normal_trap')">Not Normal 誤框陷阱</button>
          <button class="btn primary" onclick="loadPreset('pos_two_box')">陽性雙框命中</button>
          <button class="btn" onclick="loadPreset('pos_borderline')">陽性邊緣漏框</button>
          <button class="btn" onclick="loadPreset('normal_clean')">正常片對照</button>
          <button class="btn" onclick="loadPreset('all_val')">全部 5,337 張</button>
        </div>
        <div class="slice-nav" style="margin-top:0;">
          <button class="btn" onclick="stepVal(-1)">◀ 上一張</button>
          <input type="range" id="sl-val-slice" min="0" max="59" value="0" oninput="jumpVal(parseInt(this.value))">
          <button class="btn" onclick="stepVal(1)">下一張 ▶</button>
          <button class="btn" onclick="randomVal()">🎲 隨機</button>
          <span id="val-idx-info" style="font-size:12px; font-weight:700; color:var(--navy); min-width:95px; text-align:right;"></span>
        </div>
      </div>

      <div class="card">
        <h2>即時官方評分（8 個 IoU 門檻 0.40–0.75 平均）</h2>
        <div class="kpi-row">
          <div class="kpi" id="kpi-score-box">
            <div class="num" id="val-score">—</div>
            <div class="lbl" id="val-score-lbl">本張官方 mAP</div>
          </div>
          <div class="kpi"><div class="num" id="val-prob">—</div><div class="lbl">ConvNeXt 陽性機率</div></div>
          <div class="kpi"><div class="num" id="val-box-cnt">—</div><div class="lbl">保留框數 / GT 框數</div></div>
        </div>
      </div>

      <div class="card">
        <h2>即時後處理拉桿（拉動立刻重算框與分數）</h2>
        <div class="slider-box">
          <div class="slider-row">
            <div class="slider-lbl"><span>ConvNeXt 分類把關門檻 (t_cls) — 低於此值不畫框</span><span class="val" id="lbl-tcls">0.25</span></div>
            <input type="range" id="sl-tcls" min="0" max="0.95" step="0.01" value="0.25" oninput="renderVal()">
          </div>
          <div class="slider-row">
            <div class="slider-lbl"><span>YOLO 框信心門檻 (conf)</span><span class="val" id="lbl-conf">0.03</span></div>
            <input type="range" id="sl-conf" min="0.01" max="0.80" step="0.01" value="0.03" oninput="renderVal()">
          </div>
          <div class="slider-row">
            <div class="slider-lbl"><span>縮框倍率 (shrink) — 往中心縮放（CP2 用 0.80）</span><span class="val" id="lbl-shrink">0.80</span></div>
            <input type="range" id="sl-shrink" min="0.60" max="1.00" step="0.02" value="0.80" oninput="renderVal()">
          </div>
        </div>
        <div class="row" style="margin-top:8px;">
          <button class="btn" onclick="setValParams(0.25, 0.03, 0.80)">CP2 最佳 (0.25/0.03/0.80)</button>
          <button class="btn" onclick="setValParams(0.05, 0.03, 1.00)">刻意放寬（示範誤框變 0 分）</button>
          <button class="btn" onclick="setValParams(0.75, 0.25, 1.00)">過嚴門檻（示範陽性漏框）</button>
        </div>
      </div>

      <div class="card">
        <h2>本張預測框明細（1024 座標尺度）</h2>
        <table class="box-table">
          <thead><tr><th>狀態</th><th>Conf</th><th>x, y, w, h</th><th>最佳 GT IoU</th></tr></thead>
          <tbody id="val-table-body"></tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<!-- ==================== TAB 3: LIVE INFERENCE ==================== -->
<section id="tab-live" class="panel">
  <div class="grid">
    <div class="card">
      <h2>
        <span>單張即時推論結果（ConvNeXt-Tiny + YOLO11m）</span>
        <span id="live-device" class="badge b-nor">待推論</span>
      </h2>
      <div class="canvas-wrap">
        <div class="canvas-inner">
          <img id="live-img" alt="Upload X-ray">
          <svg id="live-svg" viewBox="0 0 1024 1024"></svg>
        </div>
      </div>
      <div class="meta-strip" id="live-meta">請上傳檔案或點右側按鈕現場抽測試集 DICOM 推論</div>
    </div>

    <div class="controls">
      <div class="card">
        <h2>上傳胸腔 X 光（.dcm / .png / .jpg）</h2>
        <div class="dropzone" onclick="document.getElementById('file-input').click()">
          <div style="font-size:15px; font-weight:700; color:var(--navy); margin-bottom:4px;">點擊選擇 DICOM / PNG / JPG 影像</div>
          <div style="font-size:12px; color:var(--muted);">本機記憶體直接解碼 → CLAHE 增強 → model.eval() + torch.no_grad() 即時推論</div>
          <input type="file" id="file-input" accept=".dcm,.png,.jpg,.jpeg" style="display:none" onchange="uploadFile(this.files[0])">
        </div>
        <div class="row" style="margin-top:10px;">
          <button class="btn primary" onclick="runSampleDicom('pos')">⚡ 抽一張「高機率肺炎」DICOM 即時跑</button>
          <button class="btn" onclick="runSampleDicom('random')">🎲 隨機抽測試 DICOM 即時跑</button>
        </div>
        <div id="live-status" style="font-size:12.5px; color:var(--muted); margin-top:8px;"></div>
      </div>

      <div class="card">
        <h2>ConvNeXt-Tiny 三分類機率（含水平翻轉 TTA）</h2>
        <div class="prob-bar-wrap">
          <div class="prob-bar-hdr"><span>Lung Opacity（肺炎陽性）</span><span id="p-op">0.0%</span></div>
          <div class="prob-track"><div class="prob-fill" id="bar-op" style="width:0%; background:var(--coral)"></div></div>
        </div>
        <div class="prob-bar-wrap">
          <div class="prob-bar-hdr"><span>No Lung Opacity / Not Normal（其他異常）</span><span id="p-nn">0.0%</span></div>
          <div class="prob-track"><div class="prob-fill" id="bar-nn" style="width:0%; background:#D97706"></div></div>
        </div>
        <div class="prob-bar-wrap">
          <div class="prob-bar-hdr"><span>Normal（正常肺部）</span><span id="p-nor">0.0%</span></div>
          <div class="prob-track"><div class="prob-fill" id="bar-nor" style="width:0%; background:var(--teal)"></div></div>
        </div>
      </div>

      <div class="card">
        <h2>即時調整推論後處理參數</h2>
        <div class="slider-box">
          <div class="slider-row">
            <div class="slider-lbl"><span>分類把關門檻 (t_cls)</span><span class="val" id="lbl-ltcls">0.25</span></div>
            <input type="range" id="sl-ltcls" min="0" max="0.95" step="0.01" value="0.25" oninput="renderLive()">
          </div>
          <div class="slider-row">
            <div class="slider-lbl"><span>框信心門檻 (conf)</span><span class="val" id="lbl-lconf">0.03</span></div>
            <input type="range" id="sl-lconf" min="0.01" max="0.80" step="0.01" value="0.03" oninput="renderLive()">
          </div>
          <div class="slider-row">
            <div class="slider-lbl"><span>縮框倍率 (shrink)</span><span class="val" id="lbl-lshrink">0.80</span></div>
            <input type="range" id="sl-lshrink" min="0.60" max="1.00" step="0.02" value="0.80" oninput="renderLive()">
          </div>
        </div>
      </div>
    </div>
  </div>
</section>
</main>

<script>
const IOU_THRS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75];
let activeTab = 'stages';
let isInvert = false, showLabels = true;
let valList = [], valIdx = 0, curVal = null;
let testList = [], testIdx = 0, curTest = null;
let liveResult = null;

function switchTab(name, btn) {
  activeTab = name;
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'val' && !valList.length) loadPreset('not_normal_trap');
}

function setStageView(mode) {
  document.getElementById('view-tri').style.display = mode === 'tri' ? 'grid' : 'none';
  document.getElementById('view-ovl').style.display = mode === 'overlay' ? 'grid' : 'none';
  document.getElementById('btn-mode-tri').className = 'btn ' + (mode === 'tri' ? 'navy' : '');
  document.getElementById('btn-mode-ovl').className = 'btn ' + (mode === 'overlay' ? 'navy' : '');
}

// Radiology FX
function applyViewerFX() {
  const b = document.getElementById('v-bright').value;
  const c = document.getElementById('v-contrast').value;
  const z = document.getElementById('v-zoom').value / 100;
  const filt = `brightness(${b}%) contrast(${c}%) invert(${isInvert ? 1 : 0})`;
  document.querySelectorAll('.canvas-inner img').forEach(img => img.style.filter = filt);
  document.querySelectorAll('.canvas-inner').forEach(el => el.style.transform = `scale(${z})`);
}
function toggleInvert() {
  isInvert = !isInvert;
  document.getElementById('btn-invert').classList.toggle('on', isInvert);
  applyViewerFX();
}
function toggleLabels() {
  showLabels = !showLabels;
  document.getElementById('btn-labels').classList.toggle('on', showLabels);
  renderTest(); renderVal(); renderLive();
}
function resetViewerFX() {
  document.getElementById('v-bright').value = 100;
  document.getElementById('v-contrast').value = 100;
  document.getElementById('v-zoom').value = 100;
  isInvert = false;
  document.getElementById('btn-invert').classList.remove('on');
  applyViewerFX();
}

// Keyboard & Wheel slice navigation
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') { if (activeTab === 'stages') stepTest(1); else if (activeTab === 'val') stepVal(1); }
  if (e.key === 'ArrowLeft')  { if (activeTab === 'stages') stepTest(-1); else if (activeTab === 'val') stepVal(-1); }
});
let wheelCooldown = 0;
function wheelStep(e, which) {
  e.preventDefault();
  const now = Date.now();
  if (now - wheelCooldown < 120) return;
  wheelCooldown = now;
  const d = e.deltaY > 0 ? 1 : -1;
  if (which === 'test') stepTest(d); else stepVal(d);
}

function shrinkBox(b, factor) {
  const [c, x, y, w, h] = b;
  const nw = w * factor, nh = h * factor;
  return [c, x + (w - nw) / 2, y + (h - nh) / 2, nw, nh];
}
function boxIoU(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}
function rsnaImageScore(predBoxes, gtBoxes) {
  if (!gtBoxes.length && !predBoxes.length) return null;
  if (!gtBoxes.length || !predBoxes.length) return 0.0;
  let total = 0;
  for (const t of IOU_THRS) {
    const matched = new Set();
    let tp = 0, fp = 0;
    for (const p of predBoxes) {
      let bestI = -1, bestIoU = 0;
      for (let i = 0; i < gtBoxes.length; i++) {
        if (matched.has(i)) continue;
        const iou = boxIoU(p.slice(1), gtBoxes[i]);
        if (iou > bestIoU) { bestIoU = iou; bestI = i; }
      }
      if (bestI >= 0 && bestIoU > t) { matched.add(bestI); tp++; }
      else fp++;
    }
    total += tp / (tp + fp + (gtBoxes.length - matched.size));
  }
  return total / IOU_THRS.length;
}
function drawBoxSVG(svg, x, y, w, h, stroke, dash, label, fillAlpha=0.10) {
  const ns = "http://www.w3.org/2000/svg";
  const r = document.createElementNS(ns, "rect");
  r.setAttribute("x", x); r.setAttribute("y", y);
  r.setAttribute("width", w); r.setAttribute("height", h);
  r.setAttribute("fill", stroke); r.setAttribute("fill-opacity", fillAlpha);
  r.setAttribute("stroke", stroke); r.setAttribute("stroke-width", "6.5");
  if (dash) r.setAttribute("stroke-dasharray", dash);
  svg.appendChild(r);
  if (label && showLabels) {
    const bg = document.createElementNS(ns, "rect");
    const tw = label.length * 14 + 16;
    const ly = Math.max(4, y - 34);
    bg.setAttribute("x", x); bg.setAttribute("y", ly);
    bg.setAttribute("width", tw); bg.setAttribute("height", 30);
    bg.setAttribute("rx", 5); bg.setAttribute("fill", stroke);
    svg.appendChild(bg);
    const tx = document.createElementNS(ns, "text");
    tx.setAttribute("x", x + 8); tx.setAttribute("y", ly + 21);
    tx.setAttribute("fill", "#fff"); tx.setAttribute("font-size", "22");
    tx.setAttribute("font-weight", "bold"); tx.setAttribute("font-family", "Consolas, sans-serif");
    tx.textContent = label;
    svg.appendChild(tx);
  }
}

// ===== TAB 1: 3-STAGE TEST =====
async function loadTestFilter(mode) {
  const res = await fetch('/api/test_list?mode=' + mode);
  const data = await res.json();
  testList = data.ids;
  testIdx = 0;
  const sl = document.getElementById('sl-test-slice');
  sl.max = Math.max(0, testList.length - 1);
  sl.value = 0;
  if (data.s1_label) document.getElementById('hdr-s1').textContent = data.s1_label;
  if (testList.length) loadTestById(testList[0]);
}
function jumpTest(idx) {
  if (!testList.length) return;
  testIdx = Math.max(0, Math.min(testList.length - 1, idx));
  document.getElementById('sl-test-slice').value = testIdx;
  loadTestById(testList[testIdx]);
}
function stepTest(d) {
  if (!testList.length) return;
  jumpTest((testIdx + d + testList.length) % testList.length);
}
function randomTest() {
  if (!testList.length) return;
  jumpTest(Math.floor(Math.random() * testList.length));
}
function searchTestId() {
  const q = document.getElementById('test-search').value.trim().toLowerCase();
  if (!q) return;
  const i = testList.findIndex(id => id.toLowerCase().includes(q));
  if (i >= 0) jumpTest(i);
  else alert('在目前篩選清單中找不到相符的 patientId（可先切「全部 3,000 張測試片」再搜尋）');
}
async function loadTestById(pid) {
  const res = await fetch('/api/test_item?id=' + encodeURIComponent(pid));
  curTest = await res.json();
  const src = '/img/test/' + pid + '.png';
  document.querySelectorAll('.stage-img').forEach(img => img.src = src);
  document.getElementById('test-idx-info').textContent = `切片 ${testIdx + 1} / ${testList.length}`;
  const m = curTest.meta || {view:'—', sex:'—', age:'—'};
  document.getElementById('test-meta-strip').innerHTML =
    `<span>patientId: <b>${pid}</b></span>` +
    `<span>拍攝方向: <b>${m.view}</b></span>` +
    `<span>性別: <b>${m.sex}</b></span>` +
    `<span>年齡: <b>${m.age}</b></span>` +
    `<span>5-fold ConvNeXt 陽性機率: <b>${(curTest.p_opacity*100).toFixed(1)}%</b></span>`;
  const tag = document.getElementById('test-tag');
  if (curTest.complementary) { tag.textContent = '跨架構互補案例'; tag.className = 'badge b-pos'; }
  else if (curTest.both_agree) { tag.textContent = '雙架構共識陽性'; tag.className = 'badge b-nor'; }
  else { tag.textContent = '階段演進案例'; tag.className = 'badge b-nn'; }
  renderTest();
}
function renderTest() {
  if (!curTest) return;
  const thr = parseFloat(document.getElementById('sl-test-thr').value);
  document.getElementById('lbl-test-thr').textContent = thr.toFixed(2);
  const finalKept = curTest.final.filter(b => b[0] >= thr);

  // Side-by-side SVGs
  const s1 = document.getElementById('svg-s1'); s1.innerHTML = '';
  const s2 = document.getElementById('svg-s2'); s2.innerHTML = '';
  const s3 = document.getElementById('svg-s3'); s3.innerHTML = '';
  curTest.stage1.forEach(b => drawBoxSVG(s1, b[1], b[2], b[3], b[4], '#D97706', '14,8', `${b[0].toFixed(2)}`, 0.12));
  curTest.cp2.forEach(b => drawBoxSVG(s2, b[1], b[2], b[3], b[4], '#14B8A6', '14,8', `${b[0].toFixed(2)}`, 0.12));
  curTest.cp3_frcnn.forEach(b => drawBoxSVG(s3, b[1], b[2], b[3], b[4], '#3B82F6', '8,8', `FR ${b[0].toFixed(2)}`, 0.05));
  finalKept.forEach(b => drawBoxSVG(s3, b[1], b[2], b[3], b[4], '#EA580C', null, `${b[0].toFixed(2)}`, 0.14));

  document.getElementById('cnt-s1').textContent = `${curTest.stage1.length} 框`;
  document.getElementById('cnt-s2').textContent = `${curTest.cp2.length} 框`;
  document.getElementById('cnt-s3').textContent = `${finalKept.length} 框`;

  // Overlay SVG
  const ovl = document.getElementById('svg-ovl'); ovl.innerHTML = '';
  if (document.getElementById('chk-s1').checked) curTest.stage1.forEach(b => drawBoxSVG(ovl, b[1], b[2], b[3], b[4], '#D97706', '14,8', `S1 ${b[0].toFixed(2)}`, 0.05));
  if (document.getElementById('chk-cp2').checked) curTest.cp2.forEach(b => drawBoxSVG(ovl, b[1], b[2], b[3], b[4], '#14B8A6', '14,8', `CP2 ${b[0].toFixed(2)}`, 0.05));
  if (document.getElementById('chk-frcnn').checked) curTest.cp3_frcnn.forEach(b => drawBoxSVG(ovl, b[1], b[2], b[3], b[4], '#3B82F6', '8,8', `FR ${b[0].toFixed(2)}`, 0.05));
  if (document.getElementById('chk-final').checked) finalKept.forEach(b => drawBoxSVG(ovl, b[1], b[2], b[3], b[4], '#EA580C', null, `FINAL ${b[0].toFixed(2)}`, 0.12));

  const tb = document.getElementById('test-table-body');
  tb.innerHTML = '';
  const rows = [
    ...curTest.stage1.map(b => ['Stage 1 單模型基準', b]),
    ...curTest.cp2.map(b => ['Stage 2 CP2 YOLO (0.19070)', b]),
    ...curTest.cp3_frcnn.map(b => ['Stage 3 CP3 FRCNN (0.19910)', b]),
    ...finalKept.map(b => ['Stage 3 最終合併 (0.20877)', b]),
  ];
  if (!rows.length) tb.innerHTML = '<tr><td colspan="3" style="text-align:center;color:var(--muted)">此影像在各階段皆判為無肺炎（留空）</td></tr>';
  else rows.forEach(([name, b]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${name}</td><td>${b[0].toFixed(3)}</td><td>${b[1].toFixed(0)}, ${b[2].toFixed(0)}, ${b[3].toFixed(0)}, ${b[4].toFixed(0)}</td>`;
    tb.appendChild(tr);
  });
}

// ===== TAB 2: VALIDATION =====
async function loadPreset(name) {
  const res = await fetch('/api/val_list?preset=' + name);
  const data = await res.json();
  valList = data.ids;
  valIdx = 0;
  const sl = document.getElementById('sl-val-slice');
  sl.max = Math.max(0, valList.length - 1);
  sl.value = 0;
  if (valList.length) loadValById(valList[0]);
}
function jumpVal(idx) {
  if (!valList.length) return;
  valIdx = Math.max(0, Math.min(valList.length - 1, idx));
  document.getElementById('sl-val-slice').value = valIdx;
  loadValById(valList[valIdx]);
}
function stepVal(d) { if (valList.length) jumpVal((valIdx + d + valList.length) % valList.length); }
function randomVal() { if (valList.length) jumpVal(Math.floor(Math.random() * valList.length)); }
function setValParams(tcls, conf, shrink) {
  document.getElementById('sl-tcls').value = tcls;
  document.getElementById('sl-conf').value = conf;
  document.getElementById('sl-shrink').value = shrink;
  renderVal();
}
async function loadValById(pid) {
  const res = await fetch('/api/val_item?id=' + encodeURIComponent(pid));
  curVal = await res.json();
  document.getElementById('val-img').src = '/img/train/' + pid + '.png';
  document.getElementById('val-idx-info').textContent = `切片 ${valIdx + 1} / ${valList.length}`;
  const m = curVal.meta || {view:'—', sex:'—', age:'—'};
  document.getElementById('val-meta-strip').innerHTML =
    `<span>patientId: <b>${pid}</b></span><span>方向: <b>${m.view}</b></span><span>性別: <b>${m.sex}</b></span><span>年齡: <b>${m.age}</b></span>`;
  const badge = document.getElementById('val-cls-badge');
  badge.textContent = curVal.cls;
  badge.className = 'badge ' + (curVal.target === 1 ? 'b-pos' : (curVal.cls === 'Normal' ? 'b-nor' : 'b-nn'));
  renderVal();
}
function renderVal() {
  if (!curVal) return;
  const tcls = parseFloat(document.getElementById('sl-tcls').value);
  const conf = parseFloat(document.getElementById('sl-conf').value);
  const shrink = parseFloat(document.getElementById('sl-shrink').value);
  document.getElementById('lbl-tcls').textContent = tcls.toFixed(2);
  document.getElementById('lbl-conf').textContent = conf.toFixed(2);
  document.getElementById('lbl-shrink').textContent = shrink.toFixed(2);

  let kept = [];
  if (curVal.p_opacity >= tcls) {
    kept = curVal.preds.filter(b => b[0] >= conf);
    if (!kept.length && curVal.preds.length) kept = [curVal.preds[0]];
    kept = kept.map(b => shrinkBox(b, shrink));
  }
  const svg = document.getElementById('val-svg'); svg.innerHTML = '';
  curVal.gt.forEach((g, i) => drawBoxSVG(svg, g[0], g[1], g[2], g[3], '#EA580C', null, `GT #${i+1}`, 0.14));
  kept.forEach(b => drawBoxSVG(svg, b[1], b[2], b[3], b[4], '#14B8A6', '14,8', `${b[0].toFixed(2)}`, 0.10));

  const sc = rsnaImageScore(kept, curVal.gt);
  const scEl = document.getElementById('val-score'), scBox = document.getElementById('kpi-score-box'), scLbl = document.getElementById('val-score-lbl');
  if (sc === null) { scEl.textContent = '不計分'; scLbl.textContent = '正確留空 (TN)'; scBox.className = 'kpi good'; }
  else {
    scEl.textContent = sc.toFixed(3);
    scLbl.textContent = sc === 0 ? (curVal.gt.length ? '陽性漏框 / 偏離 (0 分)' : '陰性誤畫框！(直接 0 分)') : '本張官方 8-IoU mAP';
    scBox.className = sc === 0 ? 'kpi bad' : 'kpi good';
  }
  document.getElementById('val-prob').textContent = (curVal.p_opacity * 100).toFixed(1) + '%';
  document.getElementById('val-box-cnt').textContent = `${kept.length} / ${curVal.gt.length}`;

  const tb = document.getElementById('val-table-body'); tb.innerHTML = '';
  if (!curVal.preds.length) tb.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--muted)">YOLO 未檢出候選框</td></tr>';
  else curVal.preds.slice(0, 5).forEach(raw => {
    const sb = shrinkBox(raw, shrink);
    const isKept = kept.some(k => Math.abs(k[0] - sb[0]) < 1e-6 && Math.abs(k[1] - sb[1]) < 1e-3);
    const bestIoU = curVal.gt.length ? Math.max(...curVal.gt.map(g => boxIoU(sb.slice(1), g))) : 0;
    const tr = document.createElement('tr'); tr.style.opacity = isKept ? '1' : '0.45';
    tr.innerHTML = `<td>${isKept ? '✅ 保留' : '⛔ 濾除'}</td><td>${raw[0].toFixed(3)}</td><td>${sb[1].toFixed(0)}, ${sb[2].toFixed(0)}, ${sb[3].toFixed(0)}, ${sb[4].toFixed(0)}</td><td>${curVal.gt.length ? bestIoU.toFixed(3) : '—'}</td>`;
    tb.appendChild(tr);
  });
}

// ===== TAB 3: LIVE INFERENCE =====
async function uploadFile(file) {
  if (!file) return;
  document.getElementById('live-status').textContent = '⏳ 正在解碼並執行 ConvNeXt-Tiny + YOLO11m 推論...';
  const buf = await file.arrayBuffer();
  const res = await fetch('/api/infer?filename=' + encodeURIComponent(file.name), { method: 'POST', body: buf });
  const data = await res.json();
  if (data.error) { document.getElementById('live-status').textContent = '❌ ' + data.error; return; }
  applyLiveResult(data);
}
async function runSampleDicom(kind) {
  document.getElementById('live-status').textContent = '⏳ 正在讀取 DICOM 並現場執行 GPU 推論...';
  const res = await fetch('/api/infer_sample?kind=' + kind);
  const data = await res.json();
  if (data.error) { document.getElementById('live-status').textContent = '❌ ' + data.error; return; }
  applyLiveResult(data);
}
function applyLiveResult(data) {
  liveResult = data;
  document.getElementById('live-status').textContent = `✅ 推論完成（裝置：${data.device}，原圖：${data.orig_size}）`;
  document.getElementById('live-device').textContent = data.device.toUpperCase();
  document.getElementById('live-img').src = data.image_b64;
  const m = data.meta || {view:'—', sex:'—', age:'—'};
  document.getElementById('live-meta').innerHTML =
    `<span>檔案: <b>${data.filename}</b></span><span>方向: <b>${m.view}</b></span><span>性別: <b>${m.sex}</b></span><span>年齡: <b>${m.age}</b></span>`;
  const pOp = data.probs['Lung Opacity'] * 100, pNn = data.probs['Not Normal'] * 100, pNor = data.probs['Normal'] * 100;
  document.getElementById('p-op').textContent = pOp.toFixed(1) + '%';
  document.getElementById('p-nn').textContent = pNn.toFixed(1) + '%';
  document.getElementById('p-nor').textContent = pNor.toFixed(1) + '%';
  document.getElementById('bar-op').style.width = pOp + '%';
  document.getElementById('bar-nn').style.width = pNn + '%';
  document.getElementById('bar-nor').style.width = pNor + '%';
  renderLive();
}
function renderLive() {
  if (!liveResult) return;
  const tcls = parseFloat(document.getElementById('sl-ltcls').value);
  const conf = parseFloat(document.getElementById('sl-lconf').value);
  const shrink = parseFloat(document.getElementById('sl-lshrink').value);
  document.getElementById('lbl-ltcls').textContent = tcls.toFixed(2);
  document.getElementById('lbl-lconf').textContent = conf.toFixed(2);
  document.getElementById('lbl-lshrink').textContent = shrink.toFixed(2);
  let kept = [];
  if (liveResult.p_opacity >= tcls) {
    kept = liveResult.preds.filter(b => b[0] >= conf);
    if (!kept.length && liveResult.preds.length) kept = [liveResult.preds[0]];
    kept = kept.map(b => shrinkBox(b, shrink));
  }
  const svg = document.getElementById('live-svg'); svg.innerHTML = '';
  kept.forEach(b => drawBoxSVG(svg, b[1], b[2], b[3], b[4], '#EA580C', null, `${b[0].toFixed(2)}`, 0.14));
}

// Start directly on 3-Stage Side-by-Side Comparison!
loadTestFilter('evolved');
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, raw: bytes, ctype: str, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/summary":
            self._send_json(STATE["summary"])
            return
        if path == "/api/val_list":
            preset = qs.get("preset", ["not_normal_trap"])[0]
            ids = STATE["presets"].get(preset, STATE["presets"]["all_val"])
            self._send_json({"preset": preset, "ids": ids})
            return
        if path == "/api/val_item":
            pid = qs.get("id", [""])[0]
            item = STATE["val_by_id"].get(pid)
            if not item:
                self._send_json({"error": "not found"}, 404)
                return
            out = dict(item)
            out["meta"] = read_dicom_meta(pid, "train")
            self._send_json(out)
            return
        if path == "/api/test_list":
            mode = qs.get("mode", ["evolved"])[0]
            items = STATE["test_items"]
            if mode == "evolved":
                ids = [x["id"] for x in items if x["evolved"]]
            elif mode == "complementary":
                ids = [x["id"] for x in items if x["complementary"]]
            elif mode == "both_agree":
                ids = [x["id"] for x in items if x["both_agree"]]
            else:
                ids = [x["id"] for x in items]
            self._send_json({"mode": mode, "s1_label": STATE["s1_label"], "ids": ids})
            return
        if path == "/api/test_item":
            pid = qs.get("id", [""])[0]
            item = STATE["test_by_id"].get(pid)
            if not item:
                self._send_json({"error": "not found"}, 404)
                return
            out = dict(item)
            out["meta"] = read_dicom_meta(pid, "test")
            self._send_json(out)
            return
        if path == "/api/infer_sample":
            kind = qs.get("kind", ["pos"])[0]
            pool = [x["id"] for x in STATE["test_items"] if (x["both_agree"] if kind == "pos" else True)]
            pid = random.choice(pool)
            dcm_path = DATA_RSNA / "stage_2_test_images" / f"{pid}.dcm"
            try:
                self._send_json(run_live_inference(dcm_path.read_bytes(), f"{pid}.dcm"))
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return
        if path.startswith("/img/train/") or path.startswith("/img/test/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[2].endswith(".png"):
                sub = "images" if parts[1] == "train" else "test"
                img_path = DATA_PNG / sub / Path(parts[2]).name
                if img_path.is_file():
                    self._send_bytes(img_path.read_bytes(), "image/png")
                    return
            self._send_json({"error": "image not found"}, 404)
            return
        self._send_json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/infer":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = qs.get("filename", ["upload.dcm"])[0]
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 32 * 1024 * 1024:
                self._send_json({"error": "檔案大小不合法（上限 32MB）"}, 400)
                return
            try:
                self._send_json(run_live_inference(self.rfile.read(length), fname))
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return
        self._send_json({"error": "unknown endpoint"}, 404)


def main():
    port = int(os.environ.get("PORT", 7860))
    load_all_data()
    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"[Demo] Server running at http://127.0.0.1:{port}  (Press Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
