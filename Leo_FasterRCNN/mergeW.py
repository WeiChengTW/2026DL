# [AI 協助] 本檔由 Claude（Anthropic，透過 Claude Code）協助撰寫，Leo 負責執行與驗證
# 跟 William 的 YOLO11m+分類器提交檔合併；python mergeW.py 門檻 我方權重 [K]
# 兩邊的框都已縮過，分數尺度不同 -> 先把 William 的分數按排名對應到我方分數，再按位置配對、平均（沒畫到算 0）
import sys, numpy as np, pandas as pd, torch, torchvision
t, a = float(sys.argv[1]), float(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 2
def load(p):
    d = {}
    for pid, s in pd.read_csv(p).fillna("").values:
        v = s.split(); d[pid] = np.array(v, float).reshape(-1, 5) if v else np.zeros((0, 5))
    return d
A = load("runs/ens/pp3_f4raw_s0.86_t0.0_k2.csv"); W = load("runs/mergeW/william.csv")
# 排名對應：William 第 r 高的框，換成我方第 r 高的分數
ours = np.sort(np.concatenate([v[:, 0] for v in A.values()]))[::-1]
wall = np.concatenate([v[:, 0] for v in W.values()]); order = np.argsort(-wall)
mapped = np.empty_like(wall); mapped[order] = ours[:len(wall)] if len(ours) >= len(wall) else np.pad(ours, (0, len(wall) - len(ours)))
i = 0
for pid in W:
    n = len(W[pid]); W[pid] = W[pid].copy(); W[pid][:, 0] = mapped[i:i + n]; i += n
rows = []
def xyxy(v): b = v[:, 1:].copy(); b[:, 2:] += b[:, :2]; return b
for pid in A:
    # 我方每個框各自一群；William 的框找 IoU 最大（>0.3）的我方框加入，每群最多收一個（分數高的優先），配不到就自成一群
    oa, ow = A[pid], W[pid]; ba, bw = xyxy(oa), xyxy(ow)
    grp = [[(a * oa[i, 0], oa[i, 0], ba[i])] for i in range(len(oa))]
    taken = set()
    iou = torchvision.ops.box_iou(torch.as_tensor(bw), torch.as_tensor(ba)).numpy() if len(ow) and len(oa) else np.zeros((len(ow), 0))
    for j in np.argsort(-ow[:, 0]):
        i = int(np.argmax(iou[j])) if iou.shape[1] else -1
        item = ((1 - a) * ow[j, 0], ow[j, 0], bw[j])
        if i >= 0 and iou[j, i] > 0.3 and i not in taken: grp[i].append(item); taken.add(i)
        else: grp.append([item])
    out = []
    for g in grp:
        sc = sum(z[0] for z in g); wt = sum(z[0] for z in g)  # 座標按 (權重*分數) 加權平均
        if wt > 0: out.append((sc, sum(z[0] * z[2] for z in g) / wt))
    out = sorted(out, key=lambda z: -z[0])[:K]
    rows.append({"patientId": pid, "PredictionString": " ".join(
        f"{sc:.3f} {x1:.0f} {y1:.0f} {x2-x1:.0f} {y2-y1:.0f}" for sc, (x1, y1, x2, y2) in out if sc >= t)})
o = f"runs/mergeW/m_a{a}_t{t}_k{K}.csv"; df = pd.DataFrame(rows); df.to_csv(o, index=False)
print(o, (df.PredictionString != "").sum(), "imgs with boxes")
