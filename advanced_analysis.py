import sys, os, csv
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
MODEL_PATH, IMGSZ, OUT, WINDOW = "best.pt", 640, "results", 5
os.makedirs(OUT, exist_ok=True)

model = YOLO(MODEL_PATH)
names = model.names
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
ok, first = cap.read()
cap.release()
if not ok:
    sys.exit("Cannot read video: " + VIDEO)
H, W = first.shape[:2]

# 1. Detect the near player (largest box) in every frame
zones, confs, xs, ys = [], [], [], []
for r in model.predict(VIDEO, imgsz=IMGSZ, conf=0.25, stream=True, verbose=False):
    b = r.boxes
    if len(b) == 0:
        zones.append(None); confs.append(0.0); xs.append(None); ys.append(None)
        continue
    i = int((b.xywh[:, 2] * b.xywh[:, 3]).argmax())
    x1, y1, x2, y2 = b.xyxy[i].tolist()
    zones.append(int(b.cls[i])); confs.append(float(b.conf[i]))
    xs.append((x1 + x2) / 2); ys.append(y2)
if not any(z is not None for z in zones):
    sys.exit("No player detected in this video")

# 2. Smooth the labels (majority vote over the last few frames)
def smooth(z, w):
    out = []
    for i in range(len(z)):
        win = [v for v in z[max(0, i - w + 1): i + 1] if v is not None]
        out.append(Counter(win).most_common(1)[0][0] if win else None)
    return out

def count_changes(z):
    seq = [v for v in z if v is not None]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)

sm = smooth(zones, WINDOW)
raw_changes, sm_changes = count_changes(zones), count_changes(sm)
cnt = Counter(v for v in sm if v is not None)
secs = {names[k]: cnt[k] / fps for k in names}
total = sum(secs.values())
duration = len(zones) / fps

# 3. Graph: time per zone
items = sorted(secs.items(), key=lambda kv: kv[1])
plt.figure(figsize=(9, 4.5))
plt.barh([k for k, _ in items], [v for _, v in items], color="#2f9e6b")
plt.xlabel("Seconds"); plt.title("Time spent per zone (smoothed)")
plt.tight_layout(); plt.savefig(f"{OUT}/zone_time.png", dpi=150); plt.close()

# 4. Graph: zone timeline
t = np.arange(len(sm)) / fps
y = np.array([np.nan if v is None else v for v in sm], dtype=float)
plt.figure(figsize=(10, 4.5))
plt.step(t, y, where="post", color="#e8590c")
plt.yticks(range(len(names)), [names[i] for i in range(len(names))])
plt.xlabel("Time (s)"); plt.title("Zone over time")
plt.tight_layout(); plt.savefig(f"{OUT}/timeline.png", dpi=150); plt.close()

# 5. Graph: court heatmap (where the player's feet were)
pts = [(x, yy) for x, yy in zip(xs, ys) if x is not None]
px = np.array([p[0] for p in pts]); py = np.array([p[1] for p in pts])
plt.figure(figsize=(9, 5.5))
plt.imshow(cv2.cvtColor(first, cv2.COLOR_BGR2RGB))
plt.hist2d(px, py, bins=[40, 25], range=[[0, W], [0, H]], cmap="hot", alpha=0.6, cmin=1)
plt.xlim(0, W); plt.ylim(H, 0); plt.axis("off"); plt.title("Player position heatmap")
plt.tight_layout(); plt.savefig(f"{OUT}/heatmap.png", dpi=150); plt.close()

# 6. Graph: transitions between zones
n = len(names)
M = np.zeros((n, n), int)
seq = [v for v in sm if v is not None]
for a, b in zip(seq, seq[1:]):
    if a != b:
        M[a, b] += 1
plt.figure(figsize=(8, 7))
plt.imshow(M, cmap="Blues")
labels = [names[i] for i in range(n)]
plt.xticks(range(n), labels, rotation=60, ha="right"); plt.yticks(range(n), labels)
for i in range(n):
    for j in range(n):
        plt.text(j, i, M[i, j], ha="center", va="center")
plt.xlabel("Moved to"); plt.ylabel("Moved from"); plt.title("Zone transitions")
plt.tight_layout(); plt.savefig(f"{OUT}/transitions.png", dpi=150); plt.close()

# 7. Summary and per-frame CSV
top = max(secs, key=secs.get)
sentence = (f"The player spent most time in '{top}' ({100 * secs[top] / total:.0f}% of tracked time) "
            f"and changed zone {sm_changes} times in {duration:.1f} s "
            f"({sm_changes / duration * 60:.1f} per minute).")
lines = [f"Video: {VIDEO}", f"Duration: {duration:.1f} s, frames: {len(zones)}, fps: {fps:.1f}",
         f"Average confidence: {np.mean([c for c in confs if c > 0]):.2f}",
         f"Zone changes (raw): {raw_changes}, (smoothed): {sm_changes}", ""]
lines += [f"{k}: {v:.1f} s ({100 * v / total:.0f}%)" for k, v in sorted(secs.items(), key=lambda kv: -kv[1])]
lines += ["", sentence]
open(f"{OUT}/summary.txt", "w").write("\n".join(lines))
with open(f"{OUT}/per_frame.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["frame", "time_s", "zone_raw", "zone_smoothed", "confidence"])
    for i in range(len(zones)):
        w.writerow([i, round(i / fps, 2), names[zones[i]] if zones[i] is not None else "",
                    names[sm[i]] if sm[i] is not None else "", round(confs[i], 3)])
print("\n".join(lines)); print("\nSaved graphs in:", os.path.abspath(OUT))