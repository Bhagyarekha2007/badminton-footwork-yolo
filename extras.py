import os, csv, uuid, shutil, threading
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()
OUT_DIR, WINDOW = "outputs", 5
_lock = threading.Lock()


def _model():
    import backend
    return backend.model, getattr(backend, "IMGSZ", 640)


def _smooth(z, w):
    out = []
    for i in range(len(z)):
        win = [v for v in z[max(0, i - w + 1): i + 1] if v is not None]
        out.append(Counter(win).most_common(1)[0][0] if win else None)
    return out


def _changes(z):
    s = [v for v in z if v is not None]
    return sum(1 for a, b in zip(s, s[1:]) if a != b)


def analyse(path, out):
    model, imgsz = _model()
    names = model.names
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Cannot read this video file")
    H, W = first.shape[:2]
    zones, confs, xs, ys = [], [], [], []
    for r in model.predict(path, imgsz=imgsz, conf=0.25, stream=True, verbose=False):
        b = r.boxes
        if len(b) == 0:
            zones.append(None); confs.append(0.0); xs.append(None); ys.append(None)
            continue
        i = int((b.xywh[:, 2] * b.xywh[:, 3]).argmax())
        x1, y1, x2, y2 = b.xyxy[i].tolist()
        zones.append(int(b.cls[i])); confs.append(float(b.conf[i]))
        xs.append((x1 + x2) / 2); ys.append(y2)
    if not any(z is not None for z in zones):
        raise ValueError("No player detected in this video. Use a fixed-camera match clip.")

    sm = _smooth(zones, WINDOW)
    raw_c, sm_c = _changes(zones), _changes(sm)
    cnt = Counter(v for v in sm if v is not None)
    secs = {names[k]: cnt[k] / fps for k in names}
    total = sum(secs.values()) or 1.0
    duration = len(zones) / fps
    n = len(names)

    with _lock:
        items = sorted(secs.items(), key=lambda kv: kv[1])
        plt.figure(figsize=(9, 4.5))
        plt.barh([k for k, _ in items], [v for _, v in items], color="#2f9e6b")
        plt.xlabel("Seconds"); plt.title("Time spent per zone (smoothed)")
        plt.tight_layout(); plt.savefig(f"{out}/zone_time.png", dpi=130); plt.close()

        t = np.arange(len(sm)) / fps
        y = np.array([np.nan if v is None else v for v in sm], dtype=float)
        plt.figure(figsize=(10, 4.5))
        plt.step(t, y, where="post", color="#e8590c")
        plt.yticks(range(n), [names[i] for i in range(n)])
        plt.xlabel("Time (s)"); plt.title("Zone over time")
        plt.tight_layout(); plt.savefig(f"{out}/timeline.png", dpi=130); plt.close()

        pts = [(x, yy) for x, yy in zip(xs, ys) if x is not None]
        px = np.array([p[0] for p in pts]); py = np.array([p[1] for p in pts])
        plt.figure(figsize=(9, 5.5))
        plt.imshow(cv2.cvtColor(first, cv2.COLOR_BGR2RGB))
        plt.hist2d(px, py, bins=[40, 25], range=[[0, W], [0, H]], cmap="hot", alpha=0.6, cmin=1)
        plt.xlim(0, W); plt.ylim(H, 0); plt.axis("off"); plt.title("Player position heatmap")
        plt.tight_layout(); plt.savefig(f"{out}/heatmap.png", dpi=130); plt.close()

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
        plt.tight_layout(); plt.savefig(f"{out}/transitions.png", dpi=130); plt.close()

    with open(f"{out}/per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "zone_raw", "zone_smoothed", "confidence"])
        for i in range(len(zones)):
            w.writerow([i, round(i / fps, 2),
                        names[zones[i]] if zones[i] is not None else "",
                        names[sm[i]] if sm[i] is not None else "", round(confs[i], 3)])

    top = max(secs, key=secs.get)
    valid = [c for c in confs if c > 0]
    sentence = (f"The player spent most time in '{top}' ({100 * secs[top] / total:.0f}% of tracked time) "
                f"and changed zone {sm_c} times in {duration:.1f} s "
                f"({sm_c / max(duration, 0.1) * 60:.1f} per minute).")
    return {
        "frames": len(zones), "duration": round(duration, 1),
        "avg_conf": round(float(np.mean(valid)), 2),
        "changes_raw": raw_c, "changes_smoothed": sm_c, "sentence": sentence,
        "zones": [{"name": k, "seconds": round(v, 2), "percent": round(100 * v / total, 1)}
                  for k, v in sorted(secs.items(), key=lambda kv: -kv[1])],
    }


@router.get("/plus")
def plus_page():
    return FileResponse("extras.html")


@router.post("/plus/analyze")
def plus_analyze(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".mp4", ".mov", ".avi", ".mkv"):
        raise HTTPException(400, "Please upload a video file (.mp4, .mov, .avi or .mkv)")
    job = "plus_" + uuid.uuid4().hex[:8]
    out = os.path.join(OUT_DIR, job)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "input" + ext)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        res = analyse(path, out)
    except ValueError as e:
        raise HTTPException(422, str(e))
    base = f"/outputs/{job}"
    res["images"] = {k: f"{base}/{k}.png" for k in ["zone_time", "timeline", "heatmap", "transitions"]}
    res["csv"] = f"{base}/per_frame.csv"
    return res