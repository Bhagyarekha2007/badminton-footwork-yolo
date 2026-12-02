\# Badminton Footwork Zone Analysis



Detects the near player in a badminton match video, labels the court zone

(7 classes), and reports time spent per zone.



\## Results (validation set, 930 images)

| Metric | Value |

|---|---|

| Precision | 0.645 |

| Recall | 0.582 |

| mAP50 | 0.656 |

| mAP50-95 | 0.419 |



YOLOv8 (small model, about 3.1M parameters), trained on Kaggle with about

9,341 labeled frames. Labels were model-assisted and manually verified.

Reference: base paper YOLOv8 mAP 0.633; my first model 0.578.



\## Limitations

Rare zones (Backhand side corner, Forehand back court corner) have few

examples and lower scores. Results are on the validation split.



\## App

!\[App screenshot](app\_screenshot.png)



\## Analysis outputs (demo clip)

!\[Time per zone](results/zone\_time.png)

!\[Zone timeline](results/timeline.png)

!\[Court heatmap](results/heatmap.png)

!\[Zone transitions](results/transitions.png)



Features: zone smoothing, zone-change counter, position heatmap, transition

matrix, and an automatic coach summary (results/summary.txt).



\## Run it

pip install fastapi uvicorn python-multipart opencv-python ultralytics matplotlib

python -m uvicorn backend:app --port 8000

Open http://127.0.0.1:8000 and upload a match video.



Demo video: \[paste your Google Drive or YouTube link here]

