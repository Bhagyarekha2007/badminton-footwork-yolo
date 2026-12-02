# Badminton Footwork Zone Analyzer

Upload a badminton match video and get the court zone of the near player in every
frame, the time spent per zone, zone changes, and a coach-style summary.

## What it does
- Detects the near player and classifies the court zone (7 classes) with YOLOv8
- Annotated output video with zone name and confidence
- Time per zone, zone-change counter and average confidence
- Advanced page: smoothed zone labels, court heatmap, zone timeline,
  zone-transition matrix, per-frame CSV and an automatic coach summary

## Demo
[Demo video](PASTE-YOUR-LINK-HERE)

![App screenshot](app_screenshot.png)

## Results
Validation set: 930 images, 932 labeled instances.

| Metric | Value |
|---|---|
| Precision | 0.645 |
| Recall | 0.582 |
| mAP50 | 0.656 |
| mAP50-95 | 0.419 |

| Zone | Instances | Precision | Recall | mAP50 |
|---|---|---|---|---|
| Backhand side corner | 25 | 0.471 | 0.214 | 0.321 |
| Backhand back court corner | 45 | 0.672 | 0.622 | 0.736 |
| Backhand front corner | 182 | 0.731 | 0.775 | 0.825 |
| Forehand back court corner | 31 | 0.520 | 0.387 | 0.471 |
| Forehand front corner | 69 | 0.650 | 0.652 | 0.709 |
| Forehand side corner | 102 | 0.683 | 0.549 | 0.658 |
| Uncertain | 478 | 0.788 | 0.872 | 0.874 |

For reference, the base paper reports mAP 0.633 (YOLOv8) and 0.605 (YOLOv9);
my first model reached 0.578. These numbers are not directly comparable
because the datasets and splits differ.

![Training curves](results/results.png)
![Confusion matrix](results/confusion_matrix_normalized.png)

## Method
1. Frames were extracted from the Mendeley badminton video dataset.
2. A first model drafted boxes and zones; every label was then checked manually
   (model-assisted labeling), giving about 9,300 labeled frames.
3. A lightweight YOLOv8 variant (3.1M parameters) was trained on Kaggle (T4 GPU).
4. A FastAPI backend runs the model on uploaded videos and a web page shows the results.

## Limitations
- Results are on the validation split, not a separate test set.
- Rare zones (Backhand side corner, Forehand back court corner) have few
  examples and lower scores.
- "Uncertain" is about half of the validation boxes.
- Works best with a fixed camera behind the court.

## Example analysis outputs
![Time per zone](results/zone_time.png)
![Court heatmap](results/heatmap.png)
![Zone timeline](results/timeline.png)
![Zone transitions](results/transitions.png)

## Run it
pip install fastapi uvicorn python-multipart opencv-python ultralytics matplotlib
python -m uvicorn backend:app --port 8000

Open http://127.0.0.1:8000 (main analyzer) or http://127.0.0.1:8000/plus
(advanced analysis) and upload a match video.

## Files
- backend.py, frontend.html: main app
- extras.py, extras.html: advanced analysis page
- advanced_analysis.py: the same analysis as a command-line script
- best.pt: trained model
