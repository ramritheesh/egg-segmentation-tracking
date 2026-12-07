# Egg Segmentation and Tracking

**Computer Vision Project | K.V. Ram Ritheesh**

A computer vision pipeline combining pretrained Segment Anything Model (`SAM ViT-B`) mask generation as pseudo-label references, classical OpenCV image segmentation (`HSV` thresholding and `GrabCut`), quantitative segmentation evaluation, and OpenCV motion-aware centroid tracking (`V2`) on video.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Segmentation%20%26%20Tracking-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-SAM%20ViT--B-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/Automated%20Tests-None-9CA3AF)

---

## Project Overview & Links

This project implements four experimental stages:
1. **SAM-Based Pseudo-Labeling (`src/task1_sam.py`, `src/task1_batch_sam.py`, `src/task1/`):** Runs pretrained `sam_vit_b` automatic mask generation and filters candidate egg masks (`v4` vs `v5`).
2. **Classical Segmentation Baselines (`src/task2/run_dev_experiments.py`):** Evaluates four classical OpenCV pipelines (`HSV`, `HSV + Connected Components`, `GrabCut Rectangle`, `GrabCut Mask`).
3. **Quantitative Evaluation (`src/task2/evaluate.py`):** Evaluates the selected `GrabCut Mask` pipeline (`Experiment 4`) against `SAM v5` pseudo-reference masks using IoU, Dice, Precision, and Recall.
4. **Video Egg Detection & V2 Motion-Aware Tracking (`src/task4/detect_eggs.py`, `src/task4/track_eggs.py`):** Detects white eggs via HSV thresholding and contour/aspect filtering, then tracks objects with velocity-predicted centroid matching (`MOTION-AWARE EGG TRACKING V2`).

- **Technical Report:** [Egg Segmentation and Tracking Report](Egg_Segmentation_Tracking_Report.pdf)
- **Annotated Tracking Video:** [Watch the output video on Google Drive](https://drive.google.com/file/d/1CU-npwmSGBq3-55IV46EynXyTkwMeDe0/view?usp=sharing)
- **Dataset:** [Roboflow Egg Dataset — Version 1](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1)
- **Source Video:** [Raw and Boiled Egg Spinning – Cool Science Experiment](https://www.youtube.com/watch?v=Y4JyV94y2_A)

---

## Technology Stack & Project Structure

- **Core:** Python, OpenCV (`cv2`), NumPy, Pandas, Matplotlib, Pillow, PyTorch, Torchvision, `segment-anything` (`sam_vit_b`) *(Note: `scikit-learn` is listed in `requirements.txt` but not imported in `src/`)*

```text
egg-segmentation-tracking/
├── Egg_Segmentation_Tracking_Report.pdf        # Written technical project report
├── requirements.txt
├── src/
│   ├── dataset_analysis.py                     # Dataset image count & resolution summary
│   ├── visualize_dataset.py                    # Sample dataset grid visualization
│   ├── task1_sam.py                            # Single-image SAM ViT-B experiment
│   ├── task1_batch_sam.py                      # Batch SAM ViT-B mask generation
│   ├── task1/
│   │   ├── multi_egg_segmentation.py           # Candidate selection v4 (MAX_AREA_RATIO=0.35)
│   │   ├── multi_egg_segmentation_v5.py        # Candidate selection v5 (MAX_AREA_RATIO=0.40)
│   │   ├── compare_selection_strategies.py     # Strategy comparison on 10 sampled images
│   │   ├── inspect_sam_candidates.py           # Per-mask SAM candidate inspection
│   │   └── visualize_selection_comparison.py   # Comparison montage builder
│   ├── task2/
│   │   ├── split_dataset.py                    # Deterministic split + SHA-256 duplicate check
│   │   ├── classical_segmentation.py           # HSV / morphology baseline
│   │   ├── grabcut_segmentation.py             # GrabCut rectangle initialization
│   │   ├── grabcut_mask_init.py                # GrabCut mask initialization + morphology
│   │   ├── run_dev_experiments.py              # Runs Experiments 1–4 on dev split
│   │   ├── evaluate.py                         # Evaluates Experiment 4 vs SAM v5 on eval split
│   │   └── analyze_failures.py                 # Prints worst development IoU examples
│   └── task4/
│       ├── detect_eggs.py                      # Single-frame HSV + contour egg detection test
│       └── track_eggs.py                       # Video V2 motion-aware centroid tracker
└── README.md
```

*(Note: `data/raw/`, `data/video/`, `models/*.pth`, and `outputs/` are gitignored due to dataset/checkpoint size and are not included in the repository.)*

---

## Dataset & Split

- **Source:** Roboflow Egg Dataset, Version 1 (`110` images at `640 × 640`: `108` labeled `egg`, `2` unlabeled).
- **Split (`src/task2/split_dataset.py`, `RANDOM_SEED = 42`):**
  - **Development:** `87` images (`86` egg, `1` unlabeled)
  - **Evaluation:** `23` images (`22` egg, `1` unlabeled)
  - Exact SHA-256 duplicate check confirmed zero exact byte-level overlap between splits (near-duplicates were not tested).

---

## Setup & Reproduction

```bash
git clone https://github.com/ramritheesh/egg-segmentation-tracking.git
cd egg-segmentation-tracking

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

1. **Download Dataset:** Place Roboflow Egg Dataset v1 under `data/raw/egg.v1i.folder/` (`train/`, `valid/`, `test/`).
2. **Download SAM Checkpoint:** Download `sam_vit_b_01ec64.pth` from [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) and save it as `models/sam_vit_b.pth`.
3. **Download Video (Optional for Task 4):** Save the source video (`1280 × 720`, ~`24 FPS`, `1,440` frames) as `data/video/egg_tracking_video.mp4` (`ffmpeg` / `yt-dlp`).
4. **Run Scripts:**
   ```bash
   python3 src/task2/split_dataset.py
   python3 src/task1_batch_sam.py
   python3 src/task1/multi_egg_segmentation_v5.py
   python3 src/task2/run_dev_experiments.py
   python3 src/task2/evaluate.py
   python3 src/task4/track_eggs.py
   ```

---

## Implementation & Reported Evaluation Results

*(Because `outputs/` and `data/` are excluded from Git, the numbers below come from the author's previously recorded experimental runs and [Egg_Segmentation_Tracking_Report.pdf](Egg_Segmentation_Tracking_Report.pdf), not from re-execution during this audit.)*

### Task 1 — SAM `ViT-B` Pseudo-Label Generation
`SamAutomaticMaskGenerator` configuration (`points_per_side=16`, `pred_iou_thresh=0.86`, `stability_score_thresh=0.92`, `crop_n_layers=0`, `min_mask_region_area=100`). Updating candidate filtering from `v4` (`MAX_AREA_RATIO = 0.35`) to `v5` (`MAX_AREA_RATIO = 0.40`) reportedly increased selected candidates from `201` (2 zero-detection images) to `203` (1 zero-detection image: `not_damaged_124`). **SAM masks serve as pseudo-labels, not human-annotated ground truth.**

### Task 2 & Task 3 — Classical Segmentation vs. SAM Pseudo-Labels
- **Author-Reported Development Results (vs. earlier single-mask SAM references):** `HSV Thresholding` (`0.2986` IoU), `HSV Components` (`0.1611` IoU), `GrabCut Rectangle` (`0.3291` IoU), `GrabCut Mask` / Experiment 4 (`0.3388` IoU, `0.4127` Dice).
- **Author-Reported Evaluation Results (`src/task2/evaluate.py`, Experiment 4 GrabCut Mask vs. SAM v5 pseudo-labels on `22` egg eval images):**

| Metric | Reported Value |
|---|---:|
| Mean IoU | **0.473918** |
| Mean Dice | **0.591723** |
| Mean Precision | **0.600877** |
| Mean Recall | **0.685487** |
| Evaluated Images | `22 / 22` |

> **Important Evaluation Caveat:** `0.473918` Mean IoU measures pixel agreement against **SAM v5 pseudo-label masks**, not accuracy against human ground truth (for example, `not_damaged_34` had an empty SAM v5 reference mask even when GrabCut predicted an egg region).

### Task 4 — Video Detection & V2 Motion-Aware Tracking (`src/task4/track_eggs.py`)
- **Detection:** HSV thresholding (`LOWER_WHITE = [0, 0, 145]`, `UPPER_WHITE = [180, 110, 255]`), `5×5` morphological open/close, upper-ROI mask (`ROI_TOP_RATIO = 0.35`), and contour filters (`MIN_AREA = 10000`, `MIN_WIDTH = 100`, `MIN_HEIGHT = 80`, aspect ratio `0.55–1.8`).
- **Committed Tracker Implementation (`EggTracker` in `src/task4/track_eggs.py`):** Implements **`MOTION-AWARE EGG TRACKING V2`**, estimating two-frame centroid velocity (`predict_position()`, capped by `MAX_PREDICTION_DISTANCE = 250`), dynamic search radius (`MAX_DISTANCE = 180` expanding by `track["missed"] * 3` up to `300`), and `MAX_MISSED_FRAMES = 48`, writing `outputs/task4/egg_tracking_output_v2.mp4` and `outputs/task4/egg_tracking_log_v2.csv`.
- **Report Note on Baseline vs. V2:** While the technical report describes comparing an earlier 10-ID centroid-only baseline run against a 15-ID motion-prediction run (noting V2 assigned more ID switches during hand occlusions), the script currently committed at `src/task4/track_eggs.py` is the V2 motion-aware version; no separate baseline-only tracker script is present in `src/task4/`. No ground-truth video track annotations or IDF1/MOTA metrics exist.

---

## Testing, CI & Limitations

- **Automated Tests:** **None** (`0` unit or integration tests in the repository).
- **CI/CD:** **None configured** (`.github/workflows/` absent).
- **Reproducibility Dependency:** Scripts require manual external download of the Roboflow dataset, `sam_vit_b.pth`, and video file into local paths before execution.
- **Tracking Accuracy:** Frequent hand occlusions cause re-entry ID assignments; ID counts (`10` / `15`) do not correspond to unique physical eggs, and tracking accuracy is not quantitatively benchmarked.
- **License:** No `LICENSE` file is currently present in the repository.

---

## AI Usage Disclosure & Author

Generative AI assistance was used for code drafting, debugging guidance, experiment interpretation, and report preparation; implementation and outputs were reviewed as part of the assignment workflow.

**K.V. Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)
