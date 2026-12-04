# FrameGuard

FrameGuard detects face-swap and face-reenactment deepfakes in images and video. An EfficientNet-B0 scores each face crop, and an LSTM scores how that face changes over 16 frames (about 2 seconds). Training, inference and a results dashboard all run on your own machine, and training also runs on a free Kaggle GPU.

It is a deep learning mini project at BMSCE and a research prototype, not a product.

## Results

The current model (Run 3) was tested on 1,650 held-out videos from FaceForensics++ C23, Celeb-DF v2 and DFDC. It reaches a ROC-AUC of **0.990** and an accuracy of **96.2%**. On FF++ FaceShifter, a manipulation method kept out of training, its ROC-AUC is **0.721** and it catches 34% of the fakes.

| Run | Trained on | Test videos scored | ROC-AUC | Accuracy | Never-seen test | Its ROC-AUC |
|---|---|---|---|---|---|---|
| 1 | FF++ real + Deepfakes | 231 of 300 | 0.999 | 98.7% | Celeb-DF v2 (dataset) | 0.715 |
| 2 | FF++ (4 methods) + Celeb-DF v2 + DFDC, with augmentation | 1,457 of 2,093 | 0.989 | 94.7% | FF++ FaceShifter (method) | 0.641 |
| **3** | Run 2 + self-blended images + YuNet face-detector fallback | **1,781 of 2,093** | **0.990** | **96.2%** | FF++ FaceShifter (method) | **0.721** |

Run 1 has the best headline numbers because its test is the easiest: one dataset and one manipulation method. Compared on equal terms, Run 3 is the strongest. On the 260 FaceShifter videos that both Run 2 and Run 3 scored, ROC-AUC rose from 0.641 to 0.723 (+0.082, 95% interval +0.033 to +0.132), with no measurable change on the methods it was trained on. It also scores 85% of test videos where Run 2 scored 70%. Its weak points: it flags 9.9% of real FF++ videos as manipulated, and it still misses 66% of FaceShifter fakes at its threshold.

The full numbers for every run are in [Detailed results](#detailed-results).

## Quick start

```powershell
git clone https://github.com/khakash-060206/FrameGuard.git
cd FrameGuard
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe -m frameguard dashboard    # http://127.0.0.1:8765
```

Trained models, result files and datasets are not in this repository. Until you add them, the dashboard opens with empty charts. To get results, train with one of the options in [Reproduce the results](#reproduce-the-results), or unzip the `frameguard-results.zip` that a Kaggle run produces into the project folder.

## How it works

```mermaid
flowchart LR
    A[Image / video / webcam] --> B[BlazeFace, YuNet fallback<br/>face detection<br/>+ IoU tracking]
    B --> C[224×224<br/>face crops]
    C --> D[EfficientNet-B0<br/>1,280-d features]
    D --> E[Image head<br/>per-frame score]
    D --> F[Sliding window<br/>16 frames, stride 4]
    F --> G[LSTM<br/>128 hidden]
    G --> H[Sequence head<br/>window score]
```

- An **image** goes through the CNN and its image head only, giving one score per detected face.
- A **video or webcam stream** is sampled at 8 fps. Each tracked face keeps its own buffer. Once it holds 16 frames, the LSTM scores the window, and a new window score follows every 4 sampled frames. The video's score is the mean of its window scores.
- Scores run from 0 to 1, where higher means more evidence of manipulation. They are compared with a threshold chosen on validation data, and they are not calibrated probabilities.
- A file with no usable face gets `unable_to_assess`, never "real".
- Grad-CAM heatmaps show which face regions drove the CNN's score.

```text
Face crops        [B, 16, 3, 224, 224]
CNN features      [B, 16, 1280]
LSTM outputs      [B, 16, 128]
Last time step    [B, 128]
Sequence logit    [B, 1]
```

## Data

Runs 2 and 3 use the same pooled dataset and the same split. Each dataset is split 70/15/15 (seed 42) by connected groups, so an original video and every fake made from it land in the same split:

| Dataset | Grouped by | Train (real / fake) | Validation | Test |
|---|---|---:|---:|---:|
| FaceForensics++ C23: real + Deepfakes, Face2Face, FaceSwap, NeuralTextures | Source video | 700 / 2,800 | 150 / 600 | 150 / 600 |
| FF++ FaceShifter (never trained on) | Source video | – | – | 0 / 150 |
| Celeb-DF v2: all 890 real, 2,500 sampled fakes | Celebrity identity | 623 / 1,872 | 134 / 322 | 133 / 306 |
| DFDC parts 00–09: all 2,512 real videos, each with one of its fakes | Original video | 1,758 / 1,758 | 377 / 377 | 377 / 377 |

- Celeb-DF is also split by person. FF++ and DFDC publish no identity labels, so the same person can appear in more than one split.
- Face preparation samples 64 frames per video at 8 fps. In Run 3, 11,718 of 13,564 videos passed (Run 2: 10,971, before the YuNet fallback). The rest had more than one face, no usable face (often small or distant faces in DFDC), or no unbroken 16-frame window. Multi-face videos are left out because a video-level label cannot say which face was manipulated.
- FF++ DeepFakeDetection is not used, because its real videos are not in the dataset.
- Run 1 used FF++ real + Deepfakes only (2,000 videos, 256 frames each) and kept Celeb-DF's 518-video test list as an unseen dataset.

The datasets are not included. Get FaceForensics++, Celeb-DF v2 and DFDC under their own terms.

## Training

Training has two stages, so the temporal model can be compared fairly with the CNN it is built on.

| Stage | What trains | Details |
|---|---|---|
| A1: warm-up (epoch 1) | New image head only | ImageNet EfficientNet-B0 frozen. AdamW, lr `1e-3` |
| A2: fine-tune (epochs 2–5) | Whole CNN + head | Backbone unfrozen. AdamW, lr `1e-4` |
| Feature cache | Nothing | The frozen CNN turns every crop into a 1,280-d vector, tied to the checkpoint's SHA-256 |
| B: temporal (5 epochs) | LSTM + sequence head | CNN stays frozen. Only unbroken 16-frame windows from one face track are used |

- The loss is `BCEWithLogitsLoss` with gradient clipping at 1.0.
- Every (dataset, class) pair gets an equal share of draws, then videos are balanced, so no dataset, class or long video dominates.
- From Run 2, training crops get random flips, rescaling, blur, colour shifts and JPEG re-compression, to resist re-encoded and screenshot-style media.
- From Run 3 (`--sbi 0.3`), 30% of sampled real crops are blended onto a colour-, sharpness- and position-shifted copy of themselves and labelled manipulated, after Shiohara and Yamasaki (CVPR 2022). This teaches the blending boundary that most face swaps leave rather than one method's fingerprint. Crops store no landmarks, so the blend mask is a random soft ellipse over the face.
- From Run 3 (`--detector blazeface+yunet`), OpenCV YuNet runs on frames where MediaPipe BlazeFace finds no face. YuNet finds small and distant faces but is about 6 times slower per frame. The checkpoint records the detector, and inference uses the same one.
- After each epoch, scores are aggregated per video on the validation set. The checkpoint with the best validation ROC-AUC is kept, together with its validation-selected threshold.
- Every checkpoint stores the seed, manifest hash, training groups, sampler, library versions and hardware.

## Evaluation

Each test run scores two models on the same windows: the fine-tuned CNN with its frame scores averaged over each window, and the same CNN's features fed to the trained LSTM. The report gives ROC-AUC, precision, recall, F1, false-positive rate, confusion matrices, per-video predictions and the videos that could not be scored. Results are given for all datasets together, per dataset, per FF++ method, and for the unseen method separately; its fakes never count towards the totals. All metrics are per video, not per frame.

## Detailed results

### Run 3: self-blended images + YuNet fallback (current model)

The success criteria were fixed before the run: FaceShifter ROC-AUC above Run 2's 0.641 with the 95% interval's lower bound above 0.641, all-datasets ROC-AUC of at least 0.979, and more test videos scored than Run 2's 69.6%. All three were met. Intervals are 95% bootstrap intervals over videos (300 resamples, as the dashboard computes them).

| Criterion | Run 2 | Run 3 | Met |
|---|---|---|---|
| FaceShifter (unseen method) ROC-AUC, CNN + LSTM | 0.641 | **0.721** (0.667 to 0.784) | ✅ lower bound above 0.641 |
| All-datasets ROC-AUC, CNN + LSTM | 0.989 | **0.990** (0.985 to 0.994) | ✅ at least 0.979 |
| Test videos scored | 1,457 of 2,093 (69.6%) | **1,781 of 2,093 (85.1%)** | ✅ |

| Test group | Videos | ROC-AUC | Accuracy | F1 | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|---|---|
| **All datasets** | 1,650 | **0.990** | **96.2%** | **0.971** | 0.977 | 0.965 | 0.046 |
| FaceForensics++ (4 trained methods) | 654 | 0.987 | 95.4% | 0.971 | 0.975 | 0.967 | 0.099 |
| Celeb-DF v2 | 408 | 0.988 | 96.3% | 0.974 | 0.972 | 0.975 | 0.065 |
| DFDC | 588 | 0.992 | 96.9% | 0.969 | 0.986 | 0.952 | 0.014 |
| FF++ Deepfakes / Face2Face / FaceSwap / NeuralTextures | ~262 each | 0.994 / 0.991 / 0.990 / 0.972 | | | | 0.99 / 0.99 / 0.98 / 0.91 | 0.099 |
| **FF++ FaceShifter (unseen method)** | 262 | **0.721** | 62.2% | 0.476 | 0.776 | 0.344 | 0.099 |

CNN + LSTM shown. The CNN-only baseline scores ROC-AUC 0.990 and F1 0.965 overall, and 0.717 on FaceShifter.

Run 2 and Run 3 on the test videos both of them scored (CNN + LSTM, paired bootstrap with 2,000 resamples, `node scripts/compare_runs.cjs <run 2 report> <run 3 report>`):

| Test group | Videos both runs scored | Run 2 ROC-AUC | Run 3 ROC-AUC | Difference (95% interval) |
|---|---|---|---|---|
| All datasets | 1,321 | 0.989 | 0.990 | +0.001 (−0.004 to +0.006) |
| FaceForensics++ (4 trained methods) | 649 | 0.985 | 0.987 | +0.002 (−0.006 to +0.011) |
| Celeb-DF v2 | 403 | 0.988 | 0.988 | +0.000 (−0.011 to +0.010) |
| DFDC | 269 | 0.995 | 0.994 | −0.001 (−0.007 to +0.004) |
| **FF++ FaceShifter (unseen method)** | 260 | 0.641 | **0.723** | **+0.082 (+0.033 to +0.132)** |

- Self-blended images helped on the unseen method and cost nothing measurable elsewhere: only the FaceShifter interval excludes zero.
- Ranking improved more than the threshold-based numbers. FaceShifter recall rose from 22% to 34%, so most FaceShifter fakes are still missed.
- The YuNet fallback raised coverage from 69.6% to 85.1%, and unscored DFDC videos fell from 479 to 166. Of the 312 test videos still unscored, 287 have more than one usable face and 25 have no unbroken 16-frame window.
- Real FF++ videos are flagged slightly more often: 13 of 131 (9.9%), against 12 of 130 (9.2%) in Run 2.
- Scored per face crop, single images reach ROC-AUC 0.975 (0.970 to 0.979, resampling whole videos) on 107,058 crops, and 0.693 on FaceShifter. One frame is weaker evidence than a video.
- Robustness (CNN + LSTM, 32 frames per video, 1,621 test videos, crops degraded before scoring): ROC-AUC 0.989 on the originals. JPEG quality 75 / 50 / 30 / 15 gives 0.983 / 0.977 / 0.970 / 0.930, and downscaling to 1/2, 1/3 and 1/4 gives 0.980 / 0.954 / 0.935.
- Temporal ablation (3 seeds each, 5 epochs, on cached features): every LSTM and GRU variant with 8-, 16- or 32-frame windows reached a validation ROC-AUC between 0.991 and 0.993. Validation picked a GRU with 8-frame windows. The deployed model stays the LSTM with 16-frame windows, which is within 0.001 on validation.
- Checkpoints: best validation ROC-AUC at spatial epoch 5 (0.991) and LSTM epoch 1 (0.992). The CNN was still improving at its last epoch.
- Time on the Kaggle T4: spatial training 3 h 0 min (Run 2: about 38 min), feature caching 2 h 5 min, LSTM training 9 min, robustness 30 min, ablation 8 min. Reading WebP crops from the attached part outputs is the likely cause of the slower spatial stage; this was not measured.

Run 3 finished on its third attempt. On 1 and 2 December 2026, two single-notebook runs failed after three to four hours, when Kaggle's `/tmp` disk turned read-only during face preparation; why is not known. The working run (3 December) prepares faces in three CPU notebooks that write losslessly compressed crops to `/kaggle/working`, then trains in a fourth notebook on a T4 (12:24 to 18:17 UTC). JPEG storage was ruled out: on 73 sample crops, quality 95 shifted the Run 2 CNN's score by a median of about 0.6 log-odds.

### Run 2: mixed datasets (archived)

Kaggle Tesla T4, about 3 h 40 min end to end, of which face preparation took 2 h 22 min. 13,564 videos were pooled (FF++ 5,150, Celeb-DF 3,390, DFDC 5,024) and 10,971 passed face preparation. Settings: 64 frames per video, 5 epochs per stage, batch 32, 16 augmented crops per training video per epoch, mixed precision. Best validation ROC-AUC came at spatial epoch 4 (0.978) and LSTM epoch 1 (0.988), with one threshold selected on the pooled validation split.

| Test group | Videos | ROC-AUC | Accuracy | F1 | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|---|---|
| **All datasets** | 1,327 | **0.989** | **94.7%** | **0.962** | 0.978 | 0.947 | 0.052 |
| FaceForensics++ (4 trained methods) | 649 | 0.985 | 95.5% | 0.972 | 0.977 | 0.967 | 0.092 |
| Celeb-DF v2 | 403 | 0.988 | 92.3% | 0.943 | 0.977 | 0.911 | 0.049 |
| DFDC | 275 | 0.994 | 96.4% | 0.964 | 0.985 | 0.943 | 0.015 |
| FF++ Deepfakes / Face2Face / FaceSwap / NeuralTextures | ~260 each | 0.997 / 0.993 / 0.994 / 0.957 | | | | 1.00 / 0.99 / 1.00 / 0.88 | 0.092 |
| **FF++ FaceShifter (unseen method)** | 260 | **0.641** | 56.5% | 0.339 | 0.707 | 0.223 | 0.092 |

CNN + LSTM shown. The CNN-only baseline scores ROC-AUC 0.987 and F1 0.944 overall.

- Celeb-DF went from ROC-AUC 0.715 and 18% of fakes caught (unseen, Run 1) to 0.988 and 91% once its data was in training, with different identities in the test split. This is not a like-for-like comparison, because Celeb-DF is in-domain in Run 2.
- FaceShifter, never trained on, is still mostly missed: ROC-AUC 0.64 and 22% of fakes caught.
- The LSTM helps on the pooled test: F1 0.944 → 0.962, Celeb-DF recall 84% → 91%.
- About 1 in 11 real FF++ videos is flagged (9.2%); real DFDC and Celeb-DF videos are flagged less often (1.5% and 4.9%).
- 636 of 2,093 test videos could not be scored. Most were DFDC (479 of 754): faces too small or distant for the short-range detector, more than one face, or no unbroken 16-frame window.

### Run 1: FF++ Deepfakes only (archived)

Kaggle Tesla T4, about 2 hours: 256 sampled frames per video, 5 epochs per stage, batch 32, 32 crops per training video per epoch, mixed precision. The split matched `splits/reference-split.csv` exactly. Thresholds were selected on FF++ validation data only.

| Model | Test set | Videos | ROC-AUC | F1 | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|---|---|
| CNN baseline | FF++ internal test | 231 | 0.998 | 0.983 | 0.991 | 0.974 | 0.009 |
| **CNN + LSTM** | FF++ internal test | 231 | **0.999** | **0.987** | 0.991 | 0.983 | 0.009 |
| CNN baseline | Celeb-DF v2 (unseen) | 453 | 0.684 | 0.099 | 0.800 | 0.053 | 0.027 |
| **CNN + LSTM** | Celeb-DF v2 (unseen) | 453 | **0.715** | **0.293** | 0.883 | 0.176 | 0.046 |

- Both models separate FF++ Deepfakes almost perfectly; validation ROC-AUC reached 1.0 by spatial epoch 2.
- The LSTM helps most on the unseen dataset: ROC-AUC +0.03, F1 0.10 → 0.29.
- On Celeb-DF the scores still rank fakes above real videos (0.72), but at the FF++ threshold only 18% of fakes are caught.
- 69 FF++ test videos and 65 Celeb-DF videos were not scored: no usable face, more than one face, or no unbroken 16-frame window.

## Dashboard

```powershell
python -m frameguard dashboard          # http://127.0.0.1:8765
python -m frameguard dashboard --export # offline snapshot in dashboard/index.html
```

The dashboard needs only the Python standard library, has light and dark themes, and refreshes every 15 seconds. Every chart has a table view and an SVG download, the whole state exports as JSON, and with no results the charts stay empty rather than showing placeholder numbers. It has six pages:

- **Summary:** each test group's ROC-AUC between chance (0.5) and perfect (1.0) with 95% bootstrap intervals, how accurate the model is when it gives a verdict, whether the LSTM helps, and the run's settings.
- **Progress:** every saved run (archived under `runs/archive/run*/`, plus the current one) side by side. It shows why the newest run is the best on like-for-like comparisons and where it is weaker, ROC-AUC on fakes like the training ones and on fakes it never saw, a run-by-run table, and learning curves.
- **Test results:** accuracy, balanced accuracy, precision, recall, specificity, F1, Matthews correlation, ROC-AUC with its interval, average precision, Brier score, log loss and calibration error for both models side by side. Charts cover ROC and precision-recall curves, a threshold sweep with the uncertain band, score distributions and a reliability diagram. There is also a paired CNN vs CNN + LSTM comparison with McNemar's exact test, the most confident mistakes, and a searchable list of every video.
- **Training:** loss, validation ROC-AUC and precision/recall/F1 per epoch, with the selected checkpoint marked.
- **Data:** split sizes per dataset and class, the split protocol and the data sources.
- **Try it:** analyse your own image or video.

**Analyse** scores an uploaded JPG, PNG or MP4 the same way as the evaluation: the mean of every LSTM window score over the number of frames the model was tested with (64 frames, about 8 seconds, for Run 3), against the validation-selected threshold. It shows per-face scores and a timeline of window scores. A score within ±1.5 log-odds of the threshold gets an **Uncertain** verdict instead of a forced call. On the Run 3 test set, that band holds 6.5% of videos, which were right only 71.0% of the time; accuracy on the rest rises from 96.2% to 97.9%. On held-out videos, the dashboard's scores match the evaluation report's exactly.

**Compare every run on this file** scores the same upload with each saved run's own model, frame budget and threshold. When the file is named after a test video (`Deepfakes_009_027.mp4` for `Deepfakes/009_027`), the table also shows the known answer, whether each run got it right, and the score that run gave the video in its saved test report. The server keeps each model loaded after first use and loads the current one at startup, so an image takes about 0.15 s. A video takes a few seconds per run, longer for Run 1, which reads up to 256 frames.

## Reproduce the results

| Option | Where | Time | You need |
|---|---|---|---|
| A. Mixed datasets (Runs 2 and 3) | Free Kaggle T4 GPU | Three CPU preparation notebooks, then 5 h 53 min of training and evaluation (Run 3) | A phone-verified Kaggle account |
| B. FF++ Deepfakes only (Run 1) | Your Windows PC | About 4–7 h on an NVIDIA GPU, 2–3 days on a laptop CPU | About 80 GB of free disk and the dataset ZIPs |

### A. Kaggle, mixed datasets

The notebook uses three Kaggle datasets, mounted directly, so nothing is downloaded or uploaded:

| Kaggle dataset | Used |
|---|---|
| `xdxd003/ff-c23` (FaceForensics++ C23) | 1,000 real; Deepfakes, Face2Face, FaceSwap, NeuralTextures; FaceShifter test-split fakes as the unseen method |
| `reubensuju/celeb-df-v2` (Celeb-DF v2) | All 890 real, 2,500 sampled fakes |
| `pranay22077/dfdc-10` (DFDC parts 00–09) | All 2,512 real videos, each with one of its fakes |

The notebook runs four times. Parts 1 to 3 each prepare a third of the videos without a GPU and keep the face crops as notebook output; part 4 trains and evaluates from them.

1. On [kaggle.com](https://www.kaggle.com), create a notebook and import [`kaggle/frameguard-kaggle.ipynb`](kaggle/frameguard-kaggle.ipynb) (*File → Import Notebook*). Do this once for each of parts 1, 2 and 3, setting `PART` in the settings cell.
2. *Add Input*: the three datasets above.
3. *Settings*: **Accelerator → None**, **Internet → On**. Then **Save Version → Save & Run All (Commit)**. Each run continues with the browser closed, up to Kaggle's 12-hour limit.
4. When all three have succeeded, import the notebook a fourth time with `PART = 4`. *Add Input*: the outputs of the three part notebooks (the datasets are not needed). *Settings*: **Accelerator → GPU T4**, **Internet → On**. Save & Run All.
5. Download `frameguard-results.zip` from part 4's **Output** tab and unzip it into the project folder. If the log says `!!! EXPERIMENT FAILED`, the ZIP holds only what finished.

### B. Local, FF++ Deepfakes only

Windows 10 or 11. An NVIDIA GPU is optional but strongly recommended: on a laptop CPU, one spatial epoch takes about 4 hours.

**1. Set up the environment.** Run `setup.ps1` as in [Quick start](#quick-start). On a fresh machine it:

- installs Python 3.13 for the current user with winget if it is missing, and creates `.venv`;
- installs a CUDA build of PyTorch if it finds an NVIDIA GPU, otherwise the CPU build, then every other package at the versions in `requirements.lock.txt`;
- downloads the MediaPipe and YuNet face detectors and the ImageNet EfficientNet-B0 weights and checks their SHA-256 hashes;
- checks imports, the GPU and a model forward pass, then runs the unit tests.

Options: `-Cpu` forces the CPU build, `-CudaIndex cu130` picks another CUDA wheel index (the default `cu126` needs NVIDIA driver 528 or newer), and `-SkipTests` skips the tests.

**2. Add the datasets.** Put two ZIP files in `data/`:

| File | What FrameGuard reads | Size |
|---|---|---|
| `data/archive.zip` | FaceForensics++ C23: `FaceForensics++_C23/original/*.mp4` and `FaceForensics++_C23/Deepfakes/*.mp4` (other folders are ignored) | ~17.9 GB |
| `data/archive (1).zip` | Celeb-DF v2: `List_of_testing_videos.txt` at the ZIP root, plus `Celeb-real/`, `Celeb-synthesis/`, `YouTube-real/` | ~10.0 GB |

`--ffpp` and `--celeb` accept other locations, including already-extracted folders, which are used in place. Allow about 80 GB of free disk: 28 GB of ZIPs, 4.5 GB of extracted videos, 40 GB of face crops, plus features. The split is rebuilt from the ZIP contents with seed 42; `splits/reference-split.csv` records the original split, and the runner stops if the new one differs, which usually means a different dataset version.

**3. Run the experiment.**

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --device auto
```

It runs every stage in order: import, split check, face crops, spatial CNN, feature cache, LSTM, then internal and Celeb-DF evaluation. Live state is in `runs/experiment-status.json`, and the runner stops at the first failed stage. Keep the laptop plugged in and awake, because checkpoints are saved only at the end of each epoch.

| Option | Default | What it does |
|---|---|---|
| `--device auto\|cuda\|cpu` | `auto` | Where to train |
| `--epochs N` | 5 | Epochs for each training stage |
| `--batch-size N` | 8 | Use 32 on a GPU |
| `--frames-per-video N` | all crops | Spatial training draws N crops per video per epoch instead of every crop (~140 per video). `32` makes each epoch about 4× shorter |
| `--workers N` | 0 | Parallel data-loading processes; `4` keeps a GPU busy |
| `--amp auto\|on\|off` | `auto` | float16 mixed precision, on by default for CUDA |
| `--max-samples N` | 256 | Frames sampled per video during face preparation |
| `--data-dir PATH` | `data` | Where imported videos, crops and features go |
| `--resume` | off | Skip stages already marked completed in `runs/experiment-status.json` |

A fast GPU run: `--device cuda --batch-size 32 --frames-per-video 32 --workers 4`. Results land in `models/spatial.pt` and `models/temporal.pt` (with `.history.json` training logs), and in `runs/ffpp-test.json` and `runs/celeb-external.json`.

### Running the stages by hand

```powershell
# Import datasets and build the leakage-checked manifest
python -m frameguard import-archives data/archive.zip "data/archive (1).zip" data/imported --seed 42

# Detect, track and crop faces (up to 256 sampled frames per video)
python -m frameguard prepare data/imported/manifest.csv data/crops --detector models/blaze_face_short_range.tflite --max-samples 256

# Stage A: spatial CNN
python -m frameguard train spatial data/crops models/spatial.pt --epochs 5 --batch-size 8

# Stage B: cache features, then train the LSTM
python -m frameguard cache-features data/crops models/spatial.pt data/features
python -m frameguard train temporal data/features models/temporal.pt --checkpoint models/spatial.pt --epochs 5

# Evaluate on the internal test split and on Celeb-DF
python -m frameguard evaluate data/features models/temporal.pt runs/ffpp-test.json --split test
python -m frameguard evaluate data/features models/temporal.pt runs/celeb-external.json --split external
```

Add `--device cuda` to `train`, `cache-features` and `evaluate` to use the GPU. `train` also accepts `--frames-per-video`, `--workers`, `--amp`, `--augment` and `--sbi`; `prepare` accepts `--fallback models/face_detection_yunet_2023mar.onnx` for the YuNet fallback; and `import-archives` accepts ZIPs or extracted folders.

### Inference from the command line

```powershell
python -m frameguard predict photo.jpg models/temporal.pt runs/image.jsonl --detector models/blaze_face_short_range.tflite --heatmaps runs/heatmaps
python -m frameguard predict clip.mp4  models/temporal.pt runs/video.jsonl --detector models/blaze_face_short_range.tflite
python -m frameguard predict 0         models/temporal.pt runs/webcam.jsonl --detector models/blaze_face_short_range.tflite --webcam --duration 30
```

Each JSONL record holds per-face boxes, scores, the threshold, the mode (`spatial` or `temporal`), the window start and end, and timing. The webcam is used only while that command runs, and raw webcam video is never saved.

### Tests

```powershell
python -m unittest discover -s tests -v   # 53 tests
node tests/test_charts.cjs                # dashboard chart maths
```

## Project structure

```text
frameguard/
  __main__.py    command-line interface (python -m frameguard ...)
  archives.py    dataset import (ZIP or folder) and leakage-checked splitting
  assets.py      download and hash-check the pretrained assets
  indexing.py    FF++ / Celeb-DF indexing and manifest merging
  manifest.py    manifest schema and validation
  media.py       video decoding, BlazeFace and YuNet face detection
  temporal.py    IoU face tracking and sliding windows
  prepare.py     face-crop extraction, whole or in parts joined later
  data.py        datasets, balanced sampler, augmentation, self-blended images, feature caching
  model.py       EfficientNet-B0 + image head + LSTM + sequence head
  train.py       two-stage training and checkpoint selection
  evaluate.py    spatial vs temporal comparison on identical windows, robustness
  ablation.py    window-length and LSTM vs GRU ablation
  metrics.py     ROC-AUC, PR, F1, FPR, threshold selection
  infer.py       image / video / webcam prediction and Grad-CAM
  dashboard.py   local results server
dashboard/       static HTML/CSS/JS dashboard and chart maths
scripts/         experiment runner (run_experiment.py), paired run comparison (compare_runs.cjs)
splits/          reference train/val/test split from Run 1
kaggle/          Kaggle notebook for the mixed-dataset run
setup.ps1        one-step environment setup for a fresh Windows machine
tests/           unit tests (Python and Node)
```

## Limitations

- CNN + LSTM is an established architecture. The contribution is the trained and evaluated system and its spatial vs temporal comparison, not a new architecture.
- The LSTM adds little on in-domain data. In Run 3 both models reach ROC-AUC 0.990 overall, and the LSTM lifts F1 from 0.965 to 0.971. Its clearest gain was on Run 1's unseen dataset (ROC-AUC 0.684 → 0.715).
- A manipulation method it never saw is still mostly missed: Run 3 catches 34% of FaceShifter fakes. A "real" verdict on media from an unknown tool is weak evidence.
- The splits are project splits, not the official benchmark splits. Source videos are kept apart; people are kept apart only in Celeb-DF.
- Videos with more than one face are not scored: 287 of the 312 unscored Run 3 test videos.
- The scope is facial manipulation in images and video, not AI-generated media in general.
- Grad-CAM explains the CNN only. It is not a pixel-level manipulation mask and says nothing about the LSTM.
- No latency benchmark has been run, so no real-time claim is made.

Planned: a comparison with other architectures (MesoNet, ResNet-50, EfficientNet-B4) and score calibration.
