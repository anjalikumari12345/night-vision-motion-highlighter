# Night-Vision Motion Highlighter

Finds and highlights moving objects in dark, noisy video using classical image processing (Python + OpenCV). No training data and no GPU are needed, and it runs in real time on a laptop CPU.

**[Try the live demo](https://anjalikumari12345.github.io/night-vision-motion-highlighter/)**: runs in your browser on built-in scenes, an uploaded video or your webcam. Nothing to install.

![Input frame (left) and highlighted output (right), brightened 4x for display](results/demo_frame.png)

*Left: input frame. Right: output, with the moving region outlined in green and its edges in red. Both are brightened 4x here so they are visible on a web page.*

## Background

This is a re-implementation of the approach I worked on during my R&D internship at SciCept Advanced Technologies (May to July 2025). The original code and footage belong to the company, so this repository is written from scratch and is measured on generated low-light scenes with exact ground truth.

## How it works

| Step | Operation | Why |
|---|---|---|
| 1 | Grayscale + Gaussian blur | Motion does not need colour; blur removes sensor noise |
| 2 | CLAHE | Raises local contrast in dark areas, with a cap so noise is not amplified |
| 3 | Frame subtraction + threshold | Pixels that changed between frames are motion |
| 4 | Morphology (opening, then dilation) | Removes isolated noise pixels and fills gaps in the object |
| 5 | Edge detection inside the motion mask | Outlines the moving object |
| 6 | Overlay | Draws the result on the original frame |

Six edge detectors are implemented and can be switched with one flag: Sobel, Prewitt, Roberts, Laplacian, Canny, and Canny + Laplacian combined.

## Quick start

```bash
pip install -r requirements.txt

python run.py --demo out.mp4          # generated low-light scene
python run.py night.mp4 out.mp4       # your own video
python run.py 0 out.mp4 --show        # webcam, press q to stop

python -m pytest                      # 11 tests
python evaluate.py                    # reproduce the numbers below (takes a few minutes)
```

Useful flags: `--detector canny`, `--diff-thresh 15`, `--frame-gap 2`, `--clip-limit 2.0`.

## Results

Measured on three generated scene types: **wildlife** (small, slow, low-contrast object), **human** (larger, faster object) and **static** (no motion, so any detection is a false alarm). Parameters were tuned on one set of scenes and the numbers below are from a separate held-out set. Scores are pixel-level F1 of the motion mask against ground truth. Full output is in [results/metrics.json](results/metrics.json).

**Plain frame subtraction vs the full pipeline**

| | Wildlife F1 | Human F1 | Mean F1 | False-alarm pixels (static) |
|---|---|---|---|---|
| Frame subtraction only | 0.049 | 0.182 | 0.115 | 0.031% |
| Full pipeline, tuned | 0.474 | 0.615 | 0.544 | 0.008% |

**What each step contributes** (full pipeline with one step removed)

| Removed step | Mean F1 | False-alarm pixels |
|---|---|---|
| Nothing removed | 0.544 | 0.008% |
| Morphology | 0.470 | 0.027% |
| CLAHE | 0.304 | 0.000% |
| Blur | 0.271 | 3.617% |

Blur matters most: without it, CLAHE amplifies sensor noise and 3.6% of an empty scene is flagged as motion.

**Edge detector comparison** (edges of the moving object against its true outline, 2-pixel tolerance)

| Detector | Precision | Recall | F1 | Time per frame |
|---|---|---|---|---|
| Sobel | 0.885 | 0.977 | 0.929 | 0.88 ms |
| Prewitt | 0.885 | 0.977 | 0.929 | 0.83 ms |
| Canny | 0.966 | 0.888 | 0.925 | 0.49 ms |
| Canny + Laplacian | 0.494 | 0.976 | 0.656 | 0.97 ms |
| Laplacian | 0.458 | 0.972 | 0.623 | 0.65 ms |
| Roberts | 0.435 | 0.982 | 0.603 | 0.85 ms |

Canny gives the cleanest edges and is the fastest. Adding Laplacian raises recall but brings in noise edges, so it only helps where missing part of an outline costs more than extra clutter. Canny's usual thresholds (50/150) are too high for dark frames; 30/90 was selected on the tuning scenes. Timings are from one laptop and will differ on other machines.

## Web demo

The [live demo](https://anjalikumari12345.github.io/night-vision-motion-highlighter/) is the same pipeline written in JavaScript with OpenCV.js ([docs/pipeline.js](docs/pipeline.js)). All processing happens in the browser, so no video is uploaded anywhere. Every step can be switched off and every parameter changed while the video plays, which shows what each step contributes.

The numbers in the Results section come from the Python version.

## Limitations

- The numbers come from generated scenes. They show how the steps behave, not how the algorithm performs on any particular real camera.
- Frame subtraction assumes a fixed camera. A moving camera makes the whole frame look like motion.
- An object that stops moving disappears from the mask. Background subtraction (for example MOG2) would handle that.
- Slow objects are only partly detected, because their interior barely changes between frames. A larger `--frame-gap` helps.

## Project layout

```
nightvision/pipeline.py    the algorithm
nightvision/synthetic.py   generated test scenes with ground truth
run.py                     command-line tool
evaluate.py                tuning, ablation and edge-detector comparison
tests/                     unit tests
docs/                      web demo (GitHub Pages)
```
