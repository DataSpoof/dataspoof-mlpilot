# Vision engine: from an image folder to a monitored model

`mlpilot.vision` does the whole job. You upload an image dataset, and MLPilot:

1. understands it and finds its problems;
2. recommends the task and selects the model;
3. prepares the data and trains;
4. evaluates, explains, deploys and monitors.

The core runs on a CPU with no extra installs: hand-crafted embeddings, NumPy / OpenCV algorithms and
MLPilot AutoML. These libraries are used when installed:

- PyTorch, torchvision and timm
- Hugging Face transformers: CLIP, SigLIP, DINOv2, SAM, BLIP, OWL-ViT, RT-DETR
- Ultralytics YOLO
- ONNX Runtime

```bash
pip install "dataspoof-mlpilot[vision]"          # CPU core (Pillow, OpenCV)
pip install "dataspoof-mlpilot[vision-models]"   # + PyTorch, torchvision, timm, transformers, ONNX Runtime
pip install "dataspoof-mlpilot[yolo]"            # + Ultralytics YOLO (AGPL-3.0)
```

```python
import mlpilot

ds = mlpilot.vision.load("./images")         # root/<class>/*.jpg or root/<train|val|test>/<class>/*.jpg
report = ds.analyze()                        # the readiness report
print(report.summary())
mlpilot.vision.recommend(ds)                 # {'task': 'classification', 'model': ..., 'why': ..., 'notes': [...]}

auto = mlpilot.vision.AutoCV(task="auto", backbone="auto", accelerator="auto").fit(ds)
print(auto.summary())                        # leaderboard of candidates
auto.explain(ds.items[:4], method="gradcam")
auto.export("model.onnx")
```

## 1. Load

`load` accepts:

- a folder, a glob, or a list of paths, URLs or PIL images;
- a DataFrame or CSV with an image column (plus label and split columns);
- annotations: a COCO JSON file, or a YOLO, Pascal VOC or LabelMe folder.

Labels come from class folders, and splits from `train/`, `val/` and `test/` folders.

## 2. Dataset intelligence

`ds.analyze()` returns a `DatasetReport` with a 0-100 **readiness** score, a summary and the
recommendation. It covers:

| Area | What it finds |
|---|---|
| Quality | Unreadable files, exact and near duplicates, tiny, dark, over-exposed or blurry images, odd aspect ratios, mixed colour modes, class imbalance |
| Content | Visual complexity, estimated object count, background (plain / simple / cluttered), composition (subject cut off, off-centre, tight framing, tilted horizon), watermarks and repeated overlays, rotated images, AI-generation likelihood |
| Semantics | Visual clusters (k chosen automatically), outliers, semantic duplicates |
| Labels | Images whose label disagrees with their visual neighbours; near-identical images with different labels |
| Capture conditions | Fog, rain, snow, low light, glare, blur, noise, JPEG artefacts |
| Leakage | Duplicates, video clips, cameras or subjects shared between train, val and test |

The synthetic-image score is an estimate from metadata and spectral cues, not proof.

Each part is also a function:

- `complexity_score`, `estimate_object_count`, `background_analysis`, `composition_analysis`
- `detect_watermark`, `repeated_overlay`, `detect_orientation`, `synthetic_likelihood`
- `cluster_images`, `find_outliers`, `ImageIndex(images).search(query)`

`report.save_html("report.html")` writes a shareable page.

## 3. Embeddings and backbones

```python
enc = mlpilot.vision.ImageEncoder("dinov2", device="auto", cache_dir=".emb")   # GPU when available
vectors = enc.encode("./images")
```

| Family | Models |
|---|---|
| CNN | `resnet18/50`, `efficientnet_b0..b7`, `mobilenet_v3_small/large`, `convnext_tiny`, `regnet_*` |
| Transformers | `vit_b_16`, `swin_t`, any `timm:<name>` |
| Vision-language | `clip`, `siglip` |
| Self-supervised | `dinov2`, `mae` |
| Lightweight | `mobilenet`, `efficientnet-lite` |
| No PyTorch | `handcrafted` (CPU), `onnx:<path>` |

## 4. Models: transfer learning and fine-tuning

```python
clf = mlpilot.vision.VisionClassifier(
    "convnext_tiny", epochs=15,
    freeze_epochs=2,            # train the new head first, then unfreeze (transfer learning)
    backbone_lr=0.1, layer_decay=0.75,   # layer-wise learning rates
    precision="auto",           # fp16 mixed precision on CUDA
    mixup=0.2, cutmix=1.0, random_erasing=0.25, label_smoothing=0.1,
    checkpoint_dir="ckpt", resume=True,  # checkpoints every epoch
).fit(ds)
clf.evaluate(test_images, test_labels)
clf.export("model.onnx")                # ONNX Runtime serving: OnnxClassifier("model.onnx")
```

- Multi-GPU: run the same script under `torchrun --nproc_per_node=N`. DistributedDataParallel is
  picked up from the environment.
- `tune_classifier`: Optuna hyperparameter search.
- `distill(teacher, images, student="mobilenet_v3_small")`: train a small student model from a large one.
- `.quantize()`: dynamic int8 quantization.
- Multilabel: give a list of labels per image.

## 5. Computer-vision tasks

| Task | API |
|---|---|
| Object detection | `ObjectDetector("fasterrcnn_mobilenet" / "retinanet" / "ssdlite" / "yolo11n" / "rtdetr")` |
| Open-vocabulary detection | `ObjectDetector("owlv2", classes=["red car", "person with umbrella"])` |
| Semantic segmentation | `Segmenter("deeplabv3" / "lraspp" / "fcn" / "segformer" / "unet")` |
| Instance segmentation | `Segmenter("maskrcnn" / "yolo11n-seg")` |
| Promptable segmentation | `Segmenter("sam" / "sam2").segment(img, points=[[x, y]])` |
| Pose estimation | `PoseEstimator("keypointrcnn" / "yolo11n-pose")`: 17 COCO keypoints |
| OCR with layout | `read_text(img)`: lines, blocks in reading order; `ocr_table`; `handwriting=True` (TrOCR) |
| Zero-shot / multilabel | `ZeroShotClassifier("clip").classify(images, ["cat", "dog"], multi_label=True)` |
| Image-text search | `ImageTextIndex(images).search("a red car at night")` |
| Captioning / VQA | `caption(images)`, `ask(image, "how many people?")` |
| Training | `train_detector(images, annotations)`, `train_segmenter(images, masks, model="unet")` |

## 6. Annotation

- **Formats:** `AnnotationSet` holds image labels, boxes and polygons. It reads and writes COCO,
  YOLO, Pascal VOC and LabelMe.
- **Annotation tool:** `annotation_tool(images, "label.html", classes=[...], drafts=auto_label(...))`
  writes a self-contained page to draw boxes and polygons, set labels, review model drafts and
  **Export COCO**.
- **Validation:** `validate_annotations` finds boxes out of bounds, empty or tiny boxes, unknown
  classes, duplicate boxes and conflicting labels.
- **Draft labels:** `auto_label` (any detector, including open-vocabulary) and `pseudo_label`
  (a confident classifier).
- **Active learning:** `select_for_labeling` picks images by uncertainty, diversity or both.
- **Consensus:** `label_consensus` merges several annotators (majority labels, Fleiss' kappa,
  IoU-matched boxes).
- **Human review:** `ReviewQueue` lets reviewers approve, correct or reject drafts, saved as JSON.

## 7. Preparation and augmentation

| Group | Functions |
|---|---|
| Restoration | `super_resolve`, `deblur` (Wiener / Richardson-Lucy), `inpaint`, `remove_background`, `alpha_matte`, `correct_perspective`, `undistort` |
| Colour | `normalize_color` (grey-world, Reinhard, histogram), `fourier_domain_adaptation` |
| Augmentation | `mixup`, `cutmix`, `random_erasing`, `mosaic` (boxes follow) |
| Test-time | `tta_predict` |
| Library adapters | `albumentations_pipeline`, `kornia_pipeline` |

Hard capture conditions live in `mlpilot.media`: fog, rain, low light, glare, blur and noise detection,
simulation and removal.

## 8. Evaluation and explainability

- **Classification:** `classification_report` gives per-class precision, recall and F1, the confusion
  matrix, ROC-AUC, PR-AUC, top-k accuracy and ECE. Calibrate confidences with `fit_temperature`.
- **Detection:** `detection_metrics` gives mAP@0.5, mAP@[.5:.95] and per-class AP.
- **Segmentation:** `segmentation_metrics` gives IoU, mIoU, Dice and pixel accuracy.
- **Slices and bias:** `slice_metrics` with `condition_slices`, and `bias_report`.
- **Out-of-distribution:** `ood_scores` (max-softmax, energy, k-NN, Mahalanobis).
- **Errors and attacks:** `error_gallery` writes an HTML page of mistakes; `adversarial_robustness`
  runs FGSM / PGD, or black-box tests for any model.
- **Explanations:** `explain(model, images, method="gradcam" | "saliency" | "smoothgrad" | "occlusion")`.
  Occlusion works with any model, including CPU AutoML.

## 9. Curation, leakage, versioning, drift

- **Curation:** `plan = ds.curate()` proposes removals, relabels and class balancing. Nothing changes
  until `plan.apply(approved=True, out="curated")`, which copies into a new folder and writes a log.
- **Leakage:** `ds.leakage()` and `detect_leakage({...})` find leaks between splits;
  `leakage_safe_split` splits by duplicate, clip and subject groups.
- **Versioning:** `ds.commit("data_repo", "pets")` records files, labels, splits and annotations;
  `diff_versions(repo, "pets", 1, 2)` shows what changed.
- **Drift:** `ImageDriftMonitor(train_images).check(live_images)` checks brightness, contrast,
  sharpness, colour, resolution, capture conditions, embeddings, visual clusters and named concepts.
