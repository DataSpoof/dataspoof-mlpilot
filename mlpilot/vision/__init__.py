"""MLPilot Vision: an image dataset goes in; understanding, problems, a recommended task and model,
training, evaluation, explanations, deployment and monitoring come out.

    import mlpilot
    ds = mlpilot.vision.load("./images")                  # folder / glob / list / URLs / DataFrame / COCO ...
    report = ds.analyze()                                 # readiness report: quality, duplicates, clusters,
    print(report.summary())                               # outliers, label problems, content, leakage
    mlpilot.vision.recommend(ds)                          # task + model suggestions
    auto = mlpilot.vision.AutoCV(task="auto", backbone="auto", accelerator="auto").fit(ds)
    auto.explain(ds.items[:4], method="gradcam"); auto.export("model.onnx")

Everything runs on a CPU with no extra installs (hand-crafted embeddings, OpenCV / NumPy algorithms,
MLPilot AutoML); PyTorch / torchvision / timm / transformers / ultralytics / ONNX Runtime are used
when installed (``pip install "dataspoof-mlpilot[vision-models]"``).

Modules
-------
dataset        load, ImageDataset, analyze -> DatasetReport, versioning (commit / diff_versions)
intelligence   complexity, objects, background, composition, watermark, orientation, synthetic,
               cluster_images, find_outliers, ImageIndex, analyze_content
encoders       ImageEncoder (handcrafted / ResNet / EfficientNet / ConvNeXt / ViT / Swin / CLIP / SigLIP /
               DINOv2 / MAE / timm / ONNX)
models         VisionClassifier (transfer learning, fine-tuning, layer-wise LR, AMP, DDP, checkpoints),
               OnnxClassifier, distill, tune_classifier
tasks          ObjectDetector, Segmenter, PoseEstimator, read_text, ocr_table, ZeroShotClassifier,
               ImageTextIndex, caption, ask, train_detector, train_segmenter, unet
annotations    AnnotationSet (COCO / YOLO / VOC / LabelMe), validate_annotations, label_consensus,
               select_for_labeling, pseudo_label, auto_label, ReviewQueue, annotation_tool
transforms     super_resolve, deblur, inpaint, remove_background, alpha_matte, correct_perspective, undistort,
               normalize_color, fourier_domain_adaptation, mixup, cutmix, random_erasing, mosaic, tta_predict
evaluation     classification_report, calibration, detection_metrics (mAP), segmentation_metrics (IoU / Dice),
               slice_metrics, bias_report, ood_scores, error_gallery, adversarial_robustness
explain        gradcam, saliency, occlusion_map, overlay, explain
curation       plan_curation -> CurationPlan (apply only after approval)
leakage        detect_leakage, leakage_groups, leakage_safe_split
drift          ImageDriftMonitor, image_drift
autocv         recommend, AutoCV
"""

from .annotations import (AnnotationSet, Box, ImageAnnotation, Polygon, ReviewQueue, annotation_tool, auto_label,
                          fleiss_kappa, k_center_greedy, label_consensus, mask_to_polygon, pseudo_label,
                          select_for_labeling, uncertainty, validate_annotations)
from .autocv import AutoCV, recommend
from .backbones import create_backbone, list_backbones
from .curation import CurationPlan, plan_curation
from .dataset import DatasetReport, ImageDataset, analyze_dataset, copy_dataset, diff_versions, load
from .drift import ImageDriftMonitor, ImageDriftReport, image_drift
from .encoders import ImageEncoder, embed_images, handcrafted_vectors
from .evaluation import (ClassificationReport, adversarial_robustness, apply_temperature, bias_report, box_iou,
                         classification_report, condition_slices, detection_metrics, error_gallery,
                         expected_calibration_error, fit_temperature, mask_iou, ood_scores, ood_threshold,
                         segmentation_metrics, slice_metrics)
from .explain import Explanation, explain, gradcam, occlusion_map, overlay, saliency
from .intelligence import (ClusterResult, ImageIndex, analyze_content, background_analysis, cluster_images,
                           complexity_score, composition_analysis, detect_orientation, detect_watermark,
                           estimate_object_count, find_outliers, horizon_tilt, repeated_overlay, saliency_map,
                           synthetic_likelihood)
from .leakage import LeakageReport, detect_leakage, leakage_groups, leakage_safe_split
from .models import OnnxClassifier, VisionClassifier, distill, tune_classifier
from .tasks import (Detection, ImageTextIndex, ObjectDetector, PoseEstimator, Segmenter, ZeroShotClassifier, ask,
                    caption, detections_frame, draw_detections, mask_overlay, ocr_table, read_text, train_detector,
                    train_segmenter, unet)
from .transforms import (albumentations_pipeline, alpha_matte, correct_perspective, cutmix, deblur,
                         find_quadrilateral, fourier_domain_adaptation, inpaint, kornia_pipeline, mixup, mosaic,
                         normalize_color, random_erasing, remove_background, super_resolve, tta_predict, undistort)

__all__ = [n for n in dir() if not n.startswith("_")]
