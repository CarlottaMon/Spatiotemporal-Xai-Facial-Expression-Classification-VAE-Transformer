"""
Core utilities for model evaluation and result export

Workflow:
- Set deterministic random seeds for evaluation
- Run inference over an evaluation data loader
- Support binary one-logit and two-logit classifier outputs
- Compute:
  - mean loss
  - accuracy
  - Macro-F1
  - confusion matrix
  - prediction-confidence statistics
- Store per-sample predictions, probabilities, logits, and identifiers
- Separate correct and incorrect predictions for error analysis
- Save metrics, predictions, and error-analysis results as JSON
- Print a compact evaluation summary including relevant model metadata

This module contains the shared evaluation logic used by evaluate.py
"""

import json
from pathlib import Path

import torch
import numpy as np
import random
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


CLASS_NAMES = {
    0: "pain",
    1: "disgust",
}



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



@torch.no_grad()
def run_evaluation(model, loader, criterion, device, encoder_state, num_classes):
    model.eval()


    loss_sum = 0.0
    n_batches = 0


    all_y_true = []
    all_y_pred = []
    all_probs = []
    all_logits = []
    all_video_ids = []


    for batch in loader:
        if len(batch) == 4:
            x, y, mask, video_ids = batch
        elif len(batch) == 3:
            x, y, mask = batch
            video_ids = None
        else:
            raise ValueError(f"Unexpected batch format with length {len(batch)}")


        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)


        logits = model(x, mask=mask)


        if num_classes == 1:
            y = y.float().unsqueeze(1).to(device, non_blocking=True)
            loss = criterion(logits, y)
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs > 0.5).long()
            y_long = y.long().squeeze(1)
            logits_out = logits.squeeze(1)
        else:
            y_squeezed = y.long().squeeze(1) if y.dim() > 1 else y.long()
            y_squeezed = y_squeezed.to(device, non_blocking=True)
            loss = criterion(logits, y_squeezed)
            preds = logits.argmax(dim=1)
            y_long = y_squeezed
            probs = torch.softmax(logits, dim=1)[:, 1]
            logits_out = logits


        loss_sum += loss.item()
        n_batches += 1


        all_y_true.extend(y_long.cpu().tolist())
        all_y_pred.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())
        all_logits.extend(logits_out.cpu().tolist())
        if video_ids is None:
            all_video_ids.extend([None] * len(y_long))
        else:
            all_video_ids.extend(video_ids)


    mean_loss = loss_sum / n_batches
    acc = accuracy_score(all_y_true, all_y_pred)
    f1_macro = f1_score(all_y_true, all_y_pred, average="macro")
    cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])


    samples = []


    for i, (vid, yt, yp, logit, prob) in enumerate(
        zip(all_video_ids, all_y_true, all_y_pred, all_logits, all_probs)
    ):
        if num_classes == 1:
            prob_pain = 1.0 - prob
            prob_disgust = prob
            logit_val = logit
            logit_margin = abs(logit_val)
        else:
            logit_val = logit[1] if isinstance(logit, list) else logit
            prob_disgust = prob
            prob_pain = 1.0 - prob
            logit_margin = abs(logit_val)


        pred_confidence = max(prob_pain, prob_disgust)
        confidence_margin = abs(prob_pain - prob_disgust)


        entry = {
            "y_true": yt,
            "y_true_name": CLASS_NAMES.get(yt, str(yt)),
            "y_pred": yp,
            "y_pred_name": CLASS_NAMES.get(yp, str(yp)),
            "correct": yt == yp,
            "logits": logit_val,
            "probs": prob_disgust,
            "pred_confidence": pred_confidence,
            "prob_pain": prob_pain,
            "prob_disgust": prob_disgust,
            "logit_margin": logit_margin,
            "confidence_margin": confidence_margin,
        }


        if vid is None:
            entry["sample_id"] = i
        else:
            entry["video_id"] = vid
            entry["subject_id"] = str(vid).split("_")[0]


        samples.append(entry)


    confidences = [s["pred_confidence"] for s in samples]
    correct_confidences = [s["pred_confidence"] for s in samples if s["correct"]]
    wrong_confidences = [s["pred_confidence"] for s in samples if not s["correct"]]


    results = {
        "loss": mean_loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "mean_pred_confidence": float(np.mean(confidences)) if confidences else None,
        "mean_confidence_correct": float(np.mean(correct_confidences)) if correct_confidences else None,
        "mean_confidence_wrong": float(np.mean(wrong_confidences)) if wrong_confidences else None,
        "samples": samples,
    }


    return results


def build_error_analysis(samples):
    error_analysis = {
        "correct_pain": [],
        "correct_disgust": [],
        "wrong_as_pain": [],
        "wrong_as_disgust": [],
    }


    for s in samples:
        yt = s["y_true"]
        yp = s["y_pred"]


        entry = {
            "y_true": s["y_true_name"],
            "y_pred": s["y_pred_name"],
            "logits": s["logits"],
            "probs": s["probs"],
            "pred_confidence": s["pred_confidence"],
            "prob_pain": s["prob_pain"],
            "prob_disgust": s["prob_disgust"],
            "logit_margin": s["logit_margin"],
            "confidence_margin": s["confidence_margin"],
        }


        if "video_id" in s:
            entry["video_id"] = s["video_id"]


        if "subject_id" in s:
            entry["subject_id"] = s["subject_id"]


        if "sample_id" in s:
            entry["sample_id"] = s["sample_id"]


        if yt == yp == 0:
            error_analysis["correct_pain"].append(entry)
        elif yt == yp == 1:
            error_analysis["correct_disgust"].append(entry)
        elif yp == 0:
            error_analysis["wrong_as_pain"].append(entry)
        elif yp == 1:
            error_analysis["wrong_as_disgust"].append(entry)


    return error_analysis



def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)



def save_results_in_json(results, out_dir, split_name="test", metadata=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


    metrics = {
        "loss": results["loss"],
        "accuracy": results["accuracy"],
        "f1_macro": results["f1_macro"],
        "confusion_matrix": results["confusion_matrix"],
        "mean_pred_confidence": results["mean_pred_confidence"],
        "mean_confidence_correct": results["mean_confidence_correct"],
        "mean_confidence_wrong": results["mean_confidence_wrong"],
    }


    if metadata is not None:
        metrics.update(metadata)


    error_analysis = build_error_analysis(results["samples"])


    save_json(metrics, out_dir / f"{split_name}_metrics.json")
    save_json(results["samples"], out_dir / f"{split_name}_predictions.json")
    save_json(error_analysis, out_dir / f"{split_name}_error_analysis.json")



def print_summary(results, split_name="test", metadata=None):
    print(f"\n=== {split_name.upper()} RESULTS ===")
    print(f"Loss      : {results['loss']:.4f}")
    print(f"Accuracy  : {results['accuracy']:.4f}")
    print(f"Macro-F1  : {results['f1_macro']:.4f}")
    print(f"Mean conf : {results['mean_pred_confidence']:.4f}" if results["mean_pred_confidence"] is not None else "Mean conf : None")
    print(f"Conf corr : {results['mean_confidence_correct']:.4f}" if results["mean_confidence_correct"] is not None else "Conf corr : None")
    print(f"Conf wrong: {results['mean_confidence_wrong']:.4f}" if results["mean_confidence_wrong"] is not None else "Conf wrong: None")


    if metadata is not None:
        print(f"VAE base        : {metadata.get('vae_base')}")
        print(f"Encoder state   : {metadata.get('encoder_state')}")
        print(f"Feature type    : {metadata.get('feature_type')}")
        print(f"Frames/video    : {metadata.get('frames_per_video')}")
        print(f"Pooling         : {metadata.get('pooling')}")
        print(f"Head layers     : {metadata.get('head_layers')}")
        print(f"Unfrozen layers : {metadata.get('unfrozen_layers')}")
        print(f"Best epoch      : {metadata.get('best_epoch')}")
        print(f"Stopped epoch   : {metadata.get('stopped_epoch')}")


    print("Confusion Matrix:")
    for row in results["confusion_matrix"]:
        print(row)


