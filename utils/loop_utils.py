import torch


import torch.nn.functional as F

import numpy as np

import warnings


from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
)


def cal_scores(logits, labels, num_classes, use_optimal_threshold=False):
    """Evaluate raw logits of shape (slides, classes) against integer slide labels."""

    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(np.asarray(logits))
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(np.asarray(labels))

    logits = logits.detach().cpu()
    labels = labels.detach().cpu()

    if torch.isnan(logits).any() or torch.isinf(logits).any():
        raise ValueError("Evaluation logits must be finite.")

    probs = F.softmax(logits, dim=1)

    y_true = labels.numpy().reshape(-1)
    y_probs = probs.numpy()

    optimal_threshold = 0.5
    if use_optimal_threshold and num_classes == 2:
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_probs[:, 1])

            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]

            y_pred = (y_probs[:, 1] >= optimal_threshold).astype(int)

        except Exception as e:
            print(f"[Warning] Optimal threshold search failed: {e}. Falling back to Argmax.")
            y_pred = torch.argmax(logits, dim=1).numpy()
    else:
        y_pred = torch.argmax(logits, dim=1).numpy()

    accuracy = accuracy_score(y_true, y_pred)

    try:
        if num_classes > 2:
            macro_auc = roc_auc_score(y_true, y_probs, average="macro", multi_class="ovr")
            micro_auc = roc_auc_score(y_true, y_probs, average="micro", multi_class="ovr")
            weighted_auc = roc_auc_score(y_true, y_probs, average="weighted", multi_class="ovr")
        else:
            macro_auc = roc_auc_score(y_true, y_probs[:, 1])
            weighted_auc = micro_auc = macro_auc
    except ValueError as e:
        warnings.warn(f"AUC is undefined for this evaluation split: {e}", RuntimeWarning)
        macro_auc = micro_auc = weighted_auc = float("nan")

    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    weighted_recall = recall_score(y_true, y_pred, average="weighted")
    weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    macro_recall = recall_score(y_true, y_pred, average="macro")
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)

    micro_f1 = f1_score(y_true, y_pred, average="micro")
    micro_recall = recall_score(y_true, y_pred, average="micro")
    micro_precision = precision_score(y_true, y_pred, average="micro", zero_division=0)

    baccuracy = balanced_accuracy_score(y_true, y_pred)
    quadratic_kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    linear_kappa = cohen_kappa_score(y_true, y_pred, weights="linear")
    confusion_mat = confusion_matrix(y_true, y_pred)

    metrics = {
        "acc": accuracy,
        "bacc": baccuracy,
        "macro_auc": macro_auc,
        "micro_auc": micro_auc,
        "weighted_auc": weighted_auc,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
        "macro_recall": macro_recall,
        "micro_recall": micro_recall,
        "weighted_recall": weighted_recall,
        "macro_pre": macro_precision,
        "micro_pre": micro_precision,
        "weighted_pre": weighted_precision,
        "quadratic_kappa": quadratic_kappa,
        "linear_kappa": linear_kappa,
        "confusion_mat": confusion_mat,
    }

    return metrics


def hero_mil_val_loop(device, num_classes, model, loader, criterion, use_optimal_threshold=False):
    """Evaluate final-stage logits with one slide per batch."""
    model.eval()
    val_loss_log = 0
    labels, preds = [], []

    with torch.no_grad():
        for i, data in enumerate(loader):
            bag = data[0].to(device).float()
            label = data[1].long().to(device)
            output = model(bag)
            logits_final = output["logits_final"]

            val_loss = criterion(logits_final, label)
            val_loss_log += val_loss.item()

            preds.append(logits_final.squeeze(0).cpu().numpy())
            labels.append(label.cpu().numpy())

    val_loss_log /= len(loader)

    val_metrics = cal_scores(
        preds, labels, num_classes, use_optimal_threshold=use_optimal_threshold
    )
    return val_loss_log, val_metrics
