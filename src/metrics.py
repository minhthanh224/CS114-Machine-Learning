from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.dataset import CLASSES


def _to_numpy(arr: Any) -> np.ndarray:
    """Chuyển đổi torch.Tensor / list / np.ndarray về mảng numpy 1D hoặc 2D."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr)


def compute_metrics(
    y_true: Any,
    y_pred: Any,
    class_names: Sequence[str] = CLASSES,
    y_proba: Any = None,
) -> dict[str, Any]:
    """Tính bộ chỉ số đánh giá chuẩn cho cả Deep Learning (PyTorch) và ML truyền thống (sklearn).

    Args:
        y_true: Nhãn thật dạng integer index (shape: [N]).
        y_pred: Nhãn dự đoán dạng integer index (shape: [N]).
        class_names: Danh sách tên lớp theo đúng thứ tự index 0..C-1.
        y_proba: (Tùy chọn) Xác suất dự đoán shape [N, C] để tính Macro ROC-AUC (OvR).
    """
    y_t = _to_numpy(y_true).astype(int).ravel()
    y_p = _to_numpy(y_pred).astype(int).ravel()
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_t, y_p))
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_t, y_p, labels=labels, zero_division=0
    )

    macro_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0)
    )
    macro_precision = float(np.mean(prec_c))
    macro_recall = float(np.mean(rec_c))

    macro_roc_auc: float | None = None
    if y_proba is not None:
        probs = _to_numpy(y_proba).astype(np.float64)
        if probs.ndim == 2 and probs.shape[1] == num_classes:
            try:
                # Chuẩn hóa nhẹ hàng tổng = 1 phòng sai số dấu phẩy động
                row_sums = probs.sum(axis=1, keepdims=True)
                if np.all(row_sums > 0):
                    probs = probs / row_sums
                macro_roc_auc = float(
                    roc_auc_score(
                        y_t, probs, labels=labels, multi_class="ovr", average="macro"
                    )
                )
            except ValueError:
                macro_roc_auc = None

    cm = confusion_matrix(y_t, y_p, labels=labels)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "precision": round(float(prec_c[idx]), 4),
            "recall": round(float(rec_c[idx]), 4),
            "f1": round(float(f1_c[idx]), 4),
            "support": int(sup_c[idx]),
        }

    return {
        "num_samples": int(len(y_t)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(macro_roc_auc, 4) if macro_roc_auc is not None else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_metrics_report(metrics: dict[str, Any]) -> str:
    """Định dạng bảng kết quả gọn gàng để in ra console hoặc ghi vào train.log."""
    lines = [
        f"Samples         : {metrics.get('num_samples', 0)}",
        f"Accuracy        : {metrics['accuracy']:.4f}",
        f"Macro F1        : {metrics['macro_f1']:.4f}",
        f"Macro Recall    : {metrics['macro_recall']:.4f}",
        f"Macro Precision : {metrics['macro_precision']:.4f}",
        f"Weighted F1     : {metrics['weighted_f1']:.4f}",
    ]
    if metrics.get("macro_roc_auc") is not None:
        lines.append(f"Macro ROC-AUC   : {metrics['macro_roc_auc']:.4f}")

    lines.append("")
    lines.append(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>9}")
    lines.append("-" * 61)
    for cls_name, vals in metrics.get("per_class", {}).items():
        lines.append(
            f"{cls_name:<18} {vals['precision']:>10.4f} {vals['recall']:>10.4f} "
            f"{vals['f1']:>10.4f} {vals['support']:>9d}"
        )
    return "\n".join(lines)


def save_confusion_matrix(
    y_true: Any,
    y_pred: Any,
    class_names: Sequence[str] = CLASSES,
    save_path: str | Path = "confusion_matrix.png",
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> Path:
    """Vẽ và lưu ma trận nhầm lẫn kèm cả số lượng thực tế lẫn % theo hàng."""
    import matplotlib.pyplot as plt

    y_t = _to_numpy(y_true).astype(int).ravel()
    y_p = _to_numpy(y_pred).astype(int).ravel()
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_t, y_p, labels=labels)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    ) * 100.0

    display_mat = cm_pct if normalize else cm.astype(np.float64)

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(display_mat, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ theo lớp thật (%)" if normalize else "Số lượng mẫu")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = display_mat.max() * 0.55 if display_mat.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if display_mat[i, j] > thresh else "#0F172A"
            cell_txt = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" if normalize else f"{cm[i, j]}"
            ax.text(
                j,
                i,
                cell_txt,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
            )

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_learning_curves(
    history: str | Path | list[dict[str, Any]],
    save_path: str | Path = "learning_curves.png",
    title: str = "Learning Curves",
) -> Path:
    """Vẽ biểu đồ Loss và Validation Macro-F1 / Accuracy từ history.csv hoặc list[dict]."""
    import matplotlib.pyplot as plt

    if isinstance(history, (str, Path)):
        with open(history, mode="r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        records: list[dict[str, float]] = []
        for row in rows:
            parsed: dict[str, float] = {}
            for k, v in row.items():
                if v not in (None, ""):
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        pass
            records.append(parsed)
    else:
        records = history

    if not records:
        raise ValueError("History rỗng, không thể vẽ Learning Curves.")

    epochs = [r.get("epoch", idx + 1) for idx, r in enumerate(records)]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Subplot 1: Loss
    ax = axes[0]
    if any("train_loss" in r for r in records):
        ax.plot(epochs, [r.get("train_loss", np.nan) for r in records], marker="o", label="Train Loss")
    if any("val_loss" in r for r in records):
        ax.plot(epochs, [r.get("val_loss", np.nan) for r in records], marker="s", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train vs Val Loss", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()

    # Subplot 2: Macro-F1 & Accuracy
    ax = axes[1]
    if any("val_macro_f1" in r for r in records):
        ax.plot(
            epochs,
            [r.get("val_macro_f1", np.nan) for r in records],
            marker="o",
            linewidth=2.0,
            label="Val Macro-F1",
        )
    if any("train_macro_f1" in r for r in records):
        ax.plot(
            epochs,
            [r.get("train_macro_f1", np.nan) for r in records],
            marker="^",
            linestyle="--",
            label="Train Macro-F1",
        )
    if any("val_acc" in r for r in records):
        ax.plot(
            epochs,
            [r.get("val_acc", np.nan) for r in records],
            marker="s",
            alpha=0.8,
            label="Val Accuracy",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Macro-F1 & Accuracy", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def measure_inference_time(
    model: Any,
    sample_input: Any,
    device: str | Any | None = None,
    warmup: int = 10,
    n_runs: int = 50,
) -> dict[str, float]:
    """Đo thời gian suy luận trung bình (ms / mẫu) cho cả PyTorch nn.Module lẫn sklearn."""
    is_torch = hasattr(model, "eval") and hasattr(model, "parameters")

    if is_torch:
        import torch

        if device is None:
            device = next(model.parameters()).device
        dev = torch.device(device)
        model.eval()
        x = sample_input.to(dev)
        batch_size = int(x.shape[0]) if x.ndim >= 1 else 1

        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            times_ms: list[float] = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = model(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0 / batch_size)
    else:
        x_np = _to_numpy(sample_input)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        batch_size = int(x_np.shape[0])

        for _ in range(min(warmup, 5)):
            _ = model.predict(x_np)

        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model.predict(x_np)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0 / batch_size)

    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    fps = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "fps": round(fps, 1),
    }


def get_checkpoint_size_mb(ckpt_path: str | Path) -> float:
    """Trả về dung lượng file checkpoint tính theo MB."""
    p = Path(ckpt_path)
    if not p.exists():
        return 0.0
    return round(p.stat().st_size / (1024.0 * 1024.0), 2)
