from __future__ import annotations

import argparse
from contextlib import nullcontext
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.dataset import CLASSES, get_dataloaders, prepare_splits
from src.logger import ExperimentLogger
from src.metrics import (
    compute_metrics,
    format_metrics_report,
    get_checkpoint_size_mb,
    measure_inference_time,
    save_confusion_matrix,
    save_learning_curves,
)
from src.model import (
    ALL_MODELS,
    MODELS,
    TRADITIONAL_MODELS,
    build_model,
    build_traditional_model,
    count_parameters,
    extract_image_features,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện & đánh giá mô hình chẩn đoán X-quang ngực (Deep Learning & ML truyền thống)."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=ALL_MODELS,
        help=f"Tên mô hình: {ALL_MODELS}",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Tên run để đặt thư mục trong outputs/ (mặc định tự sinh từ tên model & cấu hình).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/COVID-19_Radiography_Dataset",
        help="Đường dẫn thư mục dữ liệu gốc (COVID-19_Radiography_Dataset) hoặc thư mục train/val/test.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Thư mục gốc lưu log, biểu đồ, checkpoint và summary_results.csv.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deduplicate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động lọc 227 ảnh trùng SHA-256 + thị giác trước khi chia tập.",
    )
    parser.add_argument(
        "--group-near-dups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gom các cụm ảnh gần giống / ảnh lật vào cùng 1 tập để đảm bảo 0% Data Leakage.",
    )

    # Tham số Deep Learning (CustomCNN / ResNet50 / DenseNet121)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=6, help="Số epoch Early Stopping theo Val Macro-F1.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Dùng trọng số Pre-trained ImageNet (áp dụng cho resnet50 / densenet121).",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Đóng băng backbone khi dùng pretrained.",
    )
    parser.add_argument(
        "--aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật/tắt Online Data Augmentation trên tập Train.",
    )
    parser.add_argument(
        "--color-jitter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bật/tắt ColorJitter nhẹ khi Augmentation (mặc định tắt để giữ nguyên độ mờ phổi).",
    )
    parser.add_argument(
        "--class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật/tắt class_weight trong CrossEntropyLoss để xử lý lệch lớp.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật Mixed Precision FP16 khi chạy trên GPU CUDA.",
    )

    # Tham số ML truyền thống (KNN / SVM / Random Forest / Logistic Regression)
    parser.add_argument(
        "--feature-method",
        type=str,
        default="hog",
        choices=["hog", "flatten", "hog_histogram"],
        help="Phương pháp trích đặc trưng ảnh cho mô hình truyền thống.",
    )
    parser.add_argument(
        "--feature-img-size",
        type=int,
        default=64,
        help="Kích thước ảnh resize khi trích đặc trưng ML truyền thống.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=128,
        help="Số chiều PCA sau StandardScaler (đặt 0 để tắt PCA).",
    )
    parser.add_argument(
        "--feature-cache",
        type=str,
        default=None,
        help="Đường dẫn file .npz lưu cache đặc trưng X_train/X_val/X_test để dùng lại giữa KNN/SVM/RF/LogReg.",
    )
    parser.add_argument("--n-neighbors", type=int, default=5, help="Số láng giềng k cho KNN.")
    parser.add_argument("--svm-c", type=float, default=10.0, help="Tham số C cho SVM RBF.")
    parser.add_argument("--rf-estimators", type=int, default=200, help="Số cây cho Random Forest.")

    return parser.parse_args()


def _load_or_extract_features(
    data_dir: str | Path,
    args: argparse.Namespace,
    logger: ExperimentLogger,
):
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = prepare_splits(
        data_dir=data_dir,
        seed=args.seed,
        deduplicate=args.deduplicate,
        group_near_dups=args.group_near_dups,
    )
    tr_y_arr = np.asarray(tr_y, dtype=np.int64)
    va_y_arr = np.asarray(va_y, dtype=np.int64)
    te_y_arr = np.asarray(te_y, dtype=np.int64)

    cache_path = Path(args.feature_cache) if args.feature_cache else None
    if cache_path is not None and cache_path.exists():
        logger.info(f"Checking cached features at {cache_path}...")
        with np.load(cache_path, allow_pickle=False) as z:
            method_ok = (
                "feature_method" not in z.files
                or str(z["feature_method"].item()) == args.feature_method
            )
            size_ok = (
                "feature_img_size" not in z.files
                or int(z["feature_img_size"].item()) == args.feature_img_size
            )
            labels_ok = (
                np.array_equal(z["y_train"], tr_y_arr)
                and np.array_equal(z["y_val"], va_y_arr)
                and np.array_equal(z["y_test"], te_y_arr)
            )
            if method_ok and size_ok and labels_ok:
                logger.info("Loaded cached features successfully.")
                return (
                    z["X_train"].copy(),
                    z["y_train"].copy(),
                    z["X_val"].copy(),
                    z["y_val"].copy(),
                    z["X_test"].copy(),
                    z["y_test"].copy(),
                )
            logger.info("Feature cache mismatch (method/img_size/splits changed); re-extracting...")

    t0 = time.perf_counter()
    logger.info(
        f"Extracting '{args.feature_method}' features ({args.feature_img_size}x{args.feature_img_size}) "
        f"for train={len(tr_p)}, val={len(va_p)}, test={len(te_p)}..."
    )
    X_train = extract_image_features(tr_p, img_size=args.feature_img_size, method=args.feature_method)
    X_val = extract_image_features(va_p, img_size=args.feature_img_size, method=args.feature_method)
    X_test = extract_image_features(te_p, img_size=args.feature_img_size, method=args.feature_method)
    logger.info(
        f"Feature extraction done in {time.perf_counter() - t0:.1f}s | shape={X_train.shape}"
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            X_train=X_train,
            y_train=tr_y_arr,
            X_val=X_val,
            y_val=va_y_arr,
            X_test=X_test,
            y_test=te_y_arr,
            feature_method=np.array(args.feature_method),
            feature_img_size=np.array(args.feature_img_size, dtype=np.int32),
        )
        logger.info(f"Saved feature cache -> {cache_path}")

    return X_train, tr_y_arr, X_val, va_y_arr, X_test, te_y_arr


def train_traditional(args: argparse.Namespace) -> None:
    pca_dim: int | None = args.pca_components if args.pca_components > 0 else None
    run_name = args.run_name or f"{args.model}_{args.feature_method}_pca{pca_dim or 0}"

    config: dict[str, Any] = {
        "model_name": args.model,
        "model_family": "traditional_ml",
        "pretrained": False,
        "use_aug": False,
        "img_size": args.feature_img_size,
        "feature_method": args.feature_method,
        "pca_components": pca_dim,
        "batch_size": "-",
        "lr": "-",
        "seed": args.seed,
        "deduplicate": args.deduplicate,
        "group_near_dups": args.group_near_dups,
        "data_dir": str(args.data_dir),
    }

    clf_kwargs: dict[str, Any] = {}
    if args.model == "knn":
        clf_kwargs["n_neighbors"] = args.n_neighbors
        config["n_neighbors"] = args.n_neighbors
    elif args.model == "svm":
        clf_kwargs["C"] = args.svm_c
        config["svm_c"] = args.svm_c
    elif args.model == "random_forest":
        clf_kwargs["n_estimators"] = args.rf_estimators
        config["rf_estimators"] = args.rf_estimators

    logger = ExperimentLogger(run_name=run_name, output_root=args.output_dir, config=config)
    try:
        X_train, y_train, X_val, y_val, X_test, y_test = _load_or_extract_features(
            args.data_dir, args, logger
        )
        logger.info(
            f"Samples: train={len(X_train)}, val={len(X_val)}, test={len(X_test)} | "
            f"feature_dim={X_train.shape[1]}"
        )

        clf = build_traditional_model(
            args.model,
            pca_components=pca_dim,
            seed=args.seed,
            **clf_kwargs,
        )

        t0 = time.perf_counter()
        logger.info(f"Fitting {args.model} on {len(X_train)} samples (dim={X_train.shape[1]})...")
        clf.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0
        logger.info(f"Fit completed in {fit_sec:.1f}s.")

        # Đánh giá trên tập Validation
        val_pred = clf.predict(X_val)
        val_proba = clf.predict_proba(X_val) if hasattr(clf, "predict_proba") else None
        val_metrics = compute_metrics(y_val, val_pred, CLASSES, y_proba=val_proba)
        logger.log_epoch(
            1,
            {
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_precision": val_metrics["macro_precision"],
                "fit_time_sec": round(fit_sec, 2),
            },
        )

        # Lưu model & đánh giá cuối trên tập Test
        ckpt_path = logger.save_checkpoint(clf, "best_model.joblib")
        ckpt_mb = get_checkpoint_size_mb(ckpt_path)

        test_pred = clf.predict(X_test)
        test_proba = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else None
        test_metrics = compute_metrics(y_test, test_pred, CLASSES, y_proba=test_proba)

        sample_batch = X_test[: min(32, len(X_test))]
        timing = measure_inference_time(clf, sample_batch, warmup=3, n_runs=20)

        feat_desc = (
            f"{args.feature_method.upper()} + PCA-{pca_dim}"
            if pca_dim
            else args.feature_method.upper()
        )
        save_confusion_matrix(
            y_test,
            test_pred,
            CLASSES,
            save_path=logger.run_dir / "confusion_matrix.png",
            title=f"{args.model.upper()} ({feat_desc}) — Test Confusion Matrix",
        )

        logger.log_test_metrics(
            test_metrics,
            extra={
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "fit_time_sec": round(fit_sec, 2),
                "checkpoint_mb": ckpt_mb,
                "inference_ms": timing["mean_ms"],
                "inference_fps": timing["fps"],
            },
        )
        logger.info("\n" + format_metrics_report(test_metrics))
        _log_run_summary(logger, test_metrics, val_metrics["macro_f1"], timing["mean_ms"])
    finally:
        logger.close()


def _evaluate_torch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            amp_ctx = torch.amp.autocast(device_type="cuda", enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(images)
                loss = criterion(logits, labels)

            probs = torch.softmax(logits.float(), dim=1)
            preds = torch.argmax(probs, dim=1)

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_proba = np.concatenate(all_probs, axis=0)
    metrics = compute_metrics(y_true, y_pred, CLASSES, y_proba=y_proba)
    return avg_loss, metrics, y_true, y_pred


def train_deep(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    aug_tag = "aug" if args.aug else "noaug"
    cw_tag = "cw" if args.class_weights else "nocw"
    pre_tag = "pretrained" if (args.pretrained and args.model != "custom_cnn") else "scratch"
    run_name = args.run_name or f"{args.model}_{pre_tag}_{aug_tag}_{cw_tag}"

    data = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_aug=args.aug,
        deduplicate=args.deduplicate,
        group_near_dups=args.group_near_dups,
        use_color_jitter=args.color_jitter,
    )

    model = build_model(
        model_name=args.model,
        num_classes=len(CLASSES),
        pretrained=args.pretrained if args.model != "custom_cnn" else False,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    ).to(device)

    total_params, trainable_params = count_parameters(model)

    config: dict[str, Any] = {
        "model_name": args.model,
        "model_family": "deep_learning",
        "pretrained": bool(args.pretrained and args.model != "custom_cnn"),
        "freeze_backbone": args.freeze_backbone,
        "use_aug": args.aug,
        "use_color_jitter": bool(args.aug and args.color_jitter),
        "use_class_weights": args.class_weights,
        "class_weights": data["class_weights"].tolist() if args.class_weights else None,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "patience": args.patience,
        "amp_fp16": use_amp,
        "seed": args.seed,
        "deduplicate": args.deduplicate,
        "group_near_dups": args.group_near_dups,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_samples": len(data["train"].dataset),
        "val_samples": len(data["val"].dataset),
        "test_samples": len(data["test"].dataset),
        "data_dir": str(args.data_dir),
    }

    logger = ExperimentLogger(run_name=run_name, output_root=args.output_dir, config=config)
    try:
        logger.info(
            f"Device={device} | AMP={use_amp} | Params={total_params:,} (trainable={trainable_params:,})"
        )
        logger.info(
            f"Samples: train={len(data['train'].dataset)}, "
            f"val={len(data['val'].dataset)}, test={len(data['test'].dataset)}"
        )

        cw_tensor = data["class_weights"].to(device) if args.class_weights else None
        criterion = nn.CrossEntropyLoss(weight=cw_tensor, label_smoothing=args.label_smoothing)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=1e-6
        )

        scaler: Any = None
        if use_amp:
            if hasattr(torch.amp, "GradScaler"):
                scaler = torch.amp.GradScaler("cuda", enabled=True)
            else:
                scaler = torch.cuda.amp.GradScaler(enabled=True)

        best_ckpt_path = logger.run_dir / "best_model.pth"
        no_improve_epochs = 0

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for images, labels in data["train"]:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", enabled=True)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    logits = model(images)
                    loss = criterion(logits, labels)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                bs = labels.size(0)
                running_loss += float(loss.item()) * bs
                preds = torch.argmax(logits.detach(), dim=1)
                running_correct += int((preds == labels).sum().item())
                running_total += bs

            train_loss = running_loss / max(1, running_total)
            train_acc = running_correct / max(1, running_total)
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()

            val_loss, val_metrics, _, _ = _evaluate_torch(
                model, data["val"], criterion, device, use_amp
            )
            ep_sec = time.perf_counter() - t_ep

            is_best = logger.log_epoch(
                epoch,
                {
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_acc": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_macro_recall": val_metrics["macro_recall"],
                    "val_macro_precision": val_metrics["macro_precision"],
                    "lr": round(current_lr, 7),
                    "epoch_sec": round(ep_sec, 1),
                },
            )

            if is_best:
                best_ckpt_path = logger.save_checkpoint(model, "best_model.pth")
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= args.patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(no improvement in val_macro_f1 for {args.patience} epochs)."
                    )
                    break

        # Vẽ Learning Curves
        if logger.history:
            save_learning_curves(
                logger.history_path,
                save_path=logger.run_dir / "learning_curves.png",
                title=f"{run_name} — Learning Curves",
            )

        # Nạp best checkpoint & đánh giá 1 lần duy nhất trên tập Test
        if best_ckpt_path.exists():
            try:
                state_dict = torch.load(best_ckpt_path, map_location=device, weights_only=True)
            except TypeError:
                state_dict = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
            logger.info(f"Loaded best checkpoint from epoch {logger.best_epoch}: {best_ckpt_path}")

        test_loss, test_metrics, y_true, y_pred = _evaluate_torch(
            model, data["test"], criterion, device, use_amp
        )
        ckpt_mb = get_checkpoint_size_mb(best_ckpt_path)

        sample_input = torch.randn(1, 3, args.img_size, args.img_size)
        timing = measure_inference_time(model, sample_input, device=device, warmup=10, n_runs=50)

        save_confusion_matrix(
            y_true,
            y_pred,
            CLASSES,
            save_path=logger.run_dir / "confusion_matrix.png",
            title=f"{run_name} — Test Confusion Matrix",
        )

        logger.log_test_metrics(
            test_metrics,
            extra={
                "test_loss": round(test_loss, 4),
                "total_params": total_params,
                "trainable_params": trainable_params,
                "checkpoint_mb": ckpt_mb,
                "inference_ms": timing["mean_ms"],
                "inference_fps": timing["fps"],
            },
        )
        logger.info("\n" + format_metrics_report(test_metrics))
        _log_run_summary(logger, test_metrics, logger.best_metric, timing["mean_ms"])
    finally:
        logger.close()


def _log_run_summary(
    logger: ExperimentLogger,
    test_metrics: dict[str, Any],
    best_val_f1: float,
    inference_ms: float,
) -> None:
    lines = [
        "",
        "=" * 68,
        "RUN SUMMARY:",
        f"  Run ID          : {logger.run_id}",
        f"  Model           : {logger.config.get('model_name')}",
        f"  Val Macro-F1    : {best_val_f1:.4f}",
        f"  Test Macro-F1   : {test_metrics['macro_f1']:.4f}",
        f"  Test Accuracy   : {test_metrics['accuracy']:.4f}",
        f"  Test Recall     : {test_metrics['macro_recall']:.4f}",
        f"  Inference Time  : {inference_ms:.2f} ms/ảnh",
        f"  File log        : {logger.log_path}",
        f"  Test metrics    : {logger.test_metrics_path}",
        f"  Bảng tổng hợp   : {logger.summary_csv_path}",
        "=" * 68,
    ]
    logger.info("\n".join(lines))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.model in TRADITIONAL_MODELS:
        train_traditional(args)
    elif args.model in MODELS:
        train_deep(args)
    else:
        raise ValueError(f"Model không hợp lệ: {args.model}")


if __name__ == "__main__":
    main()
