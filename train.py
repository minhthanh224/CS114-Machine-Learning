from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import (
    CLASSES,
    get_dataloaders,
    prepare_splits,
)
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


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=1)
        y_true_all.append(labels.detach().cpu().numpy())
        y_pred_all.append(preds.detach().cpu().numpy())

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    metrics = compute_metrics(y_true, y_pred, class_names=CLASSES)

    return {
        "train_loss": round(total_loss / max(total_samples, 1), 4),
        "train_acc": metrics["accuracy"],
        "train_macro_f1": metrics["macro_f1"],
    }


@torch.no_grad()
def evaluate_deep(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []
    y_proba_all: list[np.ndarray] = []

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true_all.append(labels.cpu().numpy())
        y_pred_all.append(preds.cpu().numpy())
        y_proba_all.append(probs.cpu().numpy())

    avg_loss = round(total_loss / max(total_samples, 1), 4)
    return (
        avg_loss,
        np.concatenate(y_true_all),
        np.concatenate(y_pred_all),
        np.concatenate(y_proba_all),
    )


def train_deep_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr if args.lr is not None else (1e-3 if args.model == "custom_cnn" else 1e-4)
    pretrained = not args.no_pretrained
    use_aug = not args.no_aug
    norm_mode = "radimagenet" if args.model == "resnet50_radimagenet" else "imagenet"

    data = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_aug=use_aug,
        norm_mode=norm_mode,
        use_color_jitter=args.color_jitter,
    )

    model = build_model(
        model_name=args.model,
        num_classes=len(CLASSES),
        pretrained=pretrained,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    ).to(device)
    total_params, trainable_params = count_parameters(model)

    run_name = args.run_name or args.model
    logger = ExperimentLogger(
        run_name=run_name,
        output_root=args.output_dir,
        config={
            "model_name": args.model,
            "model_type": "deep_learning",
            "pretrained": pretrained if args.model not in {"custom_cnn", "plain34"} else False,
            "freeze_backbone": args.freeze_backbone,
            "use_aug": use_aug,
            "use_color_jitter": bool(use_aug and args.color_jitter),
            "norm_mode": norm_mode,
            "img_size": args.img_size,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "lr": lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
            "data_dir": str(args.data_dir),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "max_batches": args.max_batches,
        },
        monitor_metric="val_macro_f1",
    )

    try:
        logger.info(
            f"Device={device} | Model={args.model} | Params={total_params:,} "
            f"(trainable={trainable_params:,})"
        )
        logger.info(
            f"Samples: train={len(data['train'].dataset):,}, "
            f"val={len(data['val'].dataset):,}, test={len(data['test'].dataset):,}"
        )

        criterion = nn.CrossEntropyLoss(weight=data["class_weights"].to(device))
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_ckpt_path = logger.run_dir / "best_model.pth"
        if args.eval_only:
            if not args.checkpoint:
                raise ValueError("Chế độ --eval-only yêu cầu truyền --checkpoint <đường dẫn .pth>.")
            best_ckpt_path = Path(args.checkpoint)
            if not best_ckpt_path.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint: {best_ckpt_path}")
            state = torch.load(best_ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            logger.info(f"Loaded checkpoint for eval-only -> {best_ckpt_path}")

            val_loss, y_val_true, y_val_pred, _ = evaluate_deep(
                model=model,
                loader=data["val"],
                criterion=criterion,
                device=device,
                max_batches=args.max_batches,
            )
            val_metrics = compute_metrics(y_val_true, y_val_pred, class_names=CLASSES)
            logger.log_epoch(
                1,
                {
                    "val_loss": val_loss,
                    "val_acc": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                },
            )
        else:
            epochs_no_improve = 0

            for epoch in range(1, args.epochs + 1):
                t0 = time.perf_counter()
                train_stats = train_one_epoch(
                    model=model,
                    loader=data["train"],
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                    scaler=scaler,
                    max_batches=args.max_batches,
                )
                val_loss, y_val_true, y_val_pred, _ = evaluate_deep(
                    model=model,
                    loader=data["val"],
                    criterion=criterion,
                    device=device,
                    max_batches=args.max_batches,
                )
                val_metrics = compute_metrics(y_val_true, y_val_pred, class_names=CLASSES)
                elapsed = round(time.perf_counter() - t0, 1)

                current_lr = optimizer.param_groups[0]["lr"]
                is_best = logger.log_epoch(
                    epoch,
                    {
                        "train_loss": train_stats["train_loss"],
                        "train_acc": train_stats["train_acc"],
                        "train_macro_f1": train_stats["train_macro_f1"],
                        "val_loss": val_loss,
                        "val_acc": val_metrics["accuracy"],
                        "val_macro_f1": val_metrics["macro_f1"],
                        "lr": current_lr,
                        "time_s": elapsed,
                    },
                )
                scheduler.step(val_metrics["macro_f1"])

                if is_best:
                    best_ckpt_path = logger.save_checkpoint(model, "best_model.pth")
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= args.patience:
                        logger.info(
                            f"Early stopping tại epoch {epoch} (không cải thiện sau {args.patience} epochs)."
                        )
                        break

            save_learning_curves(
                logger.history,
                save_path=logger.run_dir / "learning_curves.png",
                title=f"Learning Curves — {args.model}",
            )

            if args.skip_test:
                logger.info(
                    f"Skipping test evaluation (--skip-test). Best val_macro_f1={logger.best_metric:.4f} "
                    f"at epoch {logger.best_epoch}. Checkpoint: {best_ckpt_path}"
                )
                return

            # Đánh giá trên tập Test bằng trọng số tốt nhất
            if best_ckpt_path.exists():
                state = torch.load(best_ckpt_path, map_location=device, weights_only=True)
                model.load_state_dict(state)

        test_loss, y_test_true, y_test_pred, y_test_proba = evaluate_deep(
            model=model,
            loader=data["test"],
            criterion=criterion,
            device=device,
            max_batches=args.max_batches,
        )
        test_metrics = compute_metrics(
            y_test_true, y_test_pred, class_names=CLASSES, y_proba=y_test_proba
        )
        logger.info("\n" + format_metrics_report(test_metrics))

        save_confusion_matrix(
            y_test_true,
            y_test_pred,
            class_names=CLASSES,
            save_path=logger.run_dir / "confusion_matrix.png",
            title=f"Confusion Matrix (Test) — {args.model}",
        )

        sample_input = torch.randn(1, 3, args.img_size, args.img_size)
        timing = measure_inference_time(
            model, sample_input, device=device, warmup=5, n_runs=20
        )
        ckpt_mb = get_checkpoint_size_mb(best_ckpt_path)

        logger.log_test_metrics(
            test_metrics,
            extra={
                "test_loss": test_loss,
                "total_params": total_params,
                "checkpoint_mb": ckpt_mb,
                "inference_ms": timing["mean_ms"],
                "inference_fps": timing["fps"],
            },
        )
    finally:
        logger.close()


def _subsample_split(
    paths: list[Path], labels: list[int], max_samples: int | None, seed: int
) -> tuple[list[Path], list[int]]:
    if max_samples is None or len(paths) <= max_samples:
        return paths, labels
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(paths), size=max_samples, replace=False)
    return [paths[i] for i in indices], [labels[i] for i in indices]


def train_traditional_model(args: argparse.Namespace) -> None:
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = prepare_splits(
        data_dir=args.data_dir,
        seed=args.seed,
    )

    tr_p, tr_y = _subsample_split(tr_p, tr_y, args.max_samples, args.seed)
    va_p, va_y = _subsample_split(va_p, va_y, args.max_samples, args.seed + 1)
    te_p, te_y = _subsample_split(te_p, te_y, args.max_samples, args.seed + 2)

    pca_components = None if args.pca_components <= 0 else args.pca_components
    run_name = args.run_name or f"{args.model}_{args.feature_method}"
    logger = ExperimentLogger(
        run_name=run_name,
        output_root=args.output_dir,
        config={
            "model_name": args.model,
            "model_type": "traditional_ml",
            "pretrained": False,
            "use_aug": False,
            "img_size": args.ml_img_size,
            "feature_method": args.feature_method,
            "pca_components": pca_components,
            "seed": args.seed,
            "data_dir": str(args.data_dir),
            "max_samples": args.max_samples,
        },
        monitor_metric="val_macro_f1",
    )

    try:
        logger.info(
            f"Extracting '{args.feature_method}' features ({args.ml_img_size}x{args.ml_img_size}) "
            f"for train={len(tr_p):,}, val={len(va_p):,}, test={len(te_p):,}..."
        )
        t0 = time.perf_counter()
        X_train = extract_image_features(tr_p, img_size=args.ml_img_size, method=args.feature_method)
        X_val = extract_image_features(va_p, img_size=args.ml_img_size, method=args.feature_method)
        X_test = extract_image_features(te_p, img_size=args.ml_img_size, method=args.feature_method)
        logger.info(f"Feature matrix shape: {X_train.shape} (extracted in {time.perf_counter() - t0:.1f}s)")

        # Đảm bảo pca_components không vượt quá min(n_samples, n_features)
        eff_pca = pca_components
        if isinstance(eff_pca, int) and eff_pca > min(X_train.shape):
            eff_pca = min(X_train.shape)

        model = build_traditional_model(
            model_name=args.model,
            pca_components=eff_pca,
            seed=args.seed,
        )

        t_fit = time.perf_counter()
        model.fit(X_train, tr_y)
        fit_s = round(time.perf_counter() - t_fit, 2)

        val_pred = model.predict(X_val)
        val_metrics = compute_metrics(va_y, val_pred, class_names=CLASSES)
        logger.log_epoch(
            1,
            {
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "fit_time_s": fit_s,
            },
        )
        ckpt_path = logger.save_checkpoint(model, "best_model.joblib")

        test_pred = model.predict(X_test)
        test_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        test_metrics = compute_metrics(
            te_y, test_pred, class_names=CLASSES, y_proba=test_proba
        )
        logger.info("\n" + format_metrics_report(test_metrics))

        save_confusion_matrix(
            te_y,
            test_pred,
            class_names=CLASSES,
            save_path=logger.run_dir / "confusion_matrix.png",
            title=f"Confusion Matrix (Test) — {args.model}",
        )

        timing = measure_inference_time(model, X_test[:1], warmup=3, n_runs=20)
        ckpt_mb = get_checkpoint_size_mb(ckpt_path)

        logger.log_test_metrics(
            test_metrics,
            extra={
                "checkpoint_mb": ckpt_mb,
                "inference_ms": timing["mean_ms"],
                "inference_fps": timing["fps"],
            },
        )
    finally:
        logger.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện & đánh giá mô hình chẩn đoán X-quang ngực (CS114)."
    )
    parser.add_argument("--model", type=str, default="custom_cnn", choices=ALL_MODELS)
    parser.add_argument("--data-dir", type=str, default="data/COVID-19_Radiography_Dataset")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    # Deep Learning
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument(
        "--color-jitter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bật/tắt ColorJitter nhẹ khi Augmentation (mặc định tắt để giữ nguyên độ mờ phổi).",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Giới hạn số batch mỗi split để chạy smoke test nhanh trên CPU.",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Chỉ train và tune trên val, chưa đánh giá trên tập test (tránh data leakage khi chọn siêu tham số).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Chỉ load checkpoint và đánh giá trên val/test.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn file .pth khi dùng --eval-only.",
    )

    # Traditional ML
    parser.add_argument(
        "--feature-method",
        type=str,
        default="hog",
        choices=["hog", "flatten", "hog_histogram"],
    )
    parser.add_argument("--ml-img-size", type=int, default=64)
    parser.add_argument("--pca-components", type=int, default=128)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Giới hạn số mẫu mỗi split cho ML truyền thống khi smoke test.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.model in MODELS:
        train_deep_model(args)
    elif args.model in TRADITIONAL_MODELS:
        train_traditional_model(args)
    else:
        raise ValueError(f"Model không hợp lệ: {args.model}")


if __name__ == "__main__":
    main()
