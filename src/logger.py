from __future__ import annotations

import csv
import json
import logging
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def _to_primitive(obj: Any) -> Any:
    """Chuyển đổi an toàn giá trị NumPy / PyTorch / Path về kiểu nguyên thủy Python."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "detach"):
        arr = obj.detach().cpu()
        return arr.item() if arr.ndim == 0 else arr.tolist()
    return str(obj)


def _json_default(obj: Any) -> Any:
    """Hàm fallback cho json.dump với các kiểu đối tượng trong PyTorch / NumPy / Path."""
    return _to_primitive(obj)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _get_device_info() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
        return "cpu"
    except Exception:
        return "cpu"


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "run"


SUMMARY_COLUMNS = [
    "run_id",
    "timestamp",
    "model_name",
    "pretrained",
    "use_aug",
    "img_size",
    "batch_size",
    "lr",
    "epochs_ran",
    "best_epoch",
    "best_val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_roc_auc",
    "total_params",
    "checkpoint_mb",
    "inference_ms",
    "run_dir",
]


class ExperimentLogger:
    """Ghi log tự động cho mỗi lần huấn luyện (Deep Learning & ML truyền thống).

    Mỗi run tạo 1 thư mục riêng trong `output_root` gồm:
      - config.json         : toàn bộ cấu hình & thông số môi trường lúc chạy
      - train.log           : log text đầy đủ (ghi đồng thời ra console và file)
      - history.csv         : bảng theo dõi từng epoch để vẽ Learning Curve
      - test_metrics.json   : toàn bộ kết quả đánh giá trên tập Test
      - outputs/summary_results.csv : tự động thêm 1 dòng tóm tắt để so sánh các run
    """

    def __init__(
        self,
        run_name: str,
        output_root: str | Path = "outputs",
        config: dict[str, Any] | None = None,
        add_timestamp: bool = True,
        monitor_metric: str = "val_macro_f1",
    ):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = _sanitize_name(run_name)
        self.run_id = f"{safe_name}_{self.timestamp}" if add_timestamp else safe_name
        self.run_dir = self.output_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.monitor_metric = monitor_metric
        self.best_metric: float = float("-inf")
        self.best_epoch: int = 0
        self.history: list[dict[str, Any]] = []
        self.config: dict[str, Any] = {}

        self.config_path = self.run_dir / "config.json"
        self.history_path = self.run_dir / "history.csv"
        self.test_metrics_path = self.run_dir / "test_metrics.json"
        self.log_path = self.run_dir / "train.log"
        self.summary_csv_path = self.output_root / "summary_results.csv"

        self._logger = self._setup_logger()

        base_meta = {
            "run_id": self.run_id,
            "run_name": run_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _get_git_commit(),
            "device": _get_device_info(),
            "python_version": platform.python_version(),
        }
        if config:
            base_meta.update(config)
        self.save_config(base_meta)
        self.info(f"Initialized run '{self.run_id}' at {self.run_dir}")

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"cs114.{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        # Xóa handler cũ nếu chạy lại cùng run_id trong notebook
        for h in list(logger.handlers):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass

        fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        fh = logging.FileHandler(self.log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        return logger

    def info(self, message: str) -> None:
        self._logger.info(message)

    def save_config(self, config: dict[str, Any]) -> Path:
        """Cập nhật và lưu toàn bộ siêu tham số chạy ra config.json."""
        self.config.update(config)
        with open(self.config_path, mode="w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False, default=_json_default)
        return self.config_path

    def log_epoch(self, epoch: int, metrics: dict[str, Any]) -> bool:
        """Lưu thông số 1 epoch vào history.csv và trả về True nếu đạt kỷ lục mới theo monitor_metric."""
        row: dict[str, Any] = {"epoch": int(epoch)}
        for k, v in metrics.items():
            row[k] = _to_primitive(v)
        self.history.append(row)

        # Ghi lại đầy đủ history.csv mỗi epoch (hỗ trợ thêm cột động & an toàn khi ngắt giữa chừng)
        fieldnames: list[str] = []
        for r in self.history:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)

        with open(self.history_path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

        is_best = False
        mon_val = metrics.get(self.monitor_metric)
        if mon_val is not None:
            val_float = float(mon_val)
            if val_float > self.best_metric:
                self.best_metric = val_float
                self.best_epoch = int(epoch)
                is_best = True

        summary_parts = [f"Epoch {epoch:02d}"]
        for key, val in metrics.items():
            if isinstance(val, float):
                summary_parts.append(f"{key}={val:.4f}")
            else:
                summary_parts.append(f"{key}={val}")
        if is_best:
            summary_parts.append("*BEST*")
        self.info(" | ".join(summary_parts))
        return is_best

    def save_checkpoint(self, model: Any, filename: str = "best_model.pth") -> Path:
        """Lưu trọng số PyTorch (.pth) hoặc model scikit-learn (.joblib) vào thư mục run."""
        ckpt_path = self.run_dir / filename
        if hasattr(model, "state_dict"):
            import torch

            torch.save(model.state_dict(), ckpt_path)
        else:
            import joblib

            if ckpt_path.suffix == ".pth":
                ckpt_path = ckpt_path.with_suffix(".joblib")
            joblib.dump(model, ckpt_path)
        self.info(f"Saved checkpoint -> {ckpt_path}")
        return ckpt_path

    def log_test_metrics(
        self,
        test_metrics: dict[str, Any],
        extra: dict[str, Any] | None = None,
        append_summary: bool = True,
    ) -> Path:
        """Lưu test_metrics.json và tự động ghi 1 dòng tổng hợp vào outputs/summary_results.csv."""
        payload = dict(test_metrics)
        payload["run_id"] = self.run_id
        payload["best_epoch"] = self.best_epoch
        payload["best_val_macro_f1"] = (
            round(self.best_metric, 4) if self.best_metric > float("-inf") else None
        )
        if extra:
            payload.update(extra)

        with open(self.test_metrics_path, mode="w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)

        self.info(
            f"TEST RESULTS | acc={test_metrics.get('accuracy', 0):.4f} | "
            f"macro_f1={test_metrics.get('macro_f1', 0):.4f} | "
            f"macro_recall={test_metrics.get('macro_recall', 0):.4f}"
        )

        if append_summary:
            self._append_summary_row(test_metrics, extra or {})

        return self.test_metrics_path

    def _append_summary_row(
        self, test_metrics: dict[str, Any], extra: dict[str, Any]
    ) -> None:
        file_exists = self.summary_csv_path.exists()
        row = {
            "run_id": self.run_id,
            "timestamp": self.config.get("timestamp", ""),
            "model_name": self.config.get("model_name", ""),
            "pretrained": self.config.get("pretrained", ""),
            "use_aug": self.config.get("use_aug", ""),
            "img_size": self.config.get("img_size", ""),
            "batch_size": self.config.get("batch_size", ""),
            "lr": self.config.get("lr", ""),
            "epochs_ran": len(self.history),
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": (
                round(self.best_metric, 4) if self.best_metric > float("-inf") else ""
            ),
            "test_accuracy": test_metrics.get("accuracy", ""),
            "test_macro_f1": test_metrics.get("macro_f1", ""),
            "test_macro_precision": test_metrics.get("macro_precision", ""),
            "test_macro_recall": test_metrics.get("macro_recall", ""),
            "test_macro_roc_auc": (
                test_metrics.get("macro_roc_auc")
                if test_metrics.get("macro_roc_auc") is not None
                else ""
            ),
            "total_params": extra.get("total_params", self.config.get("total_params", "")),
            "checkpoint_mb": extra.get("checkpoint_mb", ""),
            "inference_ms": extra.get("inference_ms", ""),
            "run_dir": str(self.run_dir),
        }

        with open(self.summary_csv_path, mode="a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def close(self) -> None:
        for h in list(self._logger.handlers):
            self._logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
