from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torchvision import models

MODELS = [
    "custom_cnn",
    "plain34",
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    "resnet50_radimagenet",
    "densenet121",
]
TRADITIONAL_MODELS = ["knn", "svm", "random_forest", "logreg"]
ALL_MODELS = MODELS + TRADITIONAL_MODELS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RADIMAGENET_RESNET50 = REPO_ROOT / "pretrained" / "RadImageNet_ResNet50.pt"

_RADIMAGENET_PREFIX_MAP = {
    "backbone.0.": "conv1.",
    "backbone.1.": "bn1.",
    "backbone.4.": "layer1.",
    "backbone.5.": "layer2.",
    "backbone.6.": "layer3.",
    "backbone.7.": "layer4.",
}


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        # 224 -> 112 -> 56 -> 28 -> 14
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


class PlainBlock(nn.Module):
    """Khối 2 lớp Conv 3x3 giống BasicBlock của ResNet-34 nhưng KHÔNG có skip/residual connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out


class PlainNet34(nn.Module):
    """Mạng CNN 34 lớp phẳng (Plain-34) tương đương ResNet-34 nhưng bỏ hoàn toàn Residual Connection.

    Cấu trúc khớp 1-1 với ResNet-34 (He et al., 2015):
      - Stem: Conv 7x7 (64, s=2) -> BN -> ReLU -> MaxPool 3x3 (s=2)  [1 lớp]
      - Stage 1..4: [3, 4, 6, 3] khối PlainBlock (64->128->256->512) [32 lớp]
      - Head: AdaptiveAvgPool2d(1x1) -> Dropout -> Linear(512, C)    [1 lớp]
      Tổng = 34 lớp có trọng số (không có nhánh tắt x + F(x) và downsample 1x1).
    """

    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_stage(64, 64, num_blocks=3, stride=1)
        self.layer2 = self._make_stage(64, 128, num_blocks=4, stride=2)
        self.layer3 = self._make_stage(128, 256, num_blocks=6, stride=2)
        self.layer4 = self._make_stage(256, 512, num_blocks=3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

        # Khởi tạo Kaiming He chuẩn giống torchvision.models.ResNet
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [PlainBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(PlainBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        x = self.fc(x)
        return x


_TORCHVISION_RESNETS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet101": (models.resnet101, models.ResNet101_Weights.DEFAULT),
    "resnet152": (models.resnet152, models.ResNet152_Weights.DEFAULT),
}


def build_resnet(
    model_name: str = "resnet50",
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    builder, default_weights = _TORCHVISION_RESNETS[model_name]
    weights = default_weights if pretrained else None
    model = builder(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet50(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    return build_resnet(
        model_name="resnet50",
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
    )


def build_resnet50_radimagenet(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
    checkpoint_path: str | Path = DEFAULT_RADIMAGENET_RESNET50,
) -> nn.Module:
    """ResNet50 khởi tạo từ trọng số y khoa RadImageNet (Lab-Rasool/RadImageNet ResNet50.pt)."""
    model = models.resnet50(weights=None)

    if pretrained:
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint RadImageNet tại '{ckpt}'. "
                "Tải file ResNet50.pt từ https://huggingface.co/Lab-Rasool/RadImageNet vào đường dẫn trên."
            )
        raw_sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        remapped_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            new_k = k
            for old_prefix, new_prefix in _RADIMAGENET_PREFIX_MAP.items():
                if k.startswith(old_prefix):
                    new_k = new_prefix + k[len(old_prefix):]
                    break
            remapped_sd[new_k] = v

        missing, unexpected = model.load_state_dict(remapped_sd, strict=False)
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if non_fc_missing or unexpected:
            raise RuntimeError(
                f"Lỗi map trọng số RadImageNet: missing={non_fc_missing[:5]}, unexpected={unexpected[:5]}"
            )

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features  # 2048
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_densenet121(
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.classifier.in_features  # 1024
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(
    model_name: str,
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    name = model_name.strip().lower().replace(" ", "_")

    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout)
    if name in {"plain34", "plainnet34", "plain_cnn34"}:
        return PlainNet34(num_classes=num_classes, dropout=dropout)
    if name in _TORCHVISION_RESNETS:
        return build_resnet(
            model_name=name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    if name == "resnet50_radimagenet":
        return build_resnet50_radimagenet(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    if name == "densenet121":
        return build_densenet121(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )

    raise ValueError(
        f"Không hỗ trợ deep model '{model_name}'. Các lựa chọn hợp lệ: {MODELS}. "
        f"Nếu muốn dùng mô hình truyền thống ({TRADITIONAL_MODELS}), hãy gọi build_traditional_model()."
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================================
# PHƯƠNG PHÁP MACHINE LEARNING TRUYỀN THỐNG (KNN, SVM, Random Forest, LogReg)
# ============================================================================

def _numpy_hog(gray: np.ndarray, cell_size: int = 8, num_bins: int = 9) -> np.ndarray:
    """Tính đặc trưng HOG nhẹ thuần NumPy (fallback khi máy không cài scikit-image)."""
    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    bin_idx = np.clip((ang / (180.0 / num_bins)).astype(np.int32), 0, num_bins - 1)

    h, w = gray.shape
    cy, cx = h // cell_size, w // cell_size
    hist = np.zeros((cy, cx, num_bins), dtype=np.float32)

    for iy in range(cy):
        y0, y1 = iy * cell_size, (iy + 1) * cell_size
        for ix in range(cx):
            x0, x1 = ix * cell_size, (ix + 1) * cell_size
            cell_bins = bin_idx[y0:y1, x0:x1].ravel()
            cell_mags = mag[y0:y1, x0:x1].ravel()
            hist[iy, ix] = np.bincount(cell_bins, weights=cell_mags, minlength=num_bins)

    # Chuẩn hóa L2 theo block 2x2
    blocks = []
    eps = 1e-6
    for iy in range(cy - 1):
        for ix in range(cx - 1):
            blk = hist[iy : iy + 2, ix : ix + 2, :].ravel()
            norm = np.sqrt(np.sum(blk * blk) + eps)
            blocks.append(blk / norm)
    return np.concatenate(blocks, axis=0) if blocks else hist.ravel()


def extract_image_features(
    paths: Sequence[str | Path],
    img_size: int = 64,
    method: str = "hog",
) -> np.ndarray:
    """Trích xuất ma trận đặc trưng 2D (N, D) từ danh sách đường dẫn ảnh cho KNN / SVM / RF / LogReg.

    Args:
        paths: Danh sách đường dẫn ảnh (trực tiếp từ load_splits_from_csv hoặc split_dataset).
        img_size: Kích thước resize trước khi trích đặc trưng (mặc định 64x64 để nhanh & gọn RAM).
        method:
            - "hog"           : Histogram of Oriented Gradients (khuyên dùng cho ảnh X-quang)
            - "flatten"       : Trải phẳng ảnh xám chuẩn hóa [0, 1]
            - "hog_histogram" : Ghép HOG + Histogram cường độ sáng 32 bins + (mean, std)
    """
    method_norm = method.strip().lower()
    if method_norm not in {"hog", "flatten", "hog_histogram"}:
        raise ValueError(
            f"method='{method}' không hợp lệ. Chọn 1 trong: 'hog', 'flatten', 'hog_histogram'."
        )

    skimage_hog = None
    if method_norm in {"hog", "hog_histogram"}:
        try:
            from skimage.feature import hog as _sk_hog

            skimage_hog = _sk_hog
        except ImportError:
            skimage_hog = None

    if not paths:
        raise ValueError("Danh sách paths rỗng.")

    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    feats: list[np.ndarray] = []
    for p in paths:
        with Image.open(p) as im:
            gray = im.convert("L").resize((img_size, img_size), resample_bilinear)
            arr = np.asarray(gray, dtype=np.float32) / 255.0

        if method_norm == "flatten":
            vec = arr.ravel()
        else:
            if skimage_hog is not None:
                hog_vec = skimage_hog(
                    arr,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys",
                    feature_vector=True,
                ).astype(np.float32)
            else:
                hog_vec = _numpy_hog(arr, cell_size=8, num_bins=9)

            if method_norm == "hog":
                vec = hog_vec
            else:
                hist, _ = np.histogram(arr, bins=32, range=(0.0, 1.0), density=True)
                stats = np.array([arr.mean(), arr.std()], dtype=np.float32)
                vec = np.concatenate([hog_vec, hist.astype(np.float32), stats], axis=0)

        feats.append(vec)

    return np.vstack(feats).astype(np.float32)


def build_traditional_model(
    model_name: str,
    pca_components: int | float | None = 128,
    seed: int = 42,
    **kwargs: Any,
) -> Pipeline:
    """Khởi tạo Pipeline ML truyền thống: StandardScaler -> (PCA) -> Classifier.

    Hỗ trợ:
      - "knn"           : KNeighborsClassifier (mặc định k=5, weights="distance")
      - "svm"           : SVC (kernel="rbf", class_weight="balanced", probability=True)
      - "random_forest" : RandomForestClassifier (200 cây, class_weight="balanced")
      - "logreg"        : LogisticRegression (L2, class_weight="balanced")

    Mọi siêu tham số truyền qua `**kwargs` sẽ ghi đè mặc định của bộ phân loại.
    """
    name = model_name.strip().lower().replace(" ", "_")
    alias_map = {
        "rf": "random_forest",
        "logistic_regression": "logreg",
        "lr": "logreg",
    }
    name = alias_map.get(name, name)

    if name == "knn":
        params = {"n_neighbors": 5, "weights": "distance", "metric": "euclidean", "n_jobs": -1}
        params.update(kwargs)
        clf = KNeighborsClassifier(**params)
    elif name == "svm":
        params = {
            "kernel": "rbf",
            "C": 10.0,
            "gamma": "scale",
            "class_weight": "balanced",
            "probability": True,
            "random_state": seed,
        }
        params.update(kwargs)
        clf = SVC(**params)
    elif name == "random_forest":
        params = {
            "n_estimators": 200,
            "max_depth": None,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": seed,
        }
        params.update(kwargs)
        clf = RandomForestClassifier(**params)
    elif name == "logreg":
        params = {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": seed,
        }
        params.update(kwargs)
        clf = LogisticRegression(**params)
    else:
        raise ValueError(
            f"Không hỗ trợ traditional model '{model_name}'. Các lựa chọn hợp lệ: {TRADITIONAL_MODELS}"
        )

    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps)
