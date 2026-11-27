import csv
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REMOVED_DUP_CSV = REPO_ROOT / "data" / "removed_duplicates.csv"
DEFAULT_SPLITS_CSV = REPO_ROOT / "data" / "splits.csv"


def load_removed_duplicates(
    csv_path: str | Path | None = DEFAULT_REMOVED_DUP_CSV,
) -> set[tuple[str, str]]:
    """Đọc danh sách 227 ảnh trùng cần loại bỏ từ data/removed_duplicates.csv."""
    if csv_path is None:
        return set()
    path = Path(csv_path)
    if not path.exists():
        return set()

    removed: set[tuple[str, str]] = set()
    with open(path, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            removed.add((row["removed_class"].strip(), row["removed_filename"].strip()))
    return removed


def scan_raw_dataset(
    data_dir: str | Path,
    remove_duplicates: bool = True,
    removed_duplicates_csv: str | Path | None = DEFAULT_REMOVED_DUP_CSV,
):
    data_dir = Path(data_dir)
    removed = (
        load_removed_duplicates(removed_duplicates_csv) if remove_duplicates else set()
    )

    paths = []
    labels = []

    for cls in CLASSES:
        img_dir = data_dir / cls / "images"
        for img_path in sorted(img_dir.glob("*.png")):
            if (cls, img_path.name) in removed:
                continue
            paths.append(img_path)
            labels.append(CLASS_TO_IDX[cls])

    return paths, labels


def load_splits_from_csv(
    data_dir: str | Path,
    splits_csv: str | Path = DEFAULT_SPLITS_CSV,
):
    """Đọc bộ chia 80/10/10 sạch (đã lọc 227 trùng & gom cụm chống data leakage) từ data/splits.csv.

    Hỗ trợ tự động cả 3 kiểu truyền data_dir:
      1. data_dir = "data/COVID-19_Radiography_Dataset" (raw Kaggle: <Class>/images/*.png)
      2. data_dir = "data" (chứa thư mục con COVID-19_Radiography_Dataset/)
      3. data_dir = ".../dataset_80_10_10_clean" (thư mục train/val/test sạch)
    """
    data_dir = Path(data_dir)
    splits_path = Path(splits_csv)
    if not splits_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file splits.csv tại: {splits_path}")

    with open(splits_path, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"File splits.csv rỗng: {splits_path}")

    # Xác định cách ánh xạ đường dẫn 1 lần duy nhất dựa trên dòng đầu tiên
    sample = rows[0]
    raw_rel = sample["filepath"]
    raw_inner = raw_rel.split("/", 1)[1] if "/" in raw_rel else raw_rel
    clean_rel = sample.get("clean_filepath", "")

    if clean_rel and (data_dir / clean_rel).exists():
        mode = "clean"
    elif (data_dir / raw_inner).exists():
        mode = "inside_raw"
    elif (data_dir / raw_rel).exists():
        mode = "parent_raw"
    else:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh theo splits.csv trong data_dir='{data_dir}'. "
            f"Đã thử '{data_dir / raw_inner}', '{data_dir / raw_rel}'"
            + (f" và '{data_dir / clean_rel}'." if clean_rel else ".")
        )

    split_data: dict[str, tuple[list[Path], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }

    for row in rows:
        sp = row["split"].strip().lower()
        cls = row["label"].strip()
        if mode == "clean":
            img_path = data_dir / row["clean_filepath"]
        elif mode == "inside_raw":
            fp = row["filepath"]
            img_path = data_dir / (fp.split("/", 1)[1] if "/" in fp else fp)
        else:
            img_path = data_dir / row["filepath"]

        p_list, y_list = split_data[sp]
        p_list.append(img_path)
        y_list.append(CLASS_TO_IDX[cls])

    return split_data["train"], split_data["val"], split_data["test"]


def split_dataset(paths, labels, val_size=0.1, test_size=0.1, seed=42):
    # Lần 1: tách train (80%) và temp (20%)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=val_size + test_size,
        stratify=labels,
        random_state=seed,
    )

    # Lần 2: tách temp (20%) thành val (10%) và test (10%)
    relative_test = test_size / (val_size + test_size)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test,
        stratify=temp_labels,
        random_state=seed,
    )

    return (
        (train_paths, train_labels),
        (val_paths, val_labels),
        (test_paths, test_labels),
    )


class ChestXrayDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # .convert("RGB") bắt buộc để ảnh grayscale (1 kênh) hoặc RGBA (4 kênh) đều thành 3 kênh
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label


def get_transforms(img_size: int = 224, use_aug: bool = True):
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    if not use_aug:
        return eval_tf, eval_tf

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=10, translate=(0.03, 0.03), scale=(0.97, 1.07)),
        transforms.ColorJitter(brightness=0.1, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    weights = [total / (num_classes * counts[i]) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    data_dir: str | Path = "data/COVID-19_Radiography_Dataset",
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    use_aug: bool = True,
    remove_duplicates: bool = True,
    splits_csv: str | Path | None = DEFAULT_SPLITS_CSV,
    removed_duplicates_csv: str | Path | None = DEFAULT_REMOVED_DUP_CSV,
):
    data_dir = Path(data_dir)
    if splits_csv is not None and Path(splits_csv).exists():
        (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = load_splits_from_csv(
            data_dir=data_dir,
            splits_csv=splits_csv,
        )
    else:
        paths, labels = scan_raw_dataset(
            data_dir=data_dir,
            remove_duplicates=remove_duplicates,
            removed_duplicates_csv=removed_duplicates_csv,
        )
        (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = split_dataset(
            paths, labels, seed=seed
        )

    train_tf, eval_tf = get_transforms(img_size=img_size, use_aug=use_aug)

    train_ds = ChestXrayDataset(tr_p, tr_y, transform=train_tf)
    val_ds = ChestXrayDataset(va_p, va_y, transform=eval_tf)
    test_ds = ChestXrayDataset(te_p, te_y, transform=eval_tf)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    class_weights = compute_class_weights(tr_y, len(CLASSES))

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "class_weights": class_weights,
    }
