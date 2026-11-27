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

def scan_raw_dataset(data_dir: Path):
    paths = []
    labels = []

    for cls in CLASSES:
        img_dir = data_dir / cls / "images"
        for img_path in sorted(img_dir.glob("*.png")):
            paths.append(img_path)
            labels.append(CLASS_TO_IDX[cls])

    return paths, labels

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

def get_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=10, translate=(0.03, 0.03), scale=(0.97, 1.07)),
        transforms.ColorJitter(brightness=0.1, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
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
):
    data_dir = Path(data_dir)
    paths, labels = scan_raw_dataset(data_dir)
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = split_dataset(paths, labels, seed=seed)

    train_tf, eval_tf = get_transforms(img_size=img_size)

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
