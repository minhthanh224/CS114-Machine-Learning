from __future__ import annotations

import hashlib
import io
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RADIMAGENET_MEAN = [0.5, 0.5, 0.5]
RADIMAGENET_STD = [0.5, 0.5, 0.5]

_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

# 5 lát bit rời nhau phủ đủ 64 bit -> Theo nguyên lý Dirichlet (Pigeonhole Principle),
# mọi cặp có khoảng cách Hamming <= 4 CHẮC CHẮN trùng ít nhất 1 trong 5 lát (0% bỏ sót).
_SLICES_DIST4 = ((0, 0x1FFF), (13, 0x1FFF), (26, 0x1FFF), (39, 0x1FFF), (52, 0xFFF))

# 3 lát bit rời nhau phủ đủ 64 bit -> Mọi cặp có khoảng cách Hamming <= 2 chắc chắn trùng >= 1 lát.
_SLICES_DIST2 = ((0, (1 << 22) - 1), (22, (1 << 21) - 1), (43, (1 << 21) - 1))


def _popcount(x: int) -> int:
    return x.bit_count() if hasattr(int, "bit_count") else bin(x).count("1")


@dataclass
class _ImageFingerprint:
    path: Path
    label: int
    sha256: str
    thumb: np.ndarray  # shape (32, 36), uint8 grayscale
    mean: float
    std: float
    dhash: int
    flip_dhash: int


class _DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _compute_fingerprint(item: tuple[Path, int]) -> _ImageFingerprint:
    path, label = item
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()

    with Image.open(io.BytesIO(raw)) as im:
        gray = im.convert("L").resize((36, 32), _RESAMPLE_BILINEAR)
        thumb_u8 = np.asarray(gray, dtype=np.uint8)

    thumb_f = thumb_u8.astype(np.float32)
    mean = float(thumb_f.mean())
    std = float(thumb_f.std())

    # 32x36 chia đều thành lưới 8x9 ô, mỗi ô đúng 4x4 pixel -> đối xứng tuyệt đối khi lật ngang
    grid = thumb_f.reshape(8, 4, 9, 4).mean(axis=(1, 3))
    bits = (grid[:, :-1] > grid[:, 1:]).ravel()
    dhash = 0
    for idx, bit in enumerate(bits):
        if bit:
            dhash |= 1 << idx

    grid_flip = grid[:, ::-1]
    fbits = (grid_flip[:, :-1] > grid_flip[:, 1:]).ravel()
    flip_dhash = 0
    for idx, bit in enumerate(fbits):
        if bit:
            flip_dhash |= 1 << idx

    return _ImageFingerprint(
        path=path,
        label=label,
        sha256=sha256,
        thumb=thumb_u8,
        mean=mean,
        std=std,
        dhash=dhash,
        flip_dhash=flip_dhash,
    )


def _pair_mae_corr(
    a: _ImageFingerprint, b: _ImageFingerprint, flip_b: bool = False
) -> tuple[float, float]:
    ta = a.thumb.astype(np.float32)
    tb = (b.thumb[:, ::-1] if flip_b else b.thumb).astype(np.float32)
    mae = float(np.mean(np.abs(ta - tb)))
    denom = 1152.0 * a.std * b.std
    if denom > 1e-9:
        corr = float(np.sum((ta - a.mean) * (tb - b.mean)) / denom)
    else:
        corr = 1.0 if mae < 1e-6 else 0.0
    return mae, corr


def _find_candidate_pairs_dist4(hashes: Sequence[int]) -> set[tuple[int, int]]:
    tables: list[dict[int, list[int]]] = [defaultdict(list) for _ in _SLICES_DIST4]
    for idx, h in enumerate(hashes):
        for t, (shift, mask) in zip(tables, _SLICES_DIST4):
            t[(h >> shift) & mask].append(idx)

    candidates: set[tuple[int, int]] = set()
    for t in tables:
        for bucket in t.values():
            blen = len(bucket)
            if blen < 2:
                continue
            for i in range(blen):
                bi = bucket[i]
                hi = hashes[bi]
                for j in range(i + 1, blen):
                    bj = bucket[j]
                    if _popcount(hi ^ hashes[bj]) <= 4:
                        candidates.add((bi, bj) if bi < bj else (bj, bi))
    return candidates


def _find_flipped_candidates_dist2(
    dhashes: Sequence[int], flip_dhashes: Sequence[int]
) -> set[tuple[int, int]]:
    tables: list[dict[int, list[int]]] = [defaultdict(list) for _ in _SLICES_DIST2]
    for idx, fh in enumerate(flip_dhashes):
        for t, (shift, mask) in zip(tables, _SLICES_DIST2):
            t[(fh >> shift) & mask].append(idx)

    candidates: set[tuple[int, int]] = set()
    for i, hi in enumerate(dhashes):
        for t, (shift, mask) in zip(tables, _SLICES_DIST2):
            for j in t.get((hi >> shift) & mask, ()):
                if i < j and _popcount(hi ^ flip_dhashes[j]) <= 2:
                    candidates.add((i, j))
    return candidates


def scan_raw_dataset(data_dir: str | Path) -> tuple[list[Path], list[int]]:
    data_dir = Path(data_dir)
    paths: list[Path] = []
    labels: list[int] = []

    for cls in CLASSES:
        img_dir = data_dir / cls / "images"
        if not img_dir.is_dir():
            img_dir = data_dir / cls
        for img_path in sorted(img_dir.glob("*.png"), key=lambda p: p.name.lower()):
            paths.append(img_path)
            labels.append(CLASS_TO_IDX[cls])

    return paths, labels


def deduplicate_dataset(
    paths: Sequence[Path],
    labels: Sequence[int],
    visual_mae_thresh: float = 2.0,
    visual_corr_thresh: float = 0.998,
    max_workers: int | None = None,
) -> tuple[list[Path], list[int], list[_ImageFingerprint], dict[str, int]]:
    """Loại bỏ trực tiếp ảnh trùng tuyệt đối (SHA-256) và trùng thị giác (dHash <= 4, MAE <= 2, r >= 0.998).

    Hoàn toàn chạy trong code, không cần file CSV bên ngoài.
    """
    workers = max_workers or min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fps = list(ex.map(_compute_fingerprint, zip(paths, labels)))

    # Bước 1: Gom trùng tuyệt đối SHA-256 (giữ 1 bản đại diện tên nhỏ nhất)
    by_sha: dict[str, list[_ImageFingerprint]] = defaultdict(list)
    for fp in fps:
        by_sha[fp.sha256].append(fp)

    sha_groups: list[list[_ImageFingerprint]] = []
    exact_removed = 0
    for grp in by_sha.values():
        grp.sort(key=lambda x: x.path.name.lower())
        sha_groups.append(grp)
        exact_removed += len(grp) - 1

    # Bước 2: Tìm các cặp trùng thị giác (khác SHA-256) bằng chỉ mục 5 lát chính xác 100%
    rep_hashes = [g[0].dhash for g in sha_groups]
    cand_pairs = _find_candidate_pairs_dist4(rep_hashes)
    dsu = _DSU(len(sha_groups))
    for i, j in cand_pairs:
        mae, corr = _pair_mae_corr(sha_groups[i][0], sha_groups[j][0], flip_b=False)
        if mae <= visual_mae_thresh and corr >= visual_corr_thresh:
            dsu.union(i, j)

    clusters: dict[int, list[_ImageFingerprint]] = defaultdict(list)
    for idx, grp in enumerate(sha_groups):
        clusters[dsu.find(idx)].extend(grp)

    kept_fps: list[_ImageFingerprint] = []
    for members in clusters.values():
        members.sort(key=lambda x: x.path.name.lower())
        kept_fps.append(members[0])

    # Sắp xếp cố định theo (label, filename) để đảm bảo tái lập 100% trên mọi hệ điều hành
    kept_fps.sort(key=lambda x: (x.label, x.path.name.lower()))
    kept_paths = [fp.path for fp in kept_fps]
    kept_labels = [fp.label for fp in kept_fps]

    total_removed = len(fps) - len(kept_fps)
    stats = {
        "raw_total": len(fps),
        "kept_total": len(kept_fps),
        "removed_total": total_removed,
        "removed_exact_sha256": exact_removed,
        "removed_visual_identical": total_removed - exact_removed,
    }
    return kept_paths, kept_labels, kept_fps, stats


def find_near_duplicate_groups(
    fps: Sequence[_ImageFingerprint],
    near_mae_thresh: float = 6.0,
    near_corr_thresh: float = 0.99,
    flip_mae_thresh: float = 5.0,
    flip_corr_thresh: float = 0.99,
) -> tuple[list[int], int]:
    """Gom các ảnh gần giống (near-duplicate) và ảnh lật ngang (flipped) vào cùng 1 group_id
    để khi chia Train/Val/Test chúng luôn nằm chung 1 tập -> 0% Data Leakage.
    """
    n = len(fps)
    dhashes = [fp.dhash for fp in fps]
    flip_dhashes = [fp.flip_dhash for fp in fps]
    dsu = _DSU(n)

    for i, j in _find_candidate_pairs_dist4(dhashes):
        if fps[i].label != fps[j].label:
            continue
        mae, corr = _pair_mae_corr(fps[i], fps[j], flip_b=False)
        if mae <= near_mae_thresh and corr >= near_corr_thresh:
            dsu.union(i, j)

    for i, j in _find_flipped_candidates_dist2(dhashes, flip_dhashes):
        if fps[i].label != fps[j].label:
            continue
        mae, corr = _pair_mae_corr(fps[i], fps[j], flip_b=True)
        if mae <= flip_mae_thresh and corr >= flip_corr_thresh:
            dsu.union(i, j)

    roots = [dsu.find(i) for i in range(n)]
    counts = Counter(roots)
    multi_groups = sum(1 for c in counts.values() if c > 1)
    return roots, multi_groups


def split_dataset(
    paths: Sequence[Path],
    labels: Sequence[int],
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
    groups: Sequence[int] | None = None,
):
    """Chia Stratified 80/10/10.

    - Nếu `groups=None`: dùng trực tiếp `sklearn.model_selection.train_test_split` (2 bước).
    - Nếu truyền `groups`: đặt các cụm ảnh gần giống/ảnh lật vào CÙNG 1 tập để chống Data Leakage,
      đồng thời vẫn giữ chính xác tỷ lệ phân tầng 80/10/10 theo từng lớp.
    """
    if groups is None:
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            list(paths),
            list(labels),
            test_size=val_size + test_size,
            stratify=labels,
            random_state=seed,
        )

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

    rng = random.Random(seed)
    by_class_groups: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, (lbl, gid) in enumerate(zip(labels, groups)):
        by_class_groups[lbl][gid].append(idx)

    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_names = ("train", "val", "test")

    for lbl in sorted(by_class_groups.keys()):
        cls_groups = list(by_class_groups[lbl].values())
        cls_total = sum(len(g) for g in cls_groups)
        n_val = round(cls_total * val_size)
        n_test = round(cls_total * test_size)
        n_train = cls_total - n_val - n_test
        rem = [n_train, n_val, n_test]

        multi = [g for g in cls_groups if len(g) > 1]
        singles = [g[0] for g in cls_groups if len(g) == 1]
        rng.shuffle(multi)
        rng.shuffle(singles)

        # Đặt các cụm đa ảnh trước, phân bổ theo tỷ lệ sức chứa còn lại
        for mg in multi:
            sz = len(mg)
            eligible = [si for si in range(3) if rem[si] >= sz]
            if not eligible:
                chosen = max(range(3), key=lambda si: rem[si])
            else:
                tot_rem = sum(rem[si] for si in eligible)
                pick = rng.randrange(tot_rem)
                cum = 0
                chosen = eligible[0]
                for si in eligible:
                    cum += rem[si]
                    if pick < cum:
                        chosen = si
                        break
            split_indices[split_names[chosen]].extend(mg)
            rem[chosen] -= sz

        # Lấp đầy đúng số lượng mục tiêu bằng các ảnh đơn
        pos = 0
        for si, sp_name in enumerate(split_names):
            need = max(0, rem[si])
            split_indices[sp_name].extend(singles[pos : pos + need])
            pos += need
        if pos < len(singles):
            split_indices["train"].extend(singles[pos:])

    def _gather(idxs: list[int]) -> tuple[list[Path], list[int]]:
        idxs_sorted = sorted(idxs)
        return [paths[i] for i in idxs_sorted], [labels[i] for i in idxs_sorted]

    return (
        _gather(split_indices["train"]),
        _gather(split_indices["val"]),
        _gather(split_indices["test"]),
    )


def prepare_splits(
    data_dir: str | Path = "data/COVID-19_Radiography_Dataset",
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
    deduplicate: bool = True,
    group_near_dups: bool = True,
    use_cache: bool = True,
):
    """Quét dữ liệu, tự lọc ảnh trùng + gom cụm chống data leakage và chia 80/10/10 hoàn toàn trong code.

    Tự động nhận diện cả 2 cấu trúc thư mục:
      1. Cấu trúc gốc Kaggle: `data_dir/<Class>/images/*.png` (tự lọc trùng + chia 80/10/10)
      2. Cấu trúc đã chia sẵn: `data_dir/{train,val,test}/<Class>/*.png`

    Lưu cache nhẹ `.split_cache_*.json` trong `data_dir` (đã nằm trong .gitignore) để các lần chạy sau mất < 0.05s.
    """
    data_dir = Path(data_dir)

    # Trường hợp data_dir đã chia sẵn train/val/test
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir() and (data_dir / "test").is_dir():
        out = {}
        for sp in ("train", "val", "test"):
            sp_paths, sp_labels = [], []
            for cls in CLASSES:
                cls_dir = data_dir / sp / cls
                if cls_dir.is_dir():
                    for p in sorted(cls_dir.glob("*.png"), key=lambda x: x.name.lower()):
                        sp_paths.append(p)
                        sp_labels.append(CLASS_TO_IDX[cls])
            out[sp] = (sp_paths, sp_labels)
        return out["train"], out["val"], out["test"]

    raw_paths, raw_labels = scan_raw_dataset(data_dir)
    if not raw_paths:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh .png nào trong data_dir='{data_dir}'. "
            "Hãy kiểm tra lại đường dẫn bộ COVID-19_Radiography_Dataset."
        )
    cache_name = (
        f".split_cache_dedup{int(deduplicate)}_grp{int(group_near_dups)}"
        f"_v{int(val_size * 100)}_t{int(test_size * 100)}_s{seed}.json"
    )
    cache_path = data_dir / cache_name
    dir_key = hashlib.md5(str(data_dir.resolve()).encode("utf-8")).hexdigest()[:10]
    fallback_cache_path = Path(tempfile.gettempdir()) / f"cs114_{dir_key}_{cache_name.lstrip('.')}"

    if use_cache:
        for cand_cache in (cache_path, fallback_cache_path):
            if not cand_cache.exists():
                continue
            try:
                cached = json.loads(cand_cache.read_text(encoding="utf-8"))
                if cached.get("raw_total") == len(raw_paths):
                    tr = ([data_dir / p for p in cached["train_paths"]], cached["train_labels"])
                    va = ([data_dir / p for p in cached["val_paths"]], cached["val_labels"])
                    te = ([data_dir / p for p in cached["test_paths"]], cached["test_labels"])
                    return tr, va, te
            except Exception:
                pass

    groups: list[int] | None = None
    dedup_stats: dict[str, int] = {"raw_total": len(raw_paths), "kept_total": len(raw_paths), "removed_total": 0}
    near_dup_groups = 0

    if deduplicate:
        kept_paths, kept_labels, kept_fps, dedup_stats = deduplicate_dataset(raw_paths, raw_labels)
        if group_near_dups:
            groups, near_dup_groups = find_near_duplicate_groups(kept_fps)
    else:
        kept_paths, kept_labels = raw_paths, raw_labels

    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = split_dataset(
        kept_paths,
        kept_labels,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
        groups=groups,
    )

    if use_cache:
        payload = {
            "raw_total": len(raw_paths),
            "dedup_stats": dedup_stats,
            "near_dup_groups": near_dup_groups,
            "seed": seed,
            "train_paths": [p.relative_to(data_dir).as_posix() for p in tr_p],
            "train_labels": tr_y,
            "val_paths": [p.relative_to(data_dir).as_posix() for p in va_p],
            "val_labels": va_y,
            "test_paths": [p.relative_to(data_dir).as_posix() for p in te_p],
            "test_labels": te_y,
        }
        payload_text = json.dumps(payload, indent=2)
        for target_cache in (cache_path, fallback_cache_path):
            try:
                target_cache.write_text(payload_text, encoding="utf-8")
                break
            except OSError:
                # Nếu data_dir chỉ cho đọc (ví dụ /kaggle/input/...), tự động lưu cache sang thư mục tạm
                continue

    return (tr_p, tr_y), (va_p, va_y), (te_p, te_y)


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


def get_transforms(
    img_size: int = 224,
    use_aug: bool = True,
    norm_mode: str = "imagenet",
    use_color_jitter: bool = False,
):
    if norm_mode == "radimagenet":
        mean, std = RADIMAGENET_MEAN, RADIMAGENET_STD
    elif norm_mode == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        raise ValueError(f"norm_mode='{norm_mode}' không hợp lệ. Chọn 'imagenet' hoặc 'radimagenet'.")
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if not use_aug:
        return eval_tf, eval_tf

    aug_ops = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=7, translate=(0.02, 0.02), scale=(0.97, 1.05)),
    ]
    if use_color_jitter:
        aug_ops.append(transforms.ColorJitter(brightness=0.08, contrast=0.1))
    aug_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    train_tf = transforms.Compose(aug_ops)
    return train_tf, eval_tf


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    weights = [total / (num_classes * counts[i]) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def _seed_worker(worker_id: int) -> None:
    """Cố định seed cho từng DataLoader worker (tương thích Windows spawn)."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(
    data_dir: str | Path = "data/COVID-19_Radiography_Dataset",
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    use_aug: bool = True,
    norm_mode: str = "imagenet",
    deduplicate: bool = True,
    group_near_dups: bool = True,
    use_cache: bool = True,
    use_color_jitter: bool = False,
):
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = prepare_splits(
        data_dir=data_dir,
        seed=seed,
        deduplicate=deduplicate,
        group_near_dups=group_near_dups,
        use_cache=use_cache,
    )

    train_tf, eval_tf = get_transforms(
        img_size=img_size,
        use_aug=use_aug,
        norm_mode=norm_mode,
        use_color_jitter=use_color_jitter,
    )

    train_ds = ChestXrayDataset(tr_p, tr_y, transform=train_tf)
    val_ds = ChestXrayDataset(va_p, va_y, transform=eval_tf)
    test_ds = ChestXrayDataset(te_p, te_y, transform=eval_tf)

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    prefetch = 2 if num_workers > 0 else None

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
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
