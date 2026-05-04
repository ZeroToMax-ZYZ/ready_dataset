# -*- coding: utf-8 -*-
"""
脚本名称:
    split_sts2d_train_val.py

输入:
    seg_2d_datasets/STS-2D/train/
    ├── image/   (2000 张 png)
    └── mask/    (2000 张 png)

输出:
    seg_2d_datasets/STS-2D/
    ├── train/
    │   ├── image/
    │   └── mask/
    └── val/
        ├── image/
        └── mask/

功能:
    将原始 train 目录按 8:2 比例划分为 train 和 val。
    使用固定随机种子保证可复现。
"""

import random
import shutil
from pathlib import Path


TRAIN_RATIO = 0.8
RANDOM_SEED = 42


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def collect_pairs(image_dir: Path, mask_dir: Path):
    image_files = sorted(image_dir.glob("*.png"))
    mask_files = sorted(mask_dir.glob("*.png"))

    image_map = {p.stem: p for p in image_files}
    mask_map = {p.stem: p for p in mask_files}

    common_stems = sorted(set(image_map.keys()) & set(mask_map.keys()))

    pairs = [(image_map[s], mask_map[s]) for s in common_stems]

    if len(pairs) == 0:
        raise RuntimeError(f"没有找到匹配的 image-mask pair。\nimage: {image_dir}\nmask: {mask_dir}")

    only_image = set(image_map.keys()) - set(mask_map.keys())
    only_mask = set(mask_map.keys()) - set(image_map.keys())

    if only_image:
        print(f"警告: 有 {len(only_image)} 张图片没有对应 mask，将被跳过。")
    if only_mask:
        print(f"警告: 有 {len(only_mask)} 张 mask 没有对应图片，将被跳过。")

    return pairs


def split_and_copy(pairs, output_root: Path):
    random.seed(RANDOM_SEED)
    shuffled = list(pairs)
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * TRAIN_RATIO)
    train_pairs = shuffled[:split_idx]
    val_pairs = shuffled[split_idx:]

    # 先创建 val 目录，复制 val 文件
    val_img_out = output_root / "val" / "image"
    val_mask_out = output_root / "val" / "mask"
    val_img_out.mkdir(parents=True, exist_ok=True)
    val_mask_out.mkdir(parents=True, exist_ok=True)

    for img_path, mask_path in val_pairs:
        shutil.copy2(img_path, val_img_out / img_path.name)
        shutil.copy2(mask_path, val_mask_out / mask_path.name)

    print(f"  val: {len(val_pairs)} 对")

    # 从原始 train 目录中删除 val 文件
    for img_path, mask_path in val_pairs:
        img_path.unlink()
        mask_path.unlink()

    print(f"  train: {len(train_pairs)} 对 (保留在原目录)")

    return len(train_pairs), len(val_pairs)


def main():
    project_root = get_project_root()
    sts2d_root = project_root / "seg_2d_datasets" / "STS-2D"

    src_image_dir = sts2d_root / "train" / "image"
    src_mask_dir = sts2d_root / "train" / "mask"

    output_root = sts2d_root

    print(f"数据集根目录: {sts2d_root}")
    print(f"图片目录: {src_image_dir}")
    print(f"Mask目录: {src_mask_dir}")
    print(f"划分比例: train={TRAIN_RATIO}, val={1 - TRAIN_RATIO}")
    print(f"随机种子: {RANDOM_SEED}")

    pairs = collect_pairs(src_image_dir, src_mask_dir)
    print(f"\n找到 {len(pairs)} 对 image-mask")

    print("\n开始划分并复制文件...")
    n_train, n_val = split_and_copy(pairs, output_root)

    print(f"\n完成! train={n_train}, val={n_val}, total={n_train + n_val}")

    print(f"\n输出目录:")
    print(f"  train: {output_root / 'train'}")
    print(f"  val:   {output_root / 'val'}")
    print("\nval 文件已从原始 train 目录移除。")


if __name__ == "__main__":
    main()
