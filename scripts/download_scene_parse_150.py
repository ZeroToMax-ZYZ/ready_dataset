# -*- coding: utf-8 -*-
"""
脚本名称:
    download_scene_parse_150.py

功能:
    下载 HuggingFace 上的 ADE20K Scene Parsing Benchmark:
        zhoubolei/scene_parse_150

    并将 HuggingFace 缓存目录放到项目目录中，避免占用 C 盘。

推荐运行方式:
    python download_scene_parse_150.py

依赖安装:
    pip install datasets pillow tqdm numpy

目录结果示例:
    your_project/
    ├── .cache/
    │   └── huggingface/
    ├── datasets/
    │   └── ADE20K_SceneParse150/
    │       ├── images/
    │       │   ├── training/
    │       │   └── validation/
    │       └── annotations/
    │           ├── training/
    │           └── validation/
    └── download_scene_parse_150.py
"""

import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset, DatasetDict


def setup_huggingface_cache(project_root: Path) -> Path:
    """
    函数签名:
        setup_huggingface_cache(project_root: Path) -> Path

    参数解释:
        project_root:
            当前项目根目录。

    返回:
        cache_root:
            HuggingFace 缓存目录路径。

    功能:
        将 HuggingFace 的缓存目录设置到项目目录下，避免默认写入 C 盘。

    详细解释:
        HuggingFace 相关缓存主要受以下环境变量影响:

        1. HF_HOME:
            HuggingFace 总缓存目录。

        2. HF_DATASETS_CACHE:
            datasets 库的数据集缓存目录。

        3. TRANSFORMERS_CACHE:
            transformers 模型缓存目录。
            当前脚本不下载模型，但一起设置可以避免后续项目中模型缓存进入 C 盘。

    注意事项:
        环境变量最好在 import/load_dataset 实际下载数据前设置。
        当前脚本中虽然已经 import 了 datasets，但只要在 load_dataset 前设置，通常仍然有效。
    """
    cache_root = project_root / ".cache" / "huggingface"
    datasets_cache = cache_root / "datasets"
    transformers_cache = cache_root / "transformers"

    cache_root.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    transformers_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(transformers_cache)

    return cache_root


def load_scene_parse_150(cache_root: Path) -> DatasetDict:
    """
    函数签名:
        load_scene_parse_150(cache_root: Path) -> DatasetDict

    参数解释:
        cache_root:
            HuggingFace 缓存根目录。

    返回:
        dataset:
            HuggingFace DatasetDict 对象，通常包含 train、validation、test。

    功能:
        从 HuggingFace 下载或加载本地缓存中的 ADE20K SceneParse150 数据集。

    详细解释:
        数据集名称:
            zhoubolei/scene_parse_150

        配置名称:
            scene_parsing

        需要 trust_remote_code=True:
            因为该数据集使用了自定义 loading script。

    注意事项:
        1. 第一次运行会下载数据，时间取决于网络。
        2. 后续运行会优先读取本地 cache_dir。
        3. cache_dir 指定到项目目录，可以避免使用 C 盘默认缓存。
    """
    dataset = load_dataset(
        path="zhoubolei/scene_parse_150",
        name="scene_parsing",
        cache_dir=str(cache_root),
        trust_remote_code=True,
    )
    return dataset


def get_pil_image(item: Dict, key_candidates: Iterable[str]) -> Image.Image:
    """
    函数签名:
        get_pil_image(item: Dict, key_candidates: Iterable[str]) -> Image.Image

    参数解释:
        item:
            HuggingFace dataset 中的一条样本。

        key_candidates:
            可能的字段名称列表，例如 ["image"] 或 ["annotation", "mask"]。

    返回:
        image:
            PIL.Image.Image 对象。

    功能:
        从一条样本中按候选 key 取出 PIL 图像对象。

    详细解释:
        不同数据集字段名称可能不同。
        对 scene_parse_150，常见字段是:
            - image
            - annotation

    注意事项:
        如果字段名称变化，本函数会报错并打印当前 item 的 keys，方便排查。
    """
    for key in key_candidates:
        if key in item:
            value = item[key]

            if isinstance(value, Image.Image):
                return value

            raise TypeError(f"字段 {key} 存在，但不是 PIL.Image.Image，实际类型: {type(value)}")

    raise KeyError(f"没有找到候选字段 {list(key_candidates)}，当前字段为: {list(item.keys())}")


def export_one_split(
    dataset_split,
    image_dir: Path,
    mask_dir: Path,
    start_index: int = 0,
    skip_existing: bool = True,
) -> Tuple[int, int]:
    """
    函数签名:
        export_one_split(
            dataset_split,
            image_dir: Path,
            mask_dir: Path,
            start_index: int = 0,
            skip_existing: bool = True,
        ) -> Tuple[int, int]

    参数解释:
        dataset_split:
            HuggingFace Dataset 的某一个 split，例如 dataset["train"]。

        image_dir:
            导出 RGB 图像的目录。

        mask_dir:
            导出语义分割 mask 的目录。

        start_index:
            文件命名起始编号。

        skip_existing:
            如果目标图像和 mask 已经存在，是否跳过。

    返回:
        exported_count:
            本次实际导出的样本数量。

        skipped_count:
            本次跳过的样本数量。

    功能:
        将 HuggingFace Dataset split 导出成普通图像文件。

    输出文件:
        image:
            000000.jpg
            000001.jpg
            ...

        mask:
            000000.png
            000001.png
            ...

    注意事项:
        1. image 会转成 RGB 保存。
        2. annotation/mask 不要转成 RGB，必须保留单通道类别 ID。
        3. ADE20K mask 的像素值通常是 0~150。
        4. 0 通常表示 other / ignore，训练时需要特殊处理。
    """
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    exported_count = 0
    skipped_count = 0

    for local_index, item in enumerate(tqdm(dataset_split, desc=f"Export {image_dir.parent.name}")):
        file_index = start_index + local_index

        image_save_path = image_dir / f"{file_index:06d}.jpg"
        mask_save_path = mask_dir / f"{file_index:06d}.png"

        if skip_existing and image_save_path.exists() and mask_save_path.exists():
            skipped_count += 1
            continue

        image = get_pil_image(item, key_candidates=["image"])
        mask = get_pil_image(item, key_candidates=["annotation", "mask", "label"])

        image = image.convert("RGB")

        # 这里不要 mask.convert("RGB")
        # mask 必须保持类别 ID 编码。
        if mask.mode != "L":
            mask = mask.convert("L")

        image.save(image_save_path, quality=95)
        mask.save(mask_save_path)

        exported_count += 1

    return exported_count, skipped_count


def export_scene_parse_150(
    dataset: DatasetDict,
    output_root: Path,
    skip_existing: bool = True,
) -> None:
    """
    函数签名:
        export_scene_parse_150(
            dataset: DatasetDict,
            output_root: Path,
            skip_existing: bool = True,
        ) -> None

    参数解释:
        dataset:
            HuggingFace load_dataset 得到的 DatasetDict。

        output_root:
            最终导出的 ADE20K SceneParse150 数据目录。

        skip_existing:
            如果文件已经存在，是否跳过。

    返回:
        None

    功能:
        导出 train 和 validation split 到指定项目文件夹。

    输出目录结构:
        output_root/
        ├── images/
        │   ├── training/
        │   └── validation/
        └── annotations/
            ├── training/
            └── validation/

    注意事项:
        1. 初期训练建议只使用 train 和 validation。
        2. test split 通常没有公开 label，不建议初期导出。
        3. 为了兼容常见 ADE20K 代码，这里把 train 映射为 training。
    """
    split_name_map = {
        "train": "training",
        "validation": "validation",
    }

    for hf_split_name, local_split_name in split_name_map.items():
        if hf_split_name not in dataset:
            raise KeyError(f"数据集中没有 split: {hf_split_name}，当前 splits: {list(dataset.keys())}")

        image_dir = output_root / "images" / local_split_name
        mask_dir = output_root / "annotations" / local_split_name

        exported_count, skipped_count = export_one_split(
            dataset_split=dataset[hf_split_name],
            image_dir=image_dir,
            mask_dir=mask_dir,
            skip_existing=skip_existing,
        )

        print(f"[{hf_split_name} -> {local_split_name}] 实际导出: {exported_count}, 跳过: {skipped_count}")


def inspect_exported_dataset(output_root: Path, max_masks: int = 200) -> None:
    """
    函数签名:
        inspect_exported_dataset(output_root: Path, max_masks: int = 200) -> None

    参数解释:
        output_root:
            导出的 ADE20K SceneParse150 根目录。

        max_masks:
            最多检查多少张 mask。

    返回:
        None

    功能:
        检查导出后的数据数量，以及 mask 像素值范围。

    详细解释:
        ADE20K SceneParse150 的 mask 像素值常见范围:
            0~150

        其中:
            0 通常表示 other / ignore。
            1~150 是有效语义类别。

    注意事项:
        训练时常见做法是:
            把 0 映射到 ignore_index=255；
            把 1~150 映射到 0~149；
            最终 num_classes=150。
    """
    for split_name in ["training", "validation"]:
        image_dir = output_root / "images" / split_name
        mask_dir = output_root / "annotations" / split_name

        image_paths = sorted(image_dir.glob("*.jpg"))
        mask_paths = sorted(mask_dir.glob("*.png"))

        print(f"\n[{split_name}]")
        print(f"图像数量: {len(image_paths)}")
        print(f"mask 数量: {len(mask_paths)}")

        if len(image_paths) != len(mask_paths):
            print("警告: 图像数量和 mask 数量不一致。")

        all_values: Set[int] = set()

        for mask_path in tqdm(mask_paths[:max_masks], desc=f"Inspect {split_name} masks"):
            mask = np.array(Image.open(mask_path))
            values = np.unique(mask)
            all_values.update(int(v) for v in values.tolist())

        if all_values:
            values_sorted = sorted(all_values)
            print(f"已检查 mask 数量: {min(max_masks, len(mask_paths))}")
            print(f"mask 最小值: {values_sorted[0]}")
            print(f"mask 最大值: {values_sorted[-1]}")
            print(f"出现过的部分像素值: {values_sorted[:20]} ... {values_sorted[-20:]}")


def main() -> None:
    """
    函数签名:
        main() -> None

    功能:
        主入口函数。

    输入:
        无命令行参数。
        你只需要修改 project_root 和 output_root。

    输出:
        1. 下载缓存:
            project_root/.cache/huggingface

        2. 导出数据:
            project_root/datasets/ADE20K_SceneParse150

    注意事项:
        1. 不使用 argparse，方便你直接修改变量运行。
        2. 如果你想把数据放到 D 盘项目目录，只需要修改 project_root。
        3. 第一次下载较慢，后续会读取缓存。
    """
    # =========================
    # 你主要修改这里
    # =========================

    project_root = Path(r"").resolve()

    output_root = project_root / "datasets" / "ADE20K_SceneParse150"

    # =========================
    # 正式流程
    # =========================

    cache_root = setup_huggingface_cache(project_root=project_root)

    print(f"项目根目录: {project_root}")
    print(f"HuggingFace 缓存目录: {cache_root}")
    print(f"最终导出目录: {output_root}")

    dataset = load_scene_parse_150(cache_root=cache_root)

    print(dataset)

    export_scene_parse_150(
        dataset=dataset,
        output_root=output_root,
        skip_existing=True,
    )

    inspect_exported_dataset(
        output_root=output_root,
        max_masks=200,
    )

    print("\n下载和导出完成。")


if __name__ == "__main__":
    main()