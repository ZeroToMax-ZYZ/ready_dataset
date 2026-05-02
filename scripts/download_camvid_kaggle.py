# 手动从kaggle下载
# https://www.kaggle.com/datasets/jcoral02/camvid

# 然后进行数据集预处理，把多余类别进行融合，最终保留11个类别。
''' 
| 新 ID | 新类别        | 原始 CamVid 类别     |
| ---: | ---------- | ---------------- |
|    0 | Sky        | `Sky`            |
|    1 | Building   | `Building`       |
|    2 | Pole       | `Column_Pole`    |
|    3 | Road       | `Road`           |
|    4 | Sidewalk   | `Sidewalk`       |
|    5 | Tree       | `Tree`           |
|    6 | SignSymbol | `SignSymbol`     |
|    7 | Fence      | `Fence`          |
|    8 | Car        | `Car`            |
|    9 | Pedestrian | `Pedestrian`     |
|   10 | Bicyclist  | `Bicyclist`      |
|  255 | ignore     | 其他全部类别，包括 `Void` |

'''

# -*- coding: utf-8 -*-
"""
脚本名称:
    preprocess_camvid_11class.py

函数入口:
    main()

输入:
    默认读取:
        seg_2d_datasets/CamVid/

    原始目录结构:
        CamVid/
        ├── train/
        ├── train_labels/
        ├── val/
        ├── val_labels/
        ├── test/
        ├── test_labels/
        └── class_dict.csv

输出:
    1. 处理后的数据集:
        seg_2d_datasets/CamVid_11class/

    2. 预处理日志:
        seg_2d_datasets/scripts/pre_process/
        ├── camvid_11class_preprocess_summary.json
        ├── camvid_11class_per_image_stats.json
        └── camvid_11class_mapping.json

功能:
    将 CamVid 原始 RGB 彩色标签图转换为 11 类单通道类别 ID 标签图。
    只保留常用 11 类，其余类别统一映射为 ignore_index=255。

11 类:
    0: Sky
    1: Building
    2: Pole
    3: Road
    4: Sidewalk
    5: Tree
    6: SignSymbol
    7: Fence
    8: Car
    9: Pedestrian
    10: Bicyclist

ignore:
    255: 其他类别 / Void / 未纳入类别

修正版重点:
    1. 支持 CamVid label 文件名带 _L 后缀。
       例如:
           image: 0001TP_006690.png
           label: 0001TP_006690_L.png

    2. 支持递归扫描。
    3. 如果没有匹配到 pair，会打印文件名预览，方便排查。
    4. 如果所有 split 都没有处理到图片，会直接抛出异常。
"""

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm


IGNORE_INDEX = 255

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


TARGET_CLASSES: List[str] = [
    "Sky",
    "Building",
    "Pole",
    "Road",
    "Sidewalk",
    "Tree",
    "SignSymbol",
    "Fence",
    "Car",
    "Pedestrian",
    "Bicyclist",
]


TARGET_CLASS_TO_ID: Dict[str, int] = {
    class_name: class_id for class_id, class_name in enumerate(TARGET_CLASSES)
}


CAMVID_TO_11CLASS_NAME_MAP: Dict[str, Optional[str]] = {
    # 11 类保留
    "Sky": "Sky",
    "Building": "Building",
    "Column_Pole": "Pole",
    "Road": "Road",
    "Sidewalk": "Sidewalk",
    "Tree": "Tree",
    "SignSymbol": "SignSymbol",
    "Fence": "Fence",
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Bicyclist": "Bicyclist",

    # 其余类别 ignore
    "Animal": None,
    "Archway": None,
    "Bridge": None,
    "CartLuggagePram": None,
    "Child": None,
    "LaneMkgsDriv": None,
    "LaneMkgsNonDriv": None,
    "Misc_Text": None,
    "MotorcycleScooter": None,
    "OtherMoving": None,
    "ParkingBlock": None,
    "RoadShoulder": None,
    "SUVPickupTruck": None,
    "TrafficCone": None,
    "TrafficLight": None,
    "Train": None,
    "Truck_Bus": None,
    "Tunnel": None,
    "VegetationMisc": None,
    "Void": None,
    "Wall": None,
}


def get_project_root() -> Path:
    """
    函数签名:
        get_project_root() -> Path

    参数解释:
        无。

    返回:
        project_root:
            项目根目录。

    功能:
        根据当前脚本所在位置推断项目根目录。

    详细解释:
        当前脚本推荐放在:
            seg_2d_datasets/scripts/preprocess_camvid_11class.py

        所以:
            Path(__file__).resolve().parents[1]

        就是:
            seg_2d_datasets/
    """
    return Path(__file__).resolve().parents[1]


def read_class_dict_csv(class_dict_path: Path) -> List[Dict[str, Any]]:
    """
    函数签名:
        read_class_dict_csv(class_dict_path: Path) -> List[Dict[str, Any]]

    参数解释:
        class_dict_path:
            CamVid/class_dict.csv 路径。

    返回:
        class_rows:
            类别信息列表。

    功能:
        读取 CamVid 的 class_dict.csv。

    注意事项:
        class_dict.csv 应包含:
            name,r,g,b
    """
    if not class_dict_path.exists():
        raise FileNotFoundError(f"class_dict.csv 不存在: {class_dict_path}")

    class_rows: List[Dict[str, Any]] = []

    with class_dict_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"name", "r", "g", "b"}

        if reader.fieldnames is None:
            raise ValueError(f"class_dict.csv 没有表头: {class_dict_path}")

        missing_columns = required_columns - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(f"class_dict.csv 缺少字段: {missing_columns}")

        for row in reader:
            name = row["name"].strip()
            r = int(row["r"])
            g = int(row["g"])
            b = int(row["b"])

            class_rows.append(
                {
                    "name": name,
                    "r": r,
                    "g": g,
                    "b": b,
                    "rgb": (r, g, b),
                }
            )

    if not class_rows:
        raise ValueError(f"class_dict.csv 内容为空: {class_dict_path}")

    return class_rows


def build_rgb_mapping(
    class_rows: List[Dict[str, Any]]
) -> Tuple[Dict[Tuple[int, int, int], str], Dict[Tuple[int, int, int], int]]:
    """
    函数签名:
        build_rgb_mapping(
            class_rows: List[Dict[str, Any]]
        ) -> Tuple[Dict[Tuple[int, int, int], str], Dict[Tuple[int, int, int], int]]

    参数解释:
        class_rows:
            read_class_dict_csv 读取到的类别信息。

    返回:
        rgb_to_original_name:
            RGB 颜色到原始类别名称的映射。

        rgb_to_target_id:
            RGB 颜色到目标 11 类 ID 的映射。
            不纳入 11 类的类别映射为 255。

    功能:
        构建 RGB -> 原始类别名、RGB -> 新类别 ID 的映射。
    """
    rgb_to_original_name: Dict[Tuple[int, int, int], str] = {}
    rgb_to_target_id: Dict[Tuple[int, int, int], int] = {}

    known_original_names = set(CAMVID_TO_11CLASS_NAME_MAP.keys())

    for row in class_rows:
        original_name = str(row["name"])
        rgb = tuple(row["rgb"])

        if original_name not in known_original_names:
            raise KeyError(
                f"class_dict.csv 中出现未在映射表定义的类别: {original_name}\n"
                f"请在 CAMVID_TO_11CLASS_NAME_MAP 中明确设置它映射到 11 类或 None。"
            )

        target_name = CAMVID_TO_11CLASS_NAME_MAP[original_name]

        if target_name is None:
            target_id = IGNORE_INDEX
        else:
            target_id = TARGET_CLASS_TO_ID[target_name]

        rgb_to_original_name[rgb] = original_name
        rgb_to_target_id[rgb] = target_id

    return rgb_to_original_name, rgb_to_target_id


def normalize_camvid_stem(path: Path, is_label: bool) -> str:
    """
    函数签名:
        normalize_camvid_stem(path: Path, is_label: bool) -> str

    参数解释:
        path:
            图像或标签文件路径。

        is_label:
            当前文件是否是标签文件。

    返回:
        normalized_stem:
            归一化后的文件名主干。

    功能:
        处理 CamVid 中 image 和 label 文件名不完全一致的问题。

    典型情况:
        image:
            0001TP_006690.png
            stem = 0001TP_006690

        label:
            0001TP_006690_L.png
            stem = 0001TP_006690_L

        归一化后:
            0001TP_006690

    注意事项:
        这里只对 label 去后缀。
        image 不做额外去后缀，避免误删有效文件名。
    """
    stem = path.stem

    if not is_label:
        return stem

    label_suffixes = [
        "_L",
        "_l",
        "_label",
        "_labels",
        "_Label",
        "_Labels",
        "_mask",
        "_masks",
        "_Mask",
        "_Masks",
        "_gt",
        "_GT",
        "-label",
        "-labels",
        "-mask",
        "-masks",
        "-gt",
    ]

    for suffix in label_suffixes:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    return stem


def list_files(folder: Path, recursive: bool = True) -> List[Path]:
    """
    函数签名:
        list_files(folder: Path, recursive: bool = True) -> List[Path]

    参数解释:
        folder:
            要扫描的文件夹。

        recursive:
            是否递归扫描子目录。

    返回:
        files:
            图像文件路径列表。

    功能:
        获取目录下所有常见图像文件。

    注意事项:
        CamVid 正常情况下不需要递归，但递归更稳。
    """
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")

    iterator = folder.rglob("*") if recursive else folder.iterdir()

    files = [
        path for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]

    return sorted(files, key=lambda p: str(p).lower())


def build_file_stem_map(files: Sequence[Path], is_label: bool) -> Dict[str, Path]:
    """
    函数签名:
        build_file_stem_map(files: Sequence[Path], is_label: bool) -> Dict[str, Path]

    参数解释:
        files:
            文件路径列表。

        is_label:
            当前文件列表是否是标签文件。

    返回:
        stem_map:
            归一化 stem 到文件路径的映射。

    功能:
        用于匹配 image 和 label。

    注意事项:
        如果出现重复 stem，会报错。
    """
    stem_map: Dict[str, Path] = {}

    for path in files:
        stem = normalize_camvid_stem(path, is_label=is_label)

        if stem in stem_map:
            raise ValueError(
                f"出现重复文件名主干: {stem}\n"
                f"已有: {stem_map[stem]}\n"
                f"当前: {path}"
            )

        stem_map[stem] = path

    return stem_map


def match_images_and_labels(image_dir: Path, label_dir: Path) -> Tuple[List[Tuple[Path, Path]], Dict[str, Any]]:
    """
    函数签名:
        match_images_and_labels(image_dir: Path, label_dir: Path) -> Tuple[List[Tuple[Path, Path]], Dict[str, Any]]

    参数解释:
        image_dir:
            原始图像目录，例如 CamVid/train。

        label_dir:
            原始标签目录，例如 CamVid/train_labels。

    返回:
        pairs:
            图像和标签路径配对列表。

        report:
            配对检查报告。

    功能:
        检查 image 和 label 是否一一对应。

    修复点:
        支持 label 名称带 _L。
    """
    image_files = list_files(image_dir, recursive=True)
    label_files = list_files(label_dir, recursive=True)

    image_map = build_file_stem_map(image_files, is_label=False)
    label_map = build_file_stem_map(label_files, is_label=True)

    image_stems = set(image_map.keys())
    label_stems = set(label_map.keys())

    common_stems = sorted(image_stems & label_stems)
    missing_labels = sorted(image_stems - label_stems)
    extra_labels = sorted(label_stems - image_stems)

    pairs = [(image_map[stem], label_map[stem]) for stem in common_stems]

    report = {
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "num_images": len(image_files),
        "num_labels": len(label_files),
        "num_matched_pairs": len(pairs),
        "num_missing_labels": len(missing_labels),
        "num_extra_labels": len(extra_labels),
        "missing_labels_preview": missing_labels[:30],
        "extra_labels_preview": extra_labels[:30],
        "image_file_preview": [str(p.name) for p in image_files[:10]],
        "label_file_preview": [str(p.name) for p in label_files[:10]],
        "normalized_image_stem_preview": list(sorted(image_map.keys()))[:10],
        "normalized_label_stem_preview": list(sorted(label_map.keys()))[:10],
        "is_one_to_one": (
            len(image_files) == len(label_files)
            and len(missing_labels) == 0
            and len(extra_labels) == 0
            and len(pairs) == len(image_files)
        ),
    }

    if len(pairs) == 0:
        print("\n警告: 没有匹配到 image-label pair。")
        print(f"image_dir: {image_dir}")
        print(f"label_dir: {label_dir}")
        print(f"num_images: {len(image_files)}")
        print(f"num_labels: {len(label_files)}")
        print(f"image preview: {[p.name for p in image_files[:10]]}")
        print(f"label preview: {[p.name for p in label_files[:10]]}")
        print(f"normalized image stem preview: {list(sorted(image_map.keys()))[:10]}")
        print(f"normalized label stem preview: {list(sorted(label_map.keys()))[:10]}")

    return pairs, report


def init_original_class_stats(class_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """
    函数签名:
        init_original_class_stats(class_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]

    参数解释:
        class_rows:
            原始类别信息。

    返回:
        stats:
            原始类别统计字典。

    功能:
        初始化每个原始类别的像素数量和出现图片数量。
    """
    stats: Dict[str, Dict[str, int]] = {}

    for row in class_rows:
        name = str(row["name"])
        stats[name] = {
            "pixel_count": 0,
            "image_count": 0,
        }

    return stats


def init_target_class_stats() -> Dict[str, Dict[str, int]]:
    """
    函数签名:
        init_target_class_stats() -> Dict[str, Dict[str, int]]

    参数解释:
        无。

    返回:
        stats:
            目标 11 类和 ignore 的统计字典。

    功能:
        初始化转换后类别统计。
    """
    stats: Dict[str, Dict[str, int]] = {}

    for class_name in TARGET_CLASSES:
        stats[class_name] = {
            "class_id": TARGET_CLASS_TO_ID[class_name],
            "pixel_count": 0,
            "image_count": 0,
        }

    stats["ignore"] = {
        "class_id": IGNORE_INDEX,
        "pixel_count": 0,
        "image_count": 0,
    }

    return stats


def rgb_tuple_to_int(rgb: Tuple[int, int, int]) -> int:
    """
    函数签名:
        rgb_tuple_to_int(rgb: Tuple[int, int, int]) -> int

    参数解释:
        rgb:
            RGB 三元组。

    返回:
        encoded:
            RGB 编码后的整数。

    功能:
        将 RGB 三通道颜色编码为一个 int，便于快速匹配。
    """
    r, g, b = rgb
    return int(r) * 256 * 256 + int(g) * 256 + int(b)


def encode_rgb_mask(mask_rgb: np.ndarray) -> np.ndarray:
    """
    函数签名:
        encode_rgb_mask(mask_rgb: np.ndarray) -> np.ndarray

    参数解释:
        mask_rgb:
            RGB mask 数组，shape 应为 H×W×3。

    返回:
        encoded_mask:
            编码后的二维 mask，shape 为 H×W。

    功能:
        将 RGB 三通道 mask 编码为单通道 int。
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3:
        raise ValueError(f"mask_rgb 必须是 H×W×3，当前 shape: {mask_rgb.shape}")

    mask_rgb = mask_rgb.astype(np.int64)

    encoded_mask = (
        mask_rgb[:, :, 0] * 256 * 256
        + mask_rgb[:, :, 1] * 256
        + mask_rgb[:, :, 2]
    )

    return encoded_mask


def convert_mask_rgb_to_11class(
    mask_rgb: np.ndarray,
    rgb_to_original_name: Dict[Tuple[int, int, int], str],
    rgb_to_target_id: Dict[Tuple[int, int, int], int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    函数签名:
        convert_mask_rgb_to_11class(
            mask_rgb: np.ndarray,
            rgb_to_original_name: Dict[Tuple[int, int, int], str],
            rgb_to_target_id: Dict[Tuple[int, int, int], int],
        ) -> Tuple[np.ndarray, Dict[str, Any]]

    参数解释:
        mask_rgb:
            原始 RGB 彩色标签图，shape 为 H×W×3。

        rgb_to_original_name:
            RGB 颜色到原始类别名称的映射。

        rgb_to_target_id:
            RGB 颜色到 11 类目标 ID 的映射。

    返回:
        converted_mask:
            转换后的单通道 mask，shape 为 H×W。
            像素值为 0~10 或 255。

        image_report:
            当前 mask 的详细统计报告。

    功能:
        将 CamVid 原始 RGB label 转换为 11 类 label。
    """
    h, w, c = mask_rgb.shape

    if c != 3:
        raise ValueError(f"RGB mask 通道数不是 3，当前 shape: {mask_rgb.shape}")

    encoded_mask = encode_rgb_mask(mask_rgb)

    encoded_to_rgb: Dict[int, Tuple[int, int, int]] = {
        rgb_tuple_to_int(rgb): rgb for rgb in rgb_to_original_name.keys()
    }

    encoded_to_target_id: Dict[int, int] = {
        rgb_tuple_to_int(rgb): target_id for rgb, target_id in rgb_to_target_id.items()
    }

    unique_encoded_values, unique_counts = np.unique(encoded_mask, return_counts=True)

    converted_mask = np.full((h, w), fill_value=IGNORE_INDEX, dtype=np.uint8)

    original_class_pixel_count: Dict[str, int] = {}
    target_class_pixel_count: Dict[str, int] = {class_name: 0 for class_name in TARGET_CLASSES}
    target_class_pixel_count["ignore"] = 0

    unknown_colors: List[Dict[str, Any]] = []

    for encoded_value, pixel_count_np in zip(unique_encoded_values, unique_counts):
        encoded_value_int = int(encoded_value)
        pixel_count = int(pixel_count_np)

        current_region = encoded_mask == encoded_value_int

        if encoded_value_int not in encoded_to_rgb:
            rgb = (
                int((encoded_value_int // (256 * 256)) % 256),
                int((encoded_value_int // 256) % 256),
                int(encoded_value_int % 256),
            )

            converted_mask[current_region] = IGNORE_INDEX
            target_class_pixel_count["ignore"] += pixel_count

            unknown_colors.append(
                {
                    "rgb": list(rgb),
                    "encoded": encoded_value_int,
                    "pixel_count": pixel_count,
                }
            )
            continue

        rgb = encoded_to_rgb[encoded_value_int]
        original_name = rgb_to_original_name[rgb]
        target_id = encoded_to_target_id[encoded_value_int]

        original_class_pixel_count[original_name] = original_class_pixel_count.get(original_name, 0) + pixel_count

        converted_mask[current_region] = target_id

        if target_id == IGNORE_INDEX:
            target_class_pixel_count["ignore"] += pixel_count
        else:
            target_class_name = TARGET_CLASSES[target_id]
            target_class_pixel_count[target_class_name] += pixel_count

    original_total_pixels = int(h * w)
    converted_total_pixels = int(converted_mask.size)

    unique_converted_values = np.unique(converted_mask)

    image_report = {
        "height": int(h),
        "width": int(w),
        "total_pixels": original_total_pixels,
        "original_class_pixel_count": original_class_pixel_count,
        "target_class_pixel_count": target_class_pixel_count,
        "unknown_colors": unknown_colors,
        "num_unknown_colors": len(unknown_colors),
        "converted_unique_values": [int(v) for v in unique_converted_values.tolist()],
        "original_total_pixels": original_total_pixels,
        "converted_total_pixels": converted_total_pixels,
        "pixel_count_consistent": original_total_pixels == converted_total_pixels,
    }

    return converted_mask, image_report


def update_original_stats(
    global_stats: Dict[str, Dict[str, int]],
    image_original_pixel_count: Dict[str, int],
) -> None:
    """
    函数签名:
        update_original_stats(
            global_stats: Dict[str, Dict[str, int]],
            image_original_pixel_count: Dict[str, int],
        ) -> None

    参数解释:
        global_stats:
            全局原始类别统计。

        image_original_pixel_count:
            当前图片的原始类别像素统计。

    返回:
        None。

    功能:
        累加原始类别像素数和出现图片数。
    """
    for class_name, pixel_count in image_original_pixel_count.items():
        if class_name not in global_stats:
            global_stats[class_name] = {
                "pixel_count": 0,
                "image_count": 0,
            }

        global_stats[class_name]["pixel_count"] += int(pixel_count)

        if pixel_count > 0:
            global_stats[class_name]["image_count"] += 1


def update_target_stats(
    global_stats: Dict[str, Dict[str, int]],
    image_target_pixel_count: Dict[str, int],
) -> None:
    """
    函数签名:
        update_target_stats(
            global_stats: Dict[str, Dict[str, int]],
            image_target_pixel_count: Dict[str, int],
        ) -> None

    参数解释:
        global_stats:
            全局目标类别统计。

        image_target_pixel_count:
            当前图片的目标类别像素统计。

    返回:
        None。

    功能:
        累加目标类别像素数和出现图片数。
    """
    for class_name, pixel_count in image_target_pixel_count.items():
        if class_name not in global_stats:
            global_stats[class_name] = {
                "class_id": IGNORE_INDEX if class_name == "ignore" else -1,
                "pixel_count": 0,
                "image_count": 0,
            }

        global_stats[class_name]["pixel_count"] += int(pixel_count)

        if pixel_count > 0:
            global_stats[class_name]["image_count"] += 1


def ensure_output_dirs(output_root: Path, split_name: str) -> Tuple[Path, Path]:
    """
    函数签名:
        ensure_output_dirs(output_root: Path, split_name: str) -> Tuple[Path, Path]

    参数解释:
        output_root:
            输出数据集根目录。

        split_name:
            数据划分名称。

    返回:
        output_image_dir:
            输出图像目录。

        output_label_dir:
            输出标签目录。

    功能:
        创建输出目录。
    """
    output_image_dir = output_root / split_name
    output_label_dir = output_root / f"{split_name}_labels"

    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    return output_image_dir, output_label_dir


def copy_image_if_needed(source_image_path: Path, target_image_path: Path, copy_images: bool) -> None:
    """
    函数签名:
        copy_image_if_needed(source_image_path: Path, target_image_path: Path, copy_images: bool) -> None

    参数解释:
        source_image_path:
            原始图像路径。

        target_image_path:
            目标图像路径。

        copy_images:
            是否复制原始图像。

    返回:
        None。

    功能:
        根据 copy_images 决定是否复制原始图像到新数据集目录。
    """
    if not copy_images:
        return

    if target_image_path.exists():
        return

    target_image_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_image_path, target_image_path)


def process_split(
    split_name: str,
    input_root: Path,
    output_root: Path,
    class_rows: List[Dict[str, Any]],
    rgb_to_original_name: Dict[Tuple[int, int, int], str],
    rgb_to_target_id: Dict[Tuple[int, int, int], int],
    copy_images: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    函数签名:
        process_split(
            split_name: str,
            input_root: Path,
            output_root: Path,
            class_rows: List[Dict[str, Any]],
            rgb_to_original_name: Dict[Tuple[int, int, int], str],
            rgb_to_target_id: Dict[Tuple[int, int, int], int],
            copy_images: bool = True,
        ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]

    参数解释:
        split_name:
            train / val / test。

        input_root:
            原始 CamVid 根目录。

        output_root:
            输出 CamVid_11class 根目录。

        class_rows:
            原始类别信息。

        rgb_to_original_name:
            RGB 到原始类别名称的映射。

        rgb_to_target_id:
            RGB 到新类别 ID 的映射。

        copy_images:
            是否复制图像。

    返回:
        split_summary:
            当前 split 的汇总统计。

        per_image_reports:
            当前 split 中每张图片的统计信息。

    功能:
        处理某个 split 的全部 label，并保存单通道 11 类 mask。
    """
    image_dir = input_root / split_name
    label_dir = input_root / f"{split_name}_labels"

    output_image_dir, output_label_dir = ensure_output_dirs(output_root, split_name)

    pairs, match_report = match_images_and_labels(image_dir=image_dir, label_dir=label_dir)

    original_stats = init_original_class_stats(class_rows)
    target_stats = init_target_class_stats()

    per_image_reports: List[Dict[str, Any]] = []

    total_original_pixels = 0
    total_converted_pixels = 0
    total_unknown_color_pixels = 0
    all_unknown_colors: Dict[str, Dict[str, Any]] = {}

    for image_path, label_path in tqdm(pairs, desc=f"处理 {split_name}"):
        mask_image = Image.open(label_path).convert("RGB")
        mask_rgb = np.array(mask_image)

        converted_mask, image_report = convert_mask_rgb_to_11class(
            mask_rgb=mask_rgb,
            rgb_to_original_name=rgb_to_original_name,
            rgb_to_target_id=rgb_to_target_id,
        )

        output_label_path = output_label_dir / label_path.name
        Image.fromarray(converted_mask, mode="L").save(output_label_path)

        output_image_path = output_image_dir / image_path.name
        copy_image_if_needed(
            source_image_path=image_path,
            target_image_path=output_image_path,
            copy_images=copy_images,
        )

        update_original_stats(
            global_stats=original_stats,
            image_original_pixel_count=image_report["original_class_pixel_count"],
        )

        update_target_stats(
            global_stats=target_stats,
            image_target_pixel_count=image_report["target_class_pixel_count"],
        )

        total_original_pixels += int(image_report["original_total_pixels"])
        total_converted_pixels += int(image_report["converted_total_pixels"])

        for unknown_item in image_report["unknown_colors"]:
            key = str(unknown_item["rgb"])
            pixel_count = int(unknown_item["pixel_count"])
            total_unknown_color_pixels += pixel_count

            if key not in all_unknown_colors:
                all_unknown_colors[key] = {
                    "rgb": unknown_item["rgb"],
                    "encoded": unknown_item["encoded"],
                    "pixel_count": 0,
                    "image_count": 0,
                }

            all_unknown_colors[key]["pixel_count"] += pixel_count
            all_unknown_colors[key]["image_count"] += 1

        per_image_reports.append(
            {
                "split": split_name,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "output_label_path": str(output_label_path),
                "height": image_report["height"],
                "width": image_report["width"],
                "total_pixels": image_report["total_pixels"],
                "original_class_pixel_count": image_report["original_class_pixel_count"],
                "target_class_pixel_count": image_report["target_class_pixel_count"],
                "unknown_colors": image_report["unknown_colors"],
                "converted_unique_values": image_report["converted_unique_values"],
                "pixel_count_consistent": image_report["pixel_count_consistent"],
            }
        )

    original_pixel_sum_from_classes = sum(item["pixel_count"] for item in original_stats.values())
    target_pixel_sum_from_classes = sum(item["pixel_count"] for item in target_stats.values())

    split_summary = {
        "split": split_name,
        "input_image_dir": str(image_dir),
        "input_label_dir": str(label_dir),
        "output_image_dir": str(output_image_dir),
        "output_label_dir": str(output_label_dir),
        "copy_images": copy_images,
        "match_report": match_report,
        "num_processed_pairs": len(pairs),
        "total_original_pixels": total_original_pixels,
        "total_converted_pixels": total_converted_pixels,
        "original_pixel_sum_from_classes": int(original_pixel_sum_from_classes),
        "target_pixel_sum_from_classes": int(target_pixel_sum_from_classes),
        "pixel_total_consistent": (
            total_original_pixels == total_converted_pixels
            and total_original_pixels == original_pixel_sum_from_classes
            and total_converted_pixels == target_pixel_sum_from_classes
        ),
        "total_unknown_color_pixels": int(total_unknown_color_pixels),
        "unknown_colors": list(all_unknown_colors.values()),
        "num_unknown_colors": len(all_unknown_colors),
        "original_class_stats": original_stats,
        "target_class_stats": target_stats,
    }

    return split_summary, per_image_reports


def save_json(data: Any, output_path: Path) -> None:
    """
    函数签名:
        save_json(data: Any, output_path: Path) -> None

    参数解释:
        data:
            需要保存的数据。

        output_path:
            JSON 输出路径。

    返回:
        None。

    功能:
        将 Python 对象保存为 UTF-8 JSON 文件。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def build_mapping_report(class_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    函数签名:
        build_mapping_report(class_rows: List[Dict[str, Any]]) -> Dict[str, Any]

    参数解释:
        class_rows:
            原始类别信息。

    返回:
        mapping_report:
            类别映射说明。

    功能:
        保存原始类别到 11 类的映射关系，方便之后复查。
    """
    original_to_target: List[Dict[str, Any]] = []

    for row in class_rows:
        original_name = str(row["name"])
        rgb = list(row["rgb"])
        target_name = CAMVID_TO_11CLASS_NAME_MAP[original_name]

        if target_name is None:
            target_id = IGNORE_INDEX
            target_label = "ignore"
        else:
            target_id = TARGET_CLASS_TO_ID[target_name]
            target_label = target_name

        original_to_target.append(
            {
                "original_name": original_name,
                "rgb": rgb,
                "target_name": target_label,
                "target_id": target_id,
            }
        )

    return {
        "target_classes": [
            {
                "target_id": class_id,
                "target_name": class_name,
            }
            for class_name, class_id in TARGET_CLASS_TO_ID.items()
        ],
        "ignore_index": IGNORE_INDEX,
        "original_to_target": original_to_target,
    }


def merge_global_stats(split_summaries: List[Dict[str, Any]], class_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    函数签名:
        merge_global_stats(split_summaries: List[Dict[str, Any]], class_rows: List[Dict[str, Any]]) -> Dict[str, Any]

    参数解释:
        split_summaries:
            每个 split 的汇总统计。

        class_rows:
            原始类别信息。

    返回:
        global_summary:
            全数据集级别的统计信息。

    功能:
        汇总 train / val / test 的统计信息。
    """
    global_original_stats = init_original_class_stats(class_rows)
    global_target_stats = init_target_class_stats()

    total_original_pixels = 0
    total_converted_pixels = 0
    total_unknown_color_pixels = 0
    all_unknown_colors: Dict[str, Dict[str, Any]] = {}

    for split_summary in split_summaries:
        total_original_pixels += int(split_summary["total_original_pixels"])
        total_converted_pixels += int(split_summary["total_converted_pixels"])
        total_unknown_color_pixels += int(split_summary["total_unknown_color_pixels"])

        for class_name, stat in split_summary["original_class_stats"].items():
            global_original_stats[class_name]["pixel_count"] += int(stat["pixel_count"])
            global_original_stats[class_name]["image_count"] += int(stat["image_count"])

        for class_name, stat in split_summary["target_class_stats"].items():
            global_target_stats[class_name]["pixel_count"] += int(stat["pixel_count"])
            global_target_stats[class_name]["image_count"] += int(stat["image_count"])

        for unknown_item in split_summary["unknown_colors"]:
            key = str(unknown_item["rgb"])

            if key not in all_unknown_colors:
                all_unknown_colors[key] = {
                    "rgb": unknown_item["rgb"],
                    "encoded": unknown_item["encoded"],
                    "pixel_count": 0,
                    "image_count": 0,
                }

            all_unknown_colors[key]["pixel_count"] += int(unknown_item["pixel_count"])
            all_unknown_colors[key]["image_count"] += int(unknown_item["image_count"])

    original_pixel_sum_from_classes = sum(item["pixel_count"] for item in global_original_stats.values())
    target_pixel_sum_from_classes = sum(item["pixel_count"] for item in global_target_stats.values())

    return {
        "total_original_pixels": total_original_pixels,
        "total_converted_pixels": total_converted_pixels,
        "original_pixel_sum_from_classes": int(original_pixel_sum_from_classes),
        "target_pixel_sum_from_classes": int(target_pixel_sum_from_classes),
        "pixel_total_consistent": (
            total_original_pixels == total_converted_pixels
            and total_original_pixels == original_pixel_sum_from_classes
            and total_converted_pixels == target_pixel_sum_from_classes
        ),
        "total_unknown_color_pixels": int(total_unknown_color_pixels),
        "num_unknown_colors": len(all_unknown_colors),
        "unknown_colors": list(all_unknown_colors.values()),
        "original_class_stats": global_original_stats,
        "target_class_stats": global_target_stats,
    }


def main(project_root) -> None:
    """
    函数签名:
        main() -> None

    参数解释:
        无命令行参数。

    返回:
        None。

    功能:
        CamVid 预处理主入口。
    """
    input_root = project_root / "CamVid"
    output_root = project_root / "CamVid_11class"
    log_dir = project_root / "scripts" / "pre_process"

    copy_images = True
    split_names = ["train", "val", "test"]

    class_dict_path = input_root / "class_dict.csv"

    print(f"项目根目录: {project_root}")
    print(f"输入 CamVid 目录: {input_root}")
    print(f"输出 CamVid_11class 目录: {output_root}")
    print(f"日志目录: {log_dir}")
    print(f"是否复制原始图像: {copy_images}")

    class_rows = read_class_dict_csv(class_dict_path)
    rgb_to_original_name, rgb_to_target_id = build_rgb_mapping(class_rows)

    mapping_report = build_mapping_report(class_rows)
    save_json(
        data=mapping_report,
        output_path=log_dir / "camvid_11class_mapping.json",
    )

    split_summaries: List[Dict[str, Any]] = []
    all_per_image_reports: List[Dict[str, Any]] = []

    for split_name in split_names:
        split_summary, per_image_reports = process_split(
            split_name=split_name,
            input_root=input_root,
            output_root=output_root,
            class_rows=class_rows,
            rgb_to_original_name=rgb_to_original_name,
            rgb_to_target_id=rgb_to_target_id,
            copy_images=copy_images,
        )

        split_summaries.append(split_summary)
        all_per_image_reports.extend(per_image_reports)

    global_summary = merge_global_stats(
        split_summaries=split_summaries,
        class_rows=class_rows,
    )

    summary = {
        "dataset": "CamVid",
        "task": "convert original RGB masks to 11-class masks",
        "input_root": str(input_root),
        "output_root": str(output_root),
        "ignore_index": IGNORE_INDEX,
        "target_classes": TARGET_CLASSES,
        "num_target_classes": len(TARGET_CLASSES),
        "copy_images": copy_images,
        "split_summaries": split_summaries,
        "global_summary": global_summary,
        "important_training_config": {
            "num_classes": len(TARGET_CLASSES),
            "ignore_index": IGNORE_INDEX,
            "loss": "torch.nn.CrossEntropyLoss(ignore_index=255)",
            "valid_label_values": list(range(len(TARGET_CLASSES))) + [IGNORE_INDEX],
        },
    }

    save_json(
        data=summary,
        output_path=log_dir / "camvid_11class_preprocess_summary.json",
    )

    save_json(
        data=all_per_image_reports,
        output_path=log_dir / "camvid_11class_per_image_stats.json",
    )

    print("\n预处理完成。")
    print(f"类别映射日志: {log_dir / 'camvid_11class_mapping.json'}")
    print(f"汇总统计日志: {log_dir / 'camvid_11class_preprocess_summary.json'}")
    print(f"逐图统计日志: {log_dir / 'camvid_11class_per_image_stats.json'}")

    print("\n全局一致性检查:")
    print(f"total_original_pixels: {global_summary['total_original_pixels']}")
    print(f"total_converted_pixels: {global_summary['total_converted_pixels']}")
    print(f"original_pixel_sum_from_classes: {global_summary['original_pixel_sum_from_classes']}")
    print(f"target_pixel_sum_from_classes: {global_summary['target_pixel_sum_from_classes']}")
    print(f"pixel_total_consistent: {global_summary['pixel_total_consistent']}")
    print(f"num_unknown_colors: {global_summary['num_unknown_colors']}")
    print(f"total_unknown_color_pixels: {global_summary['total_unknown_color_pixels']}")

    total_processed_pairs = sum(
        int(split_summary["num_processed_pairs"]) for split_summary in split_summaries
    )

    print(f"\n总处理配对数量: {total_processed_pairs}")

    if total_processed_pairs == 0:
        raise RuntimeError(
            "没有处理任何 image-label pair。\n"
            "请查看 scripts/pre_process/camvid_11class_preprocess_summary.json 中的 match_report。\n"
            "重点检查 image_file_preview、label_file_preview、normalized_image_stem_preview、normalized_label_stem_preview。"
        )

    if not global_summary["pixel_total_consistent"]:
        print("\n警告: 像素总数不一致，请检查日志。")

    if global_summary["num_unknown_colors"] > 0:
        print("\n警告: 发现 class_dict.csv 中没有定义的 RGB 颜色，请检查 unknown_colors。")



if __name__ == "__main__":
    # seg_2d_datasets\CamVid
    # seg_2d_datasets\CamVid
    project_root = Path(r'seg_2d_datasets')
    main(project_root)