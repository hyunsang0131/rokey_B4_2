from pathlib import Path
from collections import Counter
import shutil
import math
import yaml

PROJECT = Path(__file__).resolve().parents[1]

SOURCES = {
    "tableware": PROJECT / "dataset_v4",
    "utility": PROJECT / "dataset_utility_v2",
}

OUTPUT = PROJECT / "dataset_merged_v2"

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# 실제 의미가 동일하다고 확인된 클래스만 지정
CLASS_ALIASES = {}

source_names = {}
merged_names = []
class_mapping = {}
total_counts = Counter()


# ==========================================
# 1. Read original class names
# ==========================================

for source_name, source_path in SOURCES.items():

    yaml_path = source_path / "data.yaml"

    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {
            int(k): str(v)
            for k, v in names.items()
        }

    source_names[source_name] = names

    print(f"\n[{source_name}]")
    print(names)

    for class_id in sorted(names):
        name = names[class_id]
        name = CLASS_ALIASES.get(name, name)

        if name not in merged_names:
            merged_names.append(name)


# ==========================================
# 2. Generate unified class mapping
# ==========================================

merged_ids = {
    name: idx
    for idx, name in enumerate(merged_names)
}

for source_name, names in source_names.items():

    class_mapping[source_name] = {}

    for old_id, name in names.items():

        name = CLASS_ALIASES.get(name, name)

        class_mapping[source_name][old_id] = (
            merged_ids[name]
        )

print("\n===== MERGED CLASSES =====")

for idx, name in enumerate(merged_names):
    print(f"{idx}: {name}")

print("\n===== CLASS REMAPPING =====")

for source_name, mapping in class_mapping.items():
    print(source_name, mapping)


# ==========================================
# 3. Create output directories
# ==========================================

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)

for split in SPLITS:

    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

# ==========================================
# 4. Merge images and segmentation labels
# ==========================================

for source_name, source_path in SOURCES.items():

    for split in SPLITS:

        image_dir = source_path / "images" / split
        label_dir = source_path / "labels" / split

        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)

        if not label_dir.is_dir():
            raise FileNotFoundError(label_dir)

        image_count = 0
        object_count = 0

        for image_path in sorted(image_dir.iterdir()):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            new_stem = (
                f"{source_name}_{image_path.stem}"
            )

            new_image_path = (
                OUTPUT / "images" / split /
                f"{new_stem}{image_path.suffix}"
            )

            new_label_path = (
                OUTPUT / "labels" / split /
                f"{new_stem}.txt"
            )

            remapped_lines = []

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing label: {label_path}"
                )

            for line in label_path.read_text().splitlines():

                parts = line.strip().split()

                if not parts:
                    continue

                old_id = int(parts[0])
                coordinates = parts[1:]

                # Segmentation requires at least
                # three polygon vertices.
                if len(coordinates) < 6 or len(coordinates) % 2:
                    raise ValueError(
                        f"Invalid polygon: {label_path}"
                    )

                values = list(map(float, coordinates))

                if not all(
                    math.isfinite(v) and 0 <= v <= 1
                    for v in values
                ):
                    raise ValueError(
                        f"Invalid coordinates: {label_path}"
                    )

                new_id = class_mapping[
                    source_name
                ][old_id]

                new_line = " ".join(
                    [str(new_id)] + coordinates
                )

                remapped_lines.append(new_line)

                total_counts[merged_names[new_id]] += 1
                object_count += 1

            if new_image_path.exists() or new_label_path.exists():
                raise FileExistsError(new_image_path)

            shutil.copy2(image_path, new_image_path)

            new_label_path.write_text(
                "\n".join(remapped_lines)
                + ("\n" if remapped_lines else "")
            )

            image_count += 1

        print(
            f"[{source_name}/{split}] "
            f"Images: {image_count}, "
            f"Objects: {object_count}"
        )


# ==========================================
# 5. Create merged data.yaml
# ==========================================

config = {
    "path": str(OUTPUT.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(merged_names),
    "names": {
        idx: name
        for idx, name in enumerate(merged_names)
    }
}

with open(OUTPUT / "data.yaml", "w") as f:
    yaml.safe_dump(
        config,
        f,
        sort_keys=False
    )


# ==========================================
# 6. Print final statistics
# ==========================================

print("\n===== FINAL DATASET =====")

for split in SPLITS:

    images = list(
        (OUTPUT / "images" / split).iterdir()
    )

    labels = list(
        (OUTPUT / "labels" / split).glob("*.txt")
    )

    print(
        f"{split}: "
        f"{len(images)} images, "
        f"{len(labels)} labels"
    )

print("\n===== OBJECT COUNTS =====")

for idx, name in enumerate(merged_names):
    print(
        f"{idx}: {name:20s} "
        f"{total_counts[name]}"
    )

print(f"\nDataset saved to: {OUTPUT}")
