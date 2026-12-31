import random
from pathlib import Path
from shutil import copy

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/data_cat_dog"
OUTPUT = ROOT / "data/data_cd_train"


def main():
    # 固定文件顺序和随机种子，让同一批图片重复运行时划分一致。
    rng = random.Random(42)
    for category in sorted(SOURCE.iterdir()):
        if not category.is_dir():
            continue

        images = sorted(path for path in category.iterdir()
                        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        test_images = set(rng.sample(images, k=len(images) // 10))
        train_dir = OUTPUT / "train" / category.name
        test_dir = OUTPUT / "test" / category.name
        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        for image in images:
            target, other = (test_dir, train_dir) if image in test_images else (train_dir, test_dir)
            if (other / image.name).exists():
                raise FileExistsError(f"另一分区已有同名图片，请检查旧划分：{other / image.name}")
            copy(image, target)
        print(f"{category.name}: 训练集 {len(images) - len(test_images)}，测试集 {len(test_images)}")


if __name__ == "__main__":
    main()
