import argparse
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_WORDS = [
    "hello",
    "thank_you",
    "i_love_you",
    "sorry",
    "yes",
    "no",
    "please",
    "great",
]


def load_images_and_labels(
    data_dir, img_size=(128, 128), normalize=True, selected_classes=None
):
    all_dirs = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    )
    if selected_classes is not None:
        selected_set = set(selected_classes)
        class_names = [d for d in all_dirs if d in selected_set]
    else:
        class_names = all_dirs

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}

    images = []
    labels = []
    skipped = 0

    for class_name in class_names:
        class_folder = os.path.join(data_dir, class_name)
        for fname in sorted(os.listdir(class_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            img_path = os.path.join(class_folder, fname)
            img = cv2.imread(img_path)
            if img is None:
                skipped += 1
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, img_size, interpolation=cv2.INTER_AREA)
            img_arr = img_resized.astype(np.float32)

            if normalize:
                img_arr /= 255.0

            images.append(img_arr)
            labels.append(label_to_idx[class_name])

    return np.array(images), np.array(labels), class_names, skipped


def split_dataset(X, y, val_ratio=0.15, test_ratio=0.15, seed=42):
    temp_ratio = val_ratio + test_ratio

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=temp_ratio, random_state=seed, stratify=y
    )

    val_share_of_temp = val_ratio / temp_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=(1.0 - val_share_of_temp),
        random_state=seed,
        stratify=y_temp,
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess word sign images and create stratified 70/15/15 splits."
    )
    parser.add_argument("--data-dir", default="dataset_images", help="Input images folder")
    parser.add_argument("--output-dir", default="processed_data", help="Output folder")
    parser.add_argument("--img-size", type=int, default=128, help="Square image size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Keep pixel values in [0, 255] instead of [0, 1]",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Load all subfolders instead of the 8 default target words",
    )
    args = parser.parse_args()

    selected = None if args.all_classes else DEFAULT_WORDS
    img_size = (args.img_size, args.img_size)
    normalize = not args.no_normalize

    X, y, class_names, skipped = load_images_and_labels(
        args.data_dir,
        img_size=img_size,
        normalize=normalize,
        selected_classes=selected,
    )

    if len(X) == 0:
        raise RuntimeError(f"No valid images found under '{args.data_dir}'.")

    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Total loaded samples: {len(X)} | Skipped unreadable files: {skipped}")
    print(f"Image tensor shape: {X.shape}")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
        X, y, val_ratio=0.15, test_ratio=0.15, seed=args.seed
    )

    print(f"Train set:      X={X_train.shape}, y={y_train.shape}")
    print(f"Validation set: X={X_val.shape}, y={y_val.shape}")
    print(f"Test set:       X={X_test.shape}, y={y_test.shape}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "sign_dataset.npz")
    np.savez_compressed(
        out_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=np.array(class_names),
    )
    print(f"Saved processed dataset to {out_path}")


if __name__ == "__main__":
    main()
