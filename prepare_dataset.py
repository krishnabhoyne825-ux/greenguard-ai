
from pathlib import Path
import csv
from sklearn.model_selection import train_test_split

SOURCE = Path(r"C:\Users\Krishna\Downloads\PlantVillage-Dataset-master\raw\color")
OUTPUT = Path("dataset")

def main():
    paths = []
    labels = []

    for folder in sorted(SOURCE.iterdir()):
        if folder.is_dir():
            for file in folder.iterdir():
                if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    paths.append(str(file.resolve()))
                    labels.append(folder.name)

    print("Total images:", len(paths))
    print("Total classes:", len(set(labels)))

    train_x, temp_x, train_y, temp_y = train_test_split(
        paths, labels, test_size=0.30,
        stratify=labels, random_state=42
    )

    val_x, test_x, val_y, test_y = train_test_split(
        temp_x, temp_y, test_size=0.50,
        stratify=temp_y, random_state=42
    )

    OUTPUT.mkdir(exist_ok=True)

    for name, x, y in [
        ("train.csv", train_x, train_y),
        ("validation.csv", val_x, val_y),
        ("test.csv", test_x, test_y)
    ]:
        with open(OUTPUT / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label"])
            writer.writerows(zip(x, y))

        print(name, ":", len(x), "images")

    print("Dataset preparation completed!")

if __name__ == "__main__":
    main()
