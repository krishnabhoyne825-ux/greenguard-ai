
import pandas as pd
from pathlib import Path

for filename in ["train.csv", "validation.csv", "test.csv"]:
    df = pd.read_csv(Path("dataset") / filename)

    missing = sum(
        not Path(p).is_file()
        for p in df["filepath"]
    )

    print(f"\n{filename}")
    print("Images:", len(df))
    print("Classes:", df["label"].nunique())
    print("Missing files:", missing)

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

print("\nVerification completed!")
