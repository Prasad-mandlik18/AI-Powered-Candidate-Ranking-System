import json
import pandas as pd

def load_jsonl(file_path):
    data = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))

    return pd.DataFrame(data)


if __name__ == "__main__":
    df = load_jsonl("data/candidates.jsonl")

    print("=" * 50)
    print("Dataset Shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst Candidate:")
    print(df.iloc[0])