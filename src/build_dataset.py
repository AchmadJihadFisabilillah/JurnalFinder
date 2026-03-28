import os
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--csv-output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = [
        "title", "author", "year", "doi", "journal", "publisher",
        "link", "article_url", "full_text_url", "final_url",
        "abstract", "keywords", "extract_method", "abstract_found"
    ]

    for col in required:
        if col not in df.columns:
            df[col] = ""

    df = df.fillna("")
    df["title"] = df["title"].astype(str)
    df["title"] = df["title"].apply(lambda x: x.strip() if x.strip() else "No Title")

    df.insert(0, "id", range(1, len(df) + 1))

    dataset_df = df[[
        "id",
        "title",
        "author",
        "year",
        "doi",
        "journal",
        "publisher",
        "link",
        "article_url",
        "full_text_url",
        "final_url",
        "abstract",
        "keywords",
        "extract_method",
        "abstract_found"
    ]]

    os.makedirs(os.path.dirname(args.json_output), exist_ok=True)
    dataset_df.to_csv(args.csv_output, index=False, encoding="utf-8-sig")
    dataset_df.to_json(args.json_output, orient="records", force_ascii=False, indent=2)

    print(f"[OK] Dataset CSV disimpan ke {args.csv_output}")
    print(f"[OK] Dataset JSON disimpan ke {args.json_output}")


if __name__ == "__main__":
    main()