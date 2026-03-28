import os
import re
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def search_journals(dataset_path, query, top_k=None):
    if not os.path.exists(dataset_path):
        return []

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        return []

    df = pd.DataFrame(data)

    required_cols = ["title", "abstract"]
    for col in required_cols:
        if col not in df.columns:
            return []

    optional_cols = [
        "author", "year", "doi", "journal", "publisher",
        "link", "article_url", "abstract_found"
    ]
    for col in optional_cols:
        if col not in df.columns:
            df[col] = ""

    df = df.fillna("")
    df["title_clean"] = df["title"].apply(clean_text)
    df["abstract_clean"] = df["abstract"].apply(clean_text)

    query_clean = clean_text(query)
    if not query_clean:
        # kalau query kosong, tampilkan semua data
        df["similarity"] = 0.0
        results = df.copy()
    else:
        # boost title + abstract
        df["combined_text"] = ((df["title_clean"] + " ") * 3) + df["abstract_clean"]

        documents = df["combined_text"].tolist()

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)
        query_vector = vectorizer.transform([query_clean])

        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
        df["similarity"] = similarities

        # tampilkan SEMUA data, bukan cuma similarity > 0
        results = df.sort_values(by="similarity", ascending=False)

    if top_k is not None:
        results = results.head(top_k)

    output = []
    for _, row in results.iterrows():
        sim_percent = round(float(row["similarity"]) * 100, 2)

        if sim_percent >= 40:
            relevance_label = "Sangat Relevan"
        elif sim_percent >= 20:
            relevance_label = "Relevan"
        elif sim_percent > 0:
            relevance_label = "Kurang Relevan"
        else:
            relevance_label = "Tidak Relevan"

        output.append({
            "title": row.get("title", ""),
            "author": row.get("author", ""),
            "year": row.get("year", ""),
            "doi": row.get("doi", ""),
            "journal": row.get("journal", ""),
            "publisher": row.get("publisher", ""),
            "link": row.get("link", ""),
            "article_url": row.get("article_url", ""),
            "abstract": row.get("abstract", ""),
            "abstract_found": row.get("abstract_found", ""),
            "similarity": sim_percent,
            "relevance_label": relevance_label
        })

    return output