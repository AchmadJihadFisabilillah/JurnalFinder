import os
import re
import json
import time
import argparse
import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


def normalize_columns(df):
    df.columns = [str(c).strip().lower() for c in df.columns]

    rename_map = {
        "title": "title",
        "judul": "title",
        "author": "author",
        "authors": "author",
        "penulis": "author",
        "year": "year",
        "tahun": "year",
        "url": "link",
        "link": "link",
        "article url": "link",
        "articleurl": "article_url",
        "fulltexturl": "full_text_url",
        "full text url": "full_text_url",
        "doi": "doi",
        "journal": "journal",
        "source": "journal",
        "publisher": "publisher",
        "abstract": "abstract",
        "abstrak": "abstract",
        "keywords": "keywords",
        "keyword": "keywords",
        "kata kunci": "keywords",
        "index keywords": "keywords",
        "author keywords": "keywords",
    }
    mapped = {}
    for col in df.columns:
        if col in rename_map:
            mapped[col] = rename_map[col]

    return df.rename(columns=mapped)


def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_url(url):
    if not url or str(url).strip() == "" or str(url).lower() == "nan":
        return ""
    try:
        response = requests.get(
            str(url).strip(),
            headers=HEADERS,
            timeout=8,
            allow_redirects=True
        )
        return response.url
    except Exception:
        return str(url).strip()


def extract_meta_content(soup, selectors):
    for selector in selectors:
        tag = soup.select_one(selector)
        if tag:
            content = tag.get("content") or tag.get_text(" ", strip=True)
            content = clean_text(content)
            if len(content) > 30:
                return content
    return ""


def extract_abstract_from_html(url):
    if not url:
        return "", "", "no_link"

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=8,
            allow_redirects=True
        )
        response.raise_for_status()
        final_url = response.url

        soup = BeautifulSoup(response.text, "lxml")

        abstract = extract_meta_content(soup, [
            'meta[name="citation_abstract"]',
            'meta[name="dc.Description"]',
            'meta[name="dc.description"]',
            'meta[name="description"]',
            'meta[property="og:description"]',
            'meta[name="twitter:description"]'
        ])

        if abstract:
            return abstract, final_url, "meta_tag"

        selectors = [
            ".abstract",
            "#abstract",
            "section.abstract",
            "div.abstract",
            "[class*='abstract']",
            "[id*='abstract']"
        ]

        for selector in selectors:
            el = soup.select_one(selector)
            if el:
                text = clean_text(el.get_text(" ", strip=True))
                text = re.sub(r"^(abstract|abstrak)\s*[:.\-]?\s*", "", text, flags=re.I)
                if len(text) > 50:
                    return text, final_url, "dom_selector"

        body_text = clean_text(soup.get_text(" ", strip=True))
        match = re.search(
            r"(?:abstract|abstrak)\s*[:.\-]?\s*(.*?)(?:keywords|kata kunci|introduction|pendahuluan|references|daftar pustaka)",
            body_text,
            flags=re.I
        )
        if match:
            text = clean_text(match.group(1))
            if len(text) > 50:
                return text, final_url, "regex_body"

        return "", final_url, "not_found"

    except Exception:
        return "", url, "error"


def update_progress(progress_file, job_id, current_index, total_rows, title):
    if not progress_file:
        return

    percent_in_step = 0
    if total_rows > 0:
        percent_in_step = int((current_index / total_rows) * 100)

    payload = {
        "job_id": job_id,
        "item_progress": {
            "current": current_index,
            "total": total_rows,
            "percent": percent_in_step
        },
        "message": f"Memproses jurnal {current_index} dari {total_rows}: {title[:80]}"
    }

    # Tulis langsung, tanpa os.replace, supaya tidak bentrok dengan file lock Windows
    try:
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
    except Exception:
        pass


def process_row(row):
    title = clean_text(row.get("title", ""))
    author = clean_text(row.get("author", ""))
    year = clean_text(row.get("year", ""))
    doi = clean_text(row.get("doi", ""))
    journal = clean_text(row.get("journal", ""))
    publisher = clean_text(row.get("publisher", ""))
    abstract_existing = clean_text(row.get("abstract", ""))
    keywords = clean_text(row.get("keywords", ""))

    link = clean_text(row.get("link", ""))
    article_url = clean_text(row.get("article_url", ""))
    full_text_url = clean_text(row.get("full_text_url", ""))

    chosen_link = full_text_url or article_url or link

    # Prioritas: pakai abstract dari CSV dulu
    if abstract_existing and len(abstract_existing) > 30:
        abstract = abstract_existing
        method = "existing_csv"
        final_url = chosen_link
    else:
        final_url = resolve_url(chosen_link) if chosen_link else ""
        abstract, final_url, method = extract_abstract_from_html(final_url or chosen_link)

    abstract_found = bool(abstract)

    return {
        "title": title,
        "author": author,
        "year": year,
        "link": chosen_link,
        "article_url": article_url if article_url else link,
        "full_text_url": full_text_url,
        "final_url": final_url,
        "doi": doi,
        "journal": journal,
        "publisher": publisher,
        "abstract": abstract,
        "keywords": keywords,
        "extract_method": method,
        "abstract_found": abstract_found
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--job-id", default="")
    parser.add_argument("--progress-file", default="")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = normalize_columns(df)

    for col in [
        "title", "author", "year", "link", "article_url", "full_text_url",
        "doi", "journal", "publisher", "abstract", "keywords"
    ]:
        if col not in df.columns:
            df[col] = ""

    results = []
    total_rows = len(df)

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        title = clean_text(row.get("title", "Tanpa judul"))
        update_progress(args.progress_file, args.job_id, idx, total_rows, title)
        results.append(process_row(row))
        time.sleep(0.05)  # biar progress kelihatan bergerak

    result_df = pd.DataFrame(results)

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    result_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    result_df.to_json(args.output_json, orient="records", force_ascii=False, indent=2)

    print(f"[OK] Hasil ekstraksi disimpan ke {args.output_csv}")
    print(f"[OK] Hasil JSON disimpan ke {args.output_json}")


if __name__ == "__main__":
    main()