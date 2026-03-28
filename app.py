import os
import json
import uuid
import threading
import subprocess
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, render_template, request, redirect, url_for, jsonify

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

INPUT_FOLDER = os.path.join(BASE_DIR, "input")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
SRC_FOLDER = os.path.join(BASE_DIR, "src")
PROGRESS_FOLDER = os.path.join(BASE_DIR, "progress")

os.makedirs(INPUT_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(PROGRESS_FOLDER, exist_ok=True)

EXTRACT_SCRIPT = os.path.join(SRC_FOLDER, "extract_abstracts.py")
BUILD_SCRIPT = os.path.join(SRC_FOLDER, "build_dataset.py")

LAST_RESULTS_JSON = os.path.join(OUTPUT_FOLDER, "hasil_ekstraksi.json")
LAST_RESULTS_CSV = os.path.join(OUTPUT_FOLDER, "hasil_ekstraksi.csv")
FINAL_DATASET_JSON = os.path.join(OUTPUT_FOLDER, "dataset_jurnal.json")
FINAL_DATASET_CSV = os.path.join(OUTPUT_FOLDER, "dataset_jurnal.csv")


def progress_file_path(job_id):
    return os.path.join(PROGRESS_FOLDER, f"{job_id}.json")

def item_progress_file_path(job_id):
    return os.path.join(PROGRESS_FOLDER, f"{job_id}_items.json")


def write_progress(job_id, step, total_steps, status, message, done=False, error=None, item_progress=None):
    payload = {
        "job_id": job_id,
        "step": step,
        "total_steps": total_steps,
        "status": status,
        "message": message,
        "done": done,
        "error": error
    }

    if item_progress is not None:
        payload["item_progress"] = item_progress

    final_path = progress_file_path(job_id)
    temp_path = final_path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    os.replace(temp_path, final_path)

def set_step_progress(job_id, step, total_steps, message):
    write_progress(job_id, step, total_steps, "running", message)

def run_pipeline_with_progress(job_id, input_csv_path):
    python_exe = "python"

    try:
        write_progress(job_id, 1, 5, "running", "Membaca file CSV Publish or Perish")
        write_progress(job_id, 2, 5, "running", "Menyiapkan ekstraksi metadata jurnal")
        write_progress(job_id, 3, 5, "running", "Mengambil abstract jurnal")

        cmd_extract = [
            python_exe,
            EXTRACT_SCRIPT,
            "--input", input_csv_path,
            "--output-csv", LAST_RESULTS_CSV,
            "--output-json", LAST_RESULTS_JSON,
            "--job-id", job_id,
            "--progress-file", item_progress_file_path(job_id)
        ]

        result_extract = subprocess.run(
            cmd_extract,
            capture_output=True,
            text=True,
            cwd=BASE_DIR
        )

        if result_extract.returncode != 0:
            raise RuntimeError(
                "Gagal menjalankan extract_abstracts.py\n"
                f"STDOUT:\n{result_extract.stdout}\n\nSTDERR:\n{result_extract.stderr}"
            )

        write_progress(job_id, 4, 5, "running", "Membangun dataset JSON")

        cmd_build = [
            python_exe,
            BUILD_SCRIPT,
            "--input", LAST_RESULTS_CSV,
            "--json-output", FINAL_DATASET_JSON,
            "--csv-output", FINAL_DATASET_CSV
        ]

        result_build = subprocess.run(
            cmd_build,
            capture_output=True,
            text=True,
            cwd=BASE_DIR
        )

        if result_build.returncode != 0:
            raise RuntimeError(
                "Gagal menjalankan build_dataset.py\n"
                f"STDOUT:\n{result_build.stdout}\n\nSTDERR:\n{result_build.stderr}"
            )

        write_progress(job_id, 5, 5, "running", "Menyiapkan halaman hasil")

        write_progress(
            job_id,
            5,
            5,
            "success",
            "Proses selesai. Mengarahkan ke halaman hasil...",
            done=True
        )

    except Exception as e:
        write_progress(
            job_id,
            0,
            5,
            "error",
            "Terjadi kesalahan saat memproses dataset.",
            done=True,
            error=str(e)
        )

def load_json_list(path):
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return []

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
        "link", "article_url", "abstract_found", "keywords"
    ]

    for col in optional_cols:
        if col not in df.columns:
            df[col] = ""

    df = df.fillna("")
    df["title_clean"] = df["title"].apply(clean_text)
    df["abstract_clean"] = df["abstract"].apply(clean_text)
    df["keywords_clean"] = df["keywords"].apply(clean_text)

    query_clean = clean_text(query)
    if not query_clean:
        return []

    # Boost title + abstract
    df["combined_text"] = (
        ((df["title_clean"] + " ") * 3) +
        df["abstract_clean"] + " " +
        ((df["keywords_clean"] + " ") * 2)
    )

    documents = df["combined_text"].tolist()

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query_clean])

    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    df["similarity"] = similarities

    results = df[df["similarity"] > 0].sort_values(by="similarity", ascending=False)

    # kalau top_k None, ambil semua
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


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("upload.html", message="Tidak ada file yang dikirim.")

        file = request.files["file"]

        if not file or file.filename.strip() == "":
            return render_template("upload.html", message="Silakan pilih file CSV terlebih dahulu.")

        if not file.filename.lower().endswith(".csv"):
            return render_template("upload.html", message="File harus berformat CSV.")

        input_csv_path = os.path.join(INPUT_FOLDER, file.filename)
        file.save(input_csv_path)

        job_id = str(uuid.uuid4())
        write_progress(job_id, 0, 5, "queued", "Menunggu proses dimulai...")

        thread = threading.Thread(
            target=run_pipeline_with_progress,
            args=(job_id, input_csv_path),
            daemon=True
        )
        thread.start()

        return redirect(url_for("progress_page", job_id=job_id))

    return render_template("upload.html")


@app.route("/progress/<job_id>")
def progress_page(job_id):
    return render_template("progress.html", job_id=job_id)


@app.route("/progress-status/<job_id>")
def progress_status(job_id):
    main_path = progress_file_path(job_id)
    item_path = item_progress_file_path(job_id)

    try:
        if not os.path.exists(main_path):
            return jsonify({
                "job_id": job_id,
                "step": 0,
                "total_steps": 5,
                "status": "queued",
                "message": "Menunggu file progress dibuat...",
                "done": False,
                "error": None
            })

        with open(main_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            return jsonify({
                "job_id": job_id,
                "step": 0,
                "total_steps": 5,
                "status": "queued",
                "message": "File progress masih kosong, menunggu proses...",
                "done": False,
                "error": None
            })

        data = json.loads(content)

        # Ambil progress item kalau ada, tapi jangan bikin error kalau file sedang ditulis
        if os.path.exists(item_path):
            try:
                with open(item_path, "r", encoding="utf-8") as f:
                    item_content = f.read().strip()

                if item_content:
                    item_data = json.loads(item_content)

                    if data.get("step") == 3 and data.get("status") == "running":
                        if item_data.get("message"):
                            data["message"] = item_data["message"]
                        if item_data.get("item_progress"):
                            data["item_progress"] = item_data["item_progress"]

            except Exception:
                # Abaikan kalau file item sedang ditulis / JSON belum lengkap
                pass

        return jsonify(data)

    except Exception as e:
        return jsonify({
            "job_id": job_id,
            "step": 0,
            "total_steps": 5,
            "status": "error",
            "message": "Gagal membaca progress.",
            "done": True,
            "error": str(e)
        }), 200

@app.route("/results")
def results():
    journals = load_json_list(FINAL_DATASET_JSON)
    total = len(journals)
    return render_template("results.html", journals=journals, total=total)

@app.route("/search", methods=["GET", "POST"])
def search():
    query = ""
    results_data = []

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        results_data = search_journals(FINAL_DATASET_JSON, query, top_k=None)

    return render_template(
        "search.html",
        query=query,
        results=results_data,
        total=len(results_data)
    )

if __name__ == "__main__":
    app.run(debug=True)