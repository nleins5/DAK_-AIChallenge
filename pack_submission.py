import os
import zipfile
import shutil
import argparse

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSION_DIR = os.path.join(PROJECT_DIR, "submission")
ZIP_OUTPUT_PATH = os.path.join(PROJECT_DIR, "submission.zip")


def create_submission_folder() -> str:
    if not os.path.exists(SUBMISSION_DIR):
        os.makedirs(SUBMISSION_DIR, exist_ok=True)
    return SUBMISSION_DIR


def save_query_csv(query_id: str, csv_content: str) -> str:
    create_submission_folder()
    filename = query_id if query_id.endswith(".csv") else f"{query_id}.csv"
    file_path = os.path.join(SUBMISSION_DIR, filename)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(csv_content.strip() + "\n")
    return file_path


def package_submission_zip(output_zip: str = ZIP_OUTPUT_PATH) -> str:
    create_submission_folder()
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(SUBMISSION_DIR):
            for file in files:
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, PROJECT_DIR)
                zipf.write(file_path, arcname=rel_path)
    return output_zip


def clear_submissions():
    if os.path.exists(SUBMISSION_DIR):
        shutil.rmtree(SUBMISSION_DIR)
        create_submission_folder()
    if os.path.exists(ZIP_OUTPUT_PATH):
        os.remove(ZIP_OUTPUT_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIC 2026 Submission Packager")
    parser.add_argument("--pack", action="store_true", help="Package submission directory into submission.zip")
    parser.add_argument("--clear", action="store_true", help="Clear submission directory and zip artifact")
    args = parser.parse_args()

    if args.clear:
        clear_submissions()
        print("Cleared submission directory and archives.")

    if args.pack or not args.clear:
        out = package_submission_zip()
        print(f"Submission packaged successfully: {out}")

