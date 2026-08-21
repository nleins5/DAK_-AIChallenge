import os
import glob
import json
import zipfile
import io
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DOWNLOADS_DIR = os.path.expanduser("~/Downloads")

ZIP_PATH = os.path.join(DOWNLOADS_DIR, "clip-features-32-aic25-b1.zip")
MEDIA_INFO_DIR = os.path.join(DOWNLOADS_DIR, "media-info")


def build_dataset_index():
    print("[+] Building vector index for AIC2026 Batch 1 dataset...")
    start_time = time.time()

    # load youtube metadata
    media_metadata = {}
    if os.path.exists(MEDIA_INFO_DIR):
        json_files = glob.glob(os.path.join(MEDIA_INFO_DIR, "*.json"))
        for jf in json_files:
            video_id = os.path.splitext(os.path.basename(jf))[0]
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    info = json.load(f)
                    title = info.get("title", "")
                    if not title and info.get("description"):
                        title = info.get("description").split("\n")[0]
                    media_metadata[video_id] = {
                        "author": info.get("author", ""),
                        "title": title,
                        "description": info.get("description", "")[:300],
                        "webpage_url": info.get(
                            "webpage_url",
                            f"https://www.youtube.com/watch?v={info.get('id', '')}",
                        ),
                    }
            except Exception:
                pass
    print(f"[+] Loaded metadata for {len(media_metadata)} videos.")

    feature_vectors = []
    index_metadata = []
    video_summary = {}

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        file_names = sorted([f for f in z.namelist() if f.endswith(".npy")])
        total_files = len(file_names)
        print(f"[+] Found {total_files} feature files (.npy).")

        global_counter = 0
        for i, fname in enumerate(file_names):
            base_name = os.path.basename(fname)
            video_id = os.path.splitext(base_name)[0]

            data_bytes = z.read(fname)
            arr = np.load(io.BytesIO(data_bytes)).astype(np.float32)

            # L2 normalize vectors
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr_norm = arr / norms

            num_frames = arr_norm.shape[0]
            start_idx = global_counter

            v_meta = media_metadata.get(video_id, {})

            for f_idx in range(num_frames):
                feature_vectors.append(arr_norm[f_idx])
                index_metadata.append(
                    {
                        "global_idx": global_counter,
                        "video_id": video_id,
                        "frame_idx": f_idx,
                        "channel": v_meta.get("author", ""),
                        "title": v_meta.get("title", ""),
                        "webpage_url": v_meta.get("webpage_url", ""),
                    }
                )
                global_counter += 1

            end_idx = global_counter - 1
            video_summary[video_id] = {
                "num_frames": num_frames,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "author": v_meta.get("author", ""),
                "title": v_meta.get("title", ""),
            }

            if (i + 1) % 250 == 0 or (i + 1) == total_files:
                print(f"    - Processed {i+1}/{total_files} videos ({global_counter} keyframes)...")

    # save numpy matrix and metadata
    full_matrix = np.array(feature_vectors, dtype=np.float32)
    print(f"[+] Final matrix shape: {full_matrix.shape}")

    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(os.path.join(DATA_DIR, "all_clip_features.npy"), full_matrix)
    
    with open(os.path.join(DATA_DIR, "index_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(index_metadata, f, ensure_ascii=False)

    with open(os.path.join(DATA_DIR, "video_summary.json"), "w", encoding="utf-8") as f:
        json.dump(video_summary, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time
    print(f"[+] Index build finished in {elapsed:.2f}s!")


if __name__ == "__main__":
    build_dataset_index()
