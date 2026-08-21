import os
import glob
import json
import zipfile
import io
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DOWNLOADS_DIR = "/Users/lananh/Downloads"

ZIP_PATH = os.path.join(DOWNLOADS_DIR, "clip-features-32-aic25-b1.zip")
MEDIA_INFO_DIR = os.path.join(DOWNLOADS_DIR, "media-info")
KEYFRAMES_DIR = os.path.join(DOWNLOADS_DIR, "keyframes")

def build_dataset_index():
    print("Starting index build for AIC 2026 Batch 1 CLIP ViT-B/32 dataset...")
    start_time = time.time()
    
    # 1. Load media-info metadata
    print("Loading YouTube media-info metadata...")
    media_metadata = {}
    if os.path.exists(MEDIA_INFO_DIR):
        json_files = glob.glob(os.path.join(MEDIA_INFO_DIR, "*.json"))
        for jf in json_files:
            video_id = os.path.splitext(os.path.basename(jf))[0]
            try:
                with open(jf, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                    media_metadata[video_id] = {
                        "author": info.get("author", ""),
                        "title": info.get("title", info.get("description", "").split('\n')[0] if info.get("description") else ""),
                        "description": info.get("description", "")[:300],
                        "webpage_url": info.get("webpage_url", f"https://www.youtube.com/watch?v={info.get('id', '')}")
                    }
            except Exception as e:
                pass
    print(f"Loaded metadata for {len(media_metadata)} videos.")
    
    # 2. Extract and concatenate CLIP feature matrices
    print("Reading CLIP features from ZIP archive...")
    feature_vectors = []
    index_metadata = []
    video_summary = {}
    
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        file_names = sorted([f for f in z.namelist() if f.endswith('.npy')])
        total_files = len(file_names)
        print(f"Found {total_files} video feature (.npy) files.")
        
        global_counter = 0
        for i, fname in enumerate(file_names):
            # Extract video_id from filename, e.g. clip-features-32/L21_V001.npy -> L21_V001
            base_name = os.path.basename(fname)
            video_id = os.path.splitext(base_name)[0]
            
            data_bytes = z.read(fname)
            arr = np.load(io.BytesIO(data_bytes)).astype(np.float32)
            
            # Normalize vectors just in case
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr_norm = arr / norms
            
            num_frames = arr_norm.shape[0]
            start_idx = global_counter
            
            v_meta = media_metadata.get(video_id, {})
            
            for f_idx in range(num_frames):
                feature_vectors.append(arr_norm[f_idx])
                index_metadata.append({
                    "global_idx": global_counter,
                    "video_id": video_id,
                    "frame_idx": f_idx,
                    "channel": v_meta.get("author", ""),
                    "title": v_meta.get("title", ""),
                    "webpage_url": v_meta.get("webpage_url", "")
                })
                global_counter += 1
            
            end_idx = global_counter - 1
            video_summary[video_id] = {
                "num_frames": num_frames,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "author": v_meta.get("author", ""),
                "title": v_meta.get("title", "")
            }
            
            if (i + 1) % 200 == 0 or (i + 1) == total_files:
                print(f"Processed {i+1}/{total_files} videos ({global_counter} frames)...")

    # 3. Save unified matrix & index metadata
    full_matrix = np.array(feature_vectors, dtype=np.float32)
    print(f"Final feature matrix shape: {full_matrix.shape}")
    
    matrix_out_path = os.path.join(DATA_DIR, "all_clip_features.npy")
    metadata_out_path = os.path.join(DATA_DIR, "index_metadata.json")
    video_summary_out_path = os.path.join(DATA_DIR, "video_summary.json")
    
    np.save(matrix_out_path, full_matrix)
    print(f"Saved feature matrix to {matrix_out_path}")
    
    with open(metadata_out_path, 'w', encoding='utf-8') as f:
        json.dump(index_metadata, f, ensure_ascii=False)
    print(f"Saved index metadata to {metadata_out_path}")
    
    with open(video_summary_out_path, 'w', encoding='utf-8') as f:
        json.dump(video_summary, f, ensure_ascii=False, indent=2)
    print(f"Saved video summary to {video_summary_out_path}")
    
    elapsed = time.time() - start_time
    print(f"Index build completed in {elapsed:.2f} seconds!")

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    build_dataset_index()
