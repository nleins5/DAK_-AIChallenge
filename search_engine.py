import os
import json
import time
import numpy as np
import torch
from transformers import AutoProcessor, AutoModel
from deep_translator import GoogleTranslator

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

class AICSearchEngine:
    def __init__(self):
        print("Initializing AIC 2026 Search Engine...")
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load CLIP model & processor
        model_name = "openai/clip-vit-base-patch32"
        print(f"Loading CLIP model '{model_name}'...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Load dataset index
        matrix_path = os.path.join(DATA_DIR, "all_clip_features.npy")
        metadata_path = os.path.join(DATA_DIR, "index_metadata.json")
        summary_path = os.path.join(DATA_DIR, "video_summary.json")
        
        if not (os.path.exists(matrix_path) and os.path.exists(metadata_path)):
            raise FileNotFoundError("Dataset index files not found! Run build_index.py first.")
            
        print("Loading CLIP feature matrix...")
        self.features_matrix = np.load(matrix_path).astype(np.float32)
        print(f"Feature matrix shape: {self.features_matrix.shape}")
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
            
        with open(summary_path, 'r', encoding='utf-8') as f:
            self.video_summary = json.load(f)
            
        self.translator = GoogleTranslator(source='auto', target='en')
        print("AIC Search Engine ready!")

    def translate_if_needed(self, text):
        """Translates Vietnamese query text to English if needed for CLIP."""
        if not text or not text.strip():
            return ""
        try:
            translated = self.translator.translate(text)
            return translated if translated else text
        except Exception:
            return text

    def encode_text(self, text):
        """Encodes text into a normalized 512-dim CLIP embedding."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
            if hasattr(out, "pooler_output"):
                text_features = out.pooler_output
            elif hasattr(out, "text_embeds"):
                text_features = out.text_embeds
            elif isinstance(out, torch.Tensor):
                text_features = out
            else:
                text_features = out[0]
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            vec = text_features.cpu().numpy()[0]
        return vec

    def search_textual_kis(self, query_text, top_k=100, filter_author=None):
        """
        Textual Known Item Search (KIS).
        Ranks all 177,321 frames by cosine similarity to text query.
        """
        start_time = time.time()
        english_text = self.translate_if_needed(query_text)
        query_vec = self.encode_text(english_text)
        
        # Compute dot product similarity (matrix is already L2 normalized)
        scores = np.dot(self.features_matrix, query_vec)
        
        if filter_author:
            for idx, meta in enumerate(self.metadata):
                if filter_author.lower() not in meta.get("channel", "").lower():
                    scores[idx] = -1.0

        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            meta = self.metadata[idx]
            results.append({
                "rank": rank + 1,
                "score": float(scores[idx]),
                "video_id": meta["video_id"],
                "frame_idx": meta["frame_idx"],
                "channel": meta["channel"],
                "title": meta["title"],
                "webpage_url": meta["webpage_url"],
                "global_idx": int(idx)
            })
            
        elapsed = (time.time() - start_time) * 1000
        return {
            "query": query_text,
            "translated_query": english_text,
            "latency_ms": round(elapsed, 2),
            "results": results
        }

    def search_trake(self, event_descriptions, top_k=100):
        """
        Temporal Retrieval and Alignment of Key Events (TRAKE).
        Performs multi-event sequence matching per video candidate.
        event_descriptions: list of str, e.g. ["Approach", "Take-off", "Clearance", "Landing"]
        """
        start_time = time.time()
        translated_events = [self.translate_if_needed(e) for e in event_descriptions]
        event_vecs = [self.encode_text(e) for e in translated_events]
        
        # Aggregate scores for each video
        video_trake_scores = []
        
        for video_id, summary in self.video_summary.items():
            s_idx = summary["start_idx"]
            e_idx = summary["end_idx"]
            v_matrix = self.features_matrix[s_idx:e_idx+1] # (frames, 512)
            
            # Compute score matrix for events vs video frames
            event_frame_sims = [np.dot(v_matrix, vec) for vec in event_vecs] # List of N arrays (frames,)
            
            # Find optimal monotonic sequence: f_1 < f_2 < ... < f_N
            N = len(event_descriptions)
            num_frames = v_matrix.shape[0]
            
            if num_frames < N:
                continue
                
            # Dynamic programming / greedy selection for monotonic best frames
            selected_frames = []
            current_min_f = 0
            seq_score = 0.0
            
            for j in range(N):
                sims = event_frame_sims[j]
                # Slice search space to ensure frame_j >= current_min_f
                valid_sims = sims[current_min_f : num_frames - (N - 1 - j)]
                if len(valid_sims) == 0:
                    best_f = current_min_f
                    best_sim = 0.0
                else:
                    rel_f = np.argmax(valid_sims)
                    best_f = current_min_f + rel_f
                    best_sim = sims[best_f]
                    
                selected_frames.append(int(best_f))
                seq_score += best_sim
                current_min_f = best_f + 1
                
            avg_score = seq_score / N
            video_trake_scores.append({
                "video_id": video_id,
                "score": float(avg_score),
                "selected_frames": selected_frames,
                "title": summary["title"],
                "author": summary["author"]
            })
            
        video_trake_scores.sort(key=lambda x: x["score"], reverse=True)
        top_videos = video_trake_scores[:top_k]
        
        elapsed = (time.time() - start_time) * 1000
        return {
            "events": event_descriptions,
            "translated_events": translated_events,
            "latency_ms": round(elapsed, 2),
            "results": top_videos
        }

    @staticmethod
    def calculate_r_score(item, ground_truth, query_type="textual_kis"):
        """
        Official AIC 2026 R-Score implementation.
        ground_truth dict format:
          textual_kis: {"video_id": "L01_V001", "frame_range": [500, 510]}
          qa: {"video_id": "L05_V005", "frame_range": [800, 900], "answer": "màu xanh"}
          trake: {"video_id": "L10_V010", "event_ranges": [[95, 105], [145, 155], [195, 205], [245, 255]]}
        """
        gt_video = ground_truth.get("video_id")
        
        if query_type == "textual_kis":
            # r_i = <video_id>, <frame_id>
            v_i = item.get("video_id")
            f_i = item.get("frame_idx")
            s, e = ground_truth["frame_range"]
            if v_i == gt_video and (s <= f_i <= e):
                return 1.0
            return 0.0
            
        elif query_type == "qa":
            # r_i = <video_id>, <frame_id>, <answer>
            v_i = item.get("video_id")
            f_i = item.get("frame_idx")
            a_i = str(item.get("answer", "")).strip().lower()
            gt_a = str(ground_truth.get("answer", "")).strip().lower()
            s, e = ground_truth["frame_range"]
            if v_i == gt_video and (s <= f_i <= e) and (a_i == gt_a):
                return 1.0
            return 0.0
            
        elif query_type == "trake":
            # r_i = <video_id>, <frame_1>, <frame_2>, ..., <frame_N>
            v_i = item.get("video_id")
            if v_i != gt_video:
                return 0.0
            sub_frames = item.get("selected_frames", [])
            event_ranges = ground_truth.get("event_ranges", [])
            N = len(event_ranges)
            if N == 0:
                return 0.0
            match_count = 0
            for j in range(min(N, len(sub_frames))):
                f_j = sub_frames[j]
                s_j, e_j = event_ranges[j]
                if s_j <= f_j <= e_j:
                    match_count += 1
            return match_count / float(N)
            
        return 0.0

    @staticmethod
    def calculate_final_score(ranked_submissions, ground_truth, query_type="textual_kis"):
        """
        Computes Top-k R-Score (R@k for k in [1, 5, 20, 50, 100]) and Final Score.
        """
        r_scores = [AICSearchEngine.calculate_r_score(sub, ground_truth, query_type) for sub in ranked_submissions]
        
        k_values = [1, 5, 20, 50, 100]
        r_at_k = {}
        
        for k in k_values:
            top_k_slice = r_scores[:k]
            r_at_k[f"R@{k}"] = max(top_k_slice) if top_k_slice else 0.0
            
        final_score = sum(r_at_k.values()) / 5.0
        return {
            "r_at_k": r_at_k,
            "final_score": round(final_score, 4),
            "individual_r_scores": r_scores[:100]
        }

if __name__ == "__main__":
    engine = AICSearchEngine()
    print("Testing Textual KIS search with prompt 'diễn giả phát biểu tại cuộc họp báo'...")
    res = engine.search_textual_kis("diễn giả phát biểu tại cuộc họp báo", top_k=5)
    print("Latency:", res["latency_ms"], "ms")
    print("Translated:", res["translated_query"])
    for r in res["results"]:
        print(f"Rank {r['rank']}: Video {r['video_id']}, Frame {r['frame_idx']} (Score: {r['score']:.4f})")
