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
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[+] Initializing search engine on device: {self.device}")

        model_name = "openai/clip-vit-base-patch32"
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        matrix_path = os.path.join(DATA_DIR, "all_clip_features.npy")
        metadata_path = os.path.join(DATA_DIR, "index_metadata.json")
        summary_path = os.path.join(DATA_DIR, "video_summary.json")

        if not (os.path.exists(matrix_path) and os.path.exists(metadata_path)):
            raise FileNotFoundError("Index files missing. Run build_index.py first.")

        self.features_matrix = np.load(matrix_path).astype(np.float32)
        print(f"[+] Loaded feature matrix: {self.features_matrix.shape}")

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        with open(summary_path, "r", encoding="utf-8") as f:
            self.video_summary = json.load(f)

        self.translator = GoogleTranslator(source="auto", target="en")

    def translate_query(self, text: str) -> str:
        if not text or not text.strip():
            return ""
        try:
            res = self.translator.translate(text)
            return res if res else text
        except Exception:
            return text

    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
            if hasattr(out, "pooler_output"):
                feat = out.pooler_output
            elif hasattr(out, "text_embeds"):
                feat = out.text_embeds
            elif isinstance(out, torch.Tensor):
                feat = out
            else:
                feat = out[0]
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat.cpu().numpy()[0]

    def search_textual_kis(self, query_text: str, top_k: int = 100, filter_author: str = None):
        t0 = time.time()
        en_text = self.translate_query(query_text)
        query_vec = self.encode_text(en_text)

        # Dot product with pre-normalized matrix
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

        latency = (time.time() - t0) * 1000
        return {
            "query": query_text,
            "translated_query": en_text,
            "latency_ms": round(latency, 2),
            "results": results
        }

    def search_trake(self, event_descriptions: list, top_k: int = 100):
        t0 = time.time()
        translated_events = [self.translate_query(e) for e in event_descriptions]
        event_vecs = [self.encode_text(e) for e in translated_events]

        video_trake_scores = []
        N = len(event_descriptions)

        for video_id, summary in self.video_summary.items():
            s_idx = summary["start_idx"]
            e_idx = summary["end_idx"]
            v_matrix = self.features_matrix[s_idx:e_idx+1]
            num_frames = v_matrix.shape[0]

            if num_frames < N:
                continue

            event_frame_sims = [np.dot(v_matrix, vec) for vec in event_vecs]

            # Monotonic frame selection (t_1 < t_2 < ... < t_N)
            selected_frames = []
            curr_min_f = 0
            seq_score = 0.0

            for j in range(N):
                sims = event_frame_sims[j]
                valid_sims = sims[curr_min_f : num_frames - (N - 1 - j)]
                if len(valid_sims) == 0:
                    best_f = curr_min_f
                    best_sim = 0.0
                else:
                    rel_f = np.argmax(valid_sims)
                    best_f = curr_min_f + rel_f
                    best_sim = sims[best_f]

                selected_frames.append(int(best_f))
                seq_score += best_sim
                curr_min_f = best_f + 1

            avg_score = seq_score / N
            video_trake_scores.append({
                "video_id": video_id,
                "score": float(avg_score),
                "selected_frames": selected_frames,
                "title": summary["title"],
                "author": summary["author"]
            })

        video_trake_scores.sort(key=lambda x: x["score"], reverse=True)
        latency = (time.time() - t0) * 1000

        return {
            "events": event_descriptions,
            "translated_events": translated_events,
            "latency_ms": round(latency, 2),
            "results": video_trake_scores[:top_k]
        }

    def search_qa(self, query_text: str, question: str = "", answer: str = "", top_k: int = 100):
        combined = f"{query_text} {question}".strip()
        kis_res = self.search_textual_kis(combined, top_k=top_k)
        for item in kis_res["results"]:
            item["answer"] = answer
        kis_res["question"] = question
        kis_res["answer"] = answer
        return kis_res

    @staticmethod
    def format_submission_csv(results: list, query_type: str = "textual_kis") -> str:
        lines = []
        for item in results[:100]:
            v_id = item.get("video_id", "")
            if query_type == "textual_kis":
                f_idx = item.get("frame_idx", 0)
                lines.append(f"{v_id},{f_idx}")
            elif query_type == "qa":
                f_idx = item.get("frame_idx", 0)
                ans = item.get("answer", "")
                lines.append(f"{v_id},{f_idx},{ans}")
            elif query_type == "trake":
                frames = item.get("selected_frames", [])
                frames_str = ",".join(str(f) for f in frames)
                lines.append(f"{v_id},{frames_str}")
        return "\n".join(lines)

    @staticmethod
    def calculate_r_score(item: dict, ground_truth: dict, query_type: str = "textual_kis") -> float:
        gt_video = ground_truth.get("video_id")

        if query_type == "textual_kis":
            v_i = item.get("video_id")
            f_i = item.get("frame_idx")
            s, e = ground_truth["frame_range"]
            return 1.0 if (v_i == gt_video and s <= f_i <= e) else 0.0

        elif query_type == "qa":
            v_i = item.get("video_id")
            f_i = item.get("frame_idx")
            a_i = str(item.get("answer", "")).strip().lower()
            gt_a = str(ground_truth.get("answer", "")).strip().lower()
            s, e = ground_truth["frame_range"]
            return 1.0 if (v_i == gt_video and s <= f_i <= e and a_i == gt_a) else 0.0

        elif query_type == "trake":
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
                if event_ranges[j][0] <= sub_frames[j] <= event_ranges[j][1]:
                    match_count += 1
            return match_count / float(N)

        return 0.0

    @staticmethod
    def calculate_final_score(ranked_submissions: list, ground_truth: dict, query_type: str = "textual_kis") -> dict:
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
