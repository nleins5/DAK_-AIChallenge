import os
import glob
from search_engine import AICSearchEngine
from pack_submission import save_query_csv, package_submission_zip, clear_submissions

def process_sotuyen1():
    print("=== Initializing AIC Search Engine for Sơ Tuyển 1 ===")
    engine = AICSearchEngine()
    
    query_files = sorted(glob.glob("sotuyen1_queries/*.txt"))
    print(f"Found {len(query_files)} query files in sotuyen1_queries/")

    # Clear old files in submission directory first
    clear_submissions()

    for idx, fpath in enumerate(query_files, 1):
        filename = os.path.basename(fpath)
        query_id = os.path.splitext(filename)[0] # e.g. query-p1-1-kis
        
        with open(fpath, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        
        full_text = "\n".join(lines)
        print(f"\n[{idx}/{len(query_files)}] Processing: {query_id}")

        if "-kis" in query_id:
            query_type = "textual_kis"
            res = engine.search_textual_kis(full_text, top_k=100)
            csv_content = AICSearchEngine.format_submission_csv(res["results"], query_type=query_type)
        
        elif "-qa" in query_id:
            query_type = "qa"
            # For QA, use text as query and attempt search
            res = engine.search_qa(full_text, top_k=100)
            csv_content = AICSearchEngine.format_submission_csv(res["results"], query_type=query_type)

        elif "-trake" in query_id:
            query_type = "trake"
            # Extract events (lines starting with E1, E2, etc. or lines after line 1)
            events = []
            for l in lines:
                if l.startswith("E") and len(l) > 2 and l[1].isdigit():
                    # Strip E1, E2 prefix
                    parts = l.split(" ", 1)
                    events.append(parts[1] if len(parts) > 1 else l)
            if not events:
                events = lines[1:] if len(lines) > 1 else [lines[0]]
            
            print(f"   Extracted {len(events)} events for TRAKE query.")
            res = engine.search_trake(events, top_k=100)
            csv_content = AICSearchEngine.format_submission_csv(res["results"], query_type=query_type)

        else:
            print(f"   Warning: Unknown query type for {query_id}, defaulting to KIS.")
            query_type = "textual_kis"
            res = engine.search_textual_kis(full_text, top_k=100)
            csv_content = AICSearchEngine.format_submission_csv(res["results"], query_type=query_type)

        saved_path = save_query_csv(f"{query_id}.csv", csv_content)
        print(f"   Saved: {saved_path} ({len(res['results'])} rows)")

    # Package into submission.zip
    zip_path = package_submission_zip()
    print(f"\n=== SUCCESS! Packaged all 25 queries into: {zip_path} ===")

if __name__ == "__main__":
    process_sotuyen1()
