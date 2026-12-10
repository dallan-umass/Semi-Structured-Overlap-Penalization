import json
import os
import pandas as pd

## This code iterates through each stark subset and each human/synth category,
## and generates jsons containing {qid, qtext, rank, docid, bm25 score, doc_fields} for
## each query, doc pair

def load_queries_map(csv_path: str) -> dict[str, str]:
    df = pd.read_csv(csv_path)
    return {
        str(row["id"]): "" if pd.isna(row["query"]) else str(row["query"])
        for _, row in df.iterrows()
    }


def extract_run_split(runs_data: dict, subset: str, gen: str) -> dict:
    root = runs_data.get("bm25", runs_data.get("bm_25", runs_data))
    return root.get(subset, {}).get(gen, {})


def load_needed_nodes_jsonl(jsonl_path: str, needed_ids: set[str]) -> dict[str, dict]:
    """Stream a JSONL node file and keep only records whose ID is in needed_ids."""
    nodes: dict[str, dict] = {}
    if not needed_ids:
        return nodes

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            raw_id = rec.get("node_id", rec.get("node_id"))
            if raw_id is None:
                continue
            str_id = str(raw_id)
            if str_id in needed_ids:
                nodes[str_id] = rec
                if len(nodes) == len(needed_ids):
                    break
    return nodes


def export_split_jsonl(
    run_split: dict,
    queries_split: dict[str, str],
    nodes_by_id: dict[str, dict],
    output_jsonl_path: str,
) -> tuple[int, int]:
    """Write joined rows for one (subset, gen) split. Returns (rows_written, missing_docs)."""
    written = 0
    missing_docs = 0

    os.makedirs(os.path.dirname(output_jsonl_path) or ".", exist_ok=True)
    with open(output_jsonl_path, "w", encoding="utf-8") as out_f:
        for qid, doc_scores in run_split.items():
            if not isinstance(doc_scores, dict):
                continue
            qid_str = str(qid)
            q_text = queries_split.get(qid_str, "")

            ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            for rank_idx, (doc_id, score) in enumerate(ranked_docs, start=1):
                doc_id_str = str(doc_id)
                doc_obj = nodes_by_id.get(doc_id_str)
                if doc_obj is None:
                    missing_docs += 1

                row_out = {
                    "query_id": qid,
                    "query_text": q_text,
                    "rank": rank_idx,
                    "doc_id": doc_id,
                    "bm25_score": float(score),
                    "doc": doc_obj,
                }
                out_f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                written += 1

    return written, missing_docs


def run_all_subsets_and_splits(
    subsets: list[str],
    gens: list[str],
    runs_json_path: str = "bm25_runs.json",
) -> None:
    with open(runs_json_path, "r", encoding="utf-8") as f:
        runs_data = json.load(f)

    for subset in subsets:
        nodes_jsonl_path = os.path.join(subset, f"stark_{subset}_nodes_flat_rels.jsonl")
        if not os.path.exists(nodes_jsonl_path):
            print(f"[{subset}] Missing nodes file: {nodes_jsonl_path} (skipping subset)")
            continue

        # Collect all doc_ids needed across both synth and human for this subset
        subset_needed_ids: set[str] = set()
        split_runs: dict[str, dict] = {}
        for g in gens:
            r_split = extract_run_split(runs_data, subset=subset, gen=g)
            split_runs[g] = r_split
            for doc_scores in r_split.values():
                if isinstance(doc_scores, dict):
                    subset_needed_ids.update(str(doc_id) for doc_id in doc_scores.keys())

        # Scan the subset's node JSONL once for both splits, then release it
        nodes_by_id = load_needed_nodes_jsonl(nodes_jsonl_path, subset_needed_ids)

        for g in gens:
            queries_csv_path = (
                os.path.join(subset, f"stark_qa_{subset}.csv")
                if g == "synth"
                else os.path.join(subset, f"stark_qa_human_{subset}.csv")
            )
            if not os.path.exists(queries_csv_path):
                print(f"[{subset}/{g}] Missing queries CSV: {queries_csv_path} (skipping split)")
                continue

            queries_split = load_queries_map(queries_csv_path)
            out_path = os.path.join(subset, f"bm25_{subset}_{g}_joined.jsonl")

            written, missing_docs = export_split_jsonl(
                run_split=split_runs[g],
                queries_split=queries_split,
                nodes_by_id=nodes_by_id,
                output_jsonl_path=out_path,
            )
            print(
                f"[{subset}/{g}] Wrote {written} rows to {out_path} "
                f"(missing_docs={missing_docs})"
            )

        # Free subset node map before moving to the next dataset
        del nodes_by_id, split_runs, subset_needed_ids


if __name__ == "__main__":
    run_all_subsets_and_splits(
        subsets=["prime", "mag", "amazon"],
        gens=["human", "synth"],
        runs_json_path="bm25_runs.json",
    )