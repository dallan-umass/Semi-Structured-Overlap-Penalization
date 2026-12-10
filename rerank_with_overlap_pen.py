import json
import os
os.environ["GEOMSTATS_BACKEND"] = "numpy"

import numpy as np
import geomstats.backend as gs
from sklearn.feature_extraction.text import CountVectorizer
from geomstats.information_geometry.categorical import CategoricalDistributions
from collections import defaultdict

BASE_BETA = 2.25 # hyperparameter for overlap penalization
ALPHA = 1e-3 # manifold smoothing parameter
MANIFOLD_CACHE: dict[int, CategoricalDistributions] = {} # manifold cache for efficiency

# Base analyzer for extracting query terms consistently
BASE_ANALYZER = CountVectorizer(lowercase=True).build_analyzer()
QUERY_TERMS_CACHE: dict[str, list[str]] = {} # query term cache for efficiency

# Smallest subset, use for testing
#subsets = ["prime"]
#gen = ["human"]

subsets = ["prime", "mag", "amazon"]
gen = ["human", "synth"]

runs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))

def get_categorical_manifold(dim: int) -> CategoricalDistributions:
    manifold = MANIFOLD_CACHE.get(dim)
    if manifold is None:
        manifold = CategoricalDistributions(dim=dim)
        MANIFOLD_CACHE[dim] = manifold
    return manifold

def get_query_terms(query_text: str | None) -> list[str]:
    q = "" if query_text is None else str(query_text)
    terms = QUERY_TERMS_CACHE.get(q)
    if terms is None:
        terms = list(dict.fromkeys(BASE_ANALYZER(q)))
        QUERY_TERMS_CACHE[q] = terms
    return terms

# Get the penalty ( sum(\pi - FR(i, j)) / \beta ) for all unique pairs i < j
# FR is the distance on a statistical manifold by the Fisher-Rao metric
def pairwise_overlap_penalty(query_distributions, beta):
    n_fields, n_terms = query_distributions.shape
    dim = n_terms - 1
    if n_fields < 2 or dim < 1:
        return 0.0

    # Only need upper triangular pairs
    idx_i, idx_j = np.triu_indices(n_fields, k=1)

    # Get statistical manifold
    metric = get_categorical_manifold(dim).metric

    # Batch distance over all unique pairs (i, j) with i < j
    dists = np.asarray(metric.dist(query_distributions[idx_i], query_distributions[idx_j]))
    penalties = (np.pi - dists) / beta # calculate penalties
    return float(np.sum(penalties)) # return sum of penaltieis

# Helper function for extracting doc fields as strings
def flatten_field(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        return " ".join(flatten_field(x) for x in val)
    if isinstance(val, dict):
        return " ".join(flatten_field(x) for x in val.values())
    return str(val)

# Get beta value based on number of fields
def get_beta(n_fields, base_beta):
    n_pairs = n_fields * (n_fields - 1) / 2 # number of unique pairs
    return base_beta * n_pairs

# Run the main loop to get scores
for subset in subsets:

    for g in gen:
        rerank_path = f"{subset}/bm25_{subset}_{g}_joined.jsonl"

        # We want to iterate through each line of json from get_json_for_reranking.py
        with open(rerank_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)

                qid = rec.get("query_id") # query id
                docid = rec.get("doc_id") # document id 
                score = rec.get("bm25_score") # bm25 initial retrieval score
                query = rec.get("query_text") # full query text
                doc = rec.get("doc") # doc (split into fields)
                if not isinstance(doc, dict):
                    continue

                field_texts = [flatten_field(contents) for key, contents in doc.items() if key != "text"]
                field_texts = [text for text in field_texts if text.strip()]

                # Create vectorizer using query terms as vocab, then vectorize fields
                query_terms = get_query_terms(query)
                n_query_terms = len(query_terms)

                # Guard against edge cases--just give bm25 score in that case
                if len(field_texts) < 2 or n_query_terms < 2 or score is None:
                    runs["op"][subset][g][qid][docid] = float(score) if score is not None else 0.0
                    continue

                vectorizer = CountVectorizer(vocabulary=query_terms, lowercase=True)
                term_counts = vectorizer.fit_transform(field_texts).toarray()

                # Filter out fields that contain no query terms
                nonzero_mask = term_counts.sum(axis=1) > 0
                term_counts = term_counts[nonzero_mask]

                # Check that there are at least two fields left, or return bm25 score
                if term_counts.shape[0] < 2:
                    runs["op"][subset][g][qid][docid] = float(score)
                    continue

                # Smooth term counts so we can place distribution on a manifold
                smoothed_counts = term_counts + ALPHA
                query_distributions = smoothed_counts / smoothed_counts.sum(axis=1, keepdims=True)

                # Iterate through unique pairs of fields, find dist on Fisher-Rao metric
                new_score = score - pairwise_overlap_penalty(query_distributions, get_beta(len(field_texts), BASE_BETA))
                runs["op"][subset][g][qid][docid] = new_score

        print(f"Finished run for {subset}, {g}")
                    
output_runs_path = "overlap_pen_runs.json"

# Convert nested defaultdicts into regular dicts for clean JSON serialization
serializable_runs = {
    run_name: {
        subset: {
            g: {
                str(qid): {str(doc_id): score for doc_id, score in doc_scores.items()}
                for qid, doc_scores in qid_map.items()
            }
            for g, qid_map in gen_map.items()
        }
        for subset, gen_map in subset_map.items()
    }
    for run_name, subset_map in runs.items()
}

with open(output_runs_path, "w", encoding="utf-8") as f:
    json.dump(serializable_runs, f, indent=2)

print(f"Saved runs to {output_runs_path}")
