from collections import defaultdict
import bm25s
import Stemmer
import pandas as pd
import json
import os

subsets = ["prime", "mag", "amazon"]
gen = ["synth", "human"]
queries = dict.fromkeys(subsets)
stemmer = Stemmer.Stemmer("english")

retrievers = {}
for subset in subsets:
    index_dir = os.path.join(subset, f"{subset}_index")
    retrievers[subset] = bm25s.BM25.load(index_dir, load_corpus=True)

# Construct query dict
for subset in subsets:
    queries[subset] = dict.fromkeys(gen)
    for g in gen:
        queries[subset][g] = {}

        if g == "synth":
            queries_df = pd.read_csv(f'{subset}/stark_qa_{subset}.csv')
        else:
            queries_df = pd.read_csv(f'{subset}/stark_qa_human_{subset}.csv')

        for _, row in queries_df.iterrows():
            queries[subset][g][row["id"]] = row["query"]

# Use bm25 tokenizer
def tokenize_texts(texts):
    return bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, lower=True)

def search(queries, retriever, top_k=100, num_threads=4):

    # Tokenize the queries
    query_tokens, query_ids = tokenize_texts([query for query in queries.values()]), list(queries.keys())

    # Retrieve doc_ids and scores for each query
    ret_docs, ret_scores = retriever.retrieve(query_tokens, k=top_k, n_threads=num_threads)

    # Construct a query_id -> doc_id -> score dictionary
    query_dict = {query_ids[i] : {ret_docs[i][j]["id"] : float(ret_scores[i][j]) for j in range(len(ret_docs[i]))} for i in range(len(query_ids))}

    return query_dict

runs = defaultdict(lambda: defaultdict(dict))   # runs[query_variant][domain][gen] = {qid: {docid: score}}
for subset in subsets:
    for g in gen:
        runs["bm25"][subset][g] = search(queries[subset][g], retrievers[subset], top_k=100)

output_runs_path = "bm25_runs.json"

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