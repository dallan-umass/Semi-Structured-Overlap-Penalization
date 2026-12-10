import bm25s
import Stemmer
import pandas as pd
import json
import os

K1, B = 0.9, 0.4 #BM25 parameters

#subsets = ["prime"]
subsets = ["prime", "mag", "amazon"]

corpus = dict.fromkeys(subsets)
corpus_tokens = dict.fromkeys(subsets)

stemmer = Stemmer.Stemmer("english")
def to_record(node):
    return {"id": node["node_id"], "contents": node["text"]}

# Use bm25 tokenizer
def tokenize_texts(texts):
    return bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, lower=True)

for subset in subsets:
    path = os.path.join(subset, f"stark_{subset}_nodes_flat_rels.jsonl")

    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    corpus[subset] = [to_record(line) for line in data]
    corpus_tokens[subset] = tokenize_texts([record["contents"] for record in corpus[subset]])

for subset in subsets:
    index_dir = os.path.join(subset, f"{subset}_index") #make directory
    os.makedirs(index_dir, exist_ok=True)

    # Check if dir already exists
    if os.path.isdir(index_dir) and os.listdir(index_dir):
        print(f'"{index_dir}" is not empty, found an existing index.')
        continue

    # Index documents
    retriever = bm25s.BM25(k1=K1, b=B, method="lucene", corpus=corpus[subset])
    retriever.index(corpus_tokens[subset])
    retriever.save(index_dir, corpus=corpus[subset])

for subset in subsets:
    index_dir = os.path.join(subset, f"{subset}_index")
    retriever = bm25s.BM25.load(index_dir)
    print("Domain: ", subset)
    print("Documents - ", len(corpus[subset]))
    print("Unique Terms - ", len(retriever.vocab_dict), "\n")