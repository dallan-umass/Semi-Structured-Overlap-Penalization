import pandas as pd
import ast
import json

subsets = ["prime", "mag", "amazon"]
gen = ["synth", "human"]
qrels = dict.fromkeys(subsets)

# Construct qrel dict
for subset in subsets:
    qrels[subset] = dict.fromkeys(gen)
    for g in gen:
        qrels[subset][g] = {}

        if g == "synth":
            queries_df = pd.read_csv(f'{subset}/stark_qa_{subset}.csv')
        else:
            queries_df = pd.read_csv(f'{subset}/stark_qa_human_{subset}.csv')

        # Save relevant docs {qid -> docid -> score (1 in this case)}
        for _, row in queries_df.iterrows():
            qrels[subset][g][row["id"]] = {docid: 1 for docid in ast.literal_eval(row["answer_ids"])}

# Make sure it's saved in correct format for json
serializable_qrels = {
    subset: {
        g: {str(qid): {str(docid): rel for docid, rel in doc_map.items()} for qid, doc_map in qid_map.items()}
        for g, qid_map in gen_map.items()
    }
    for subset, gen_map in qrels.items()
}

# Save qrels to json
with open("qrels.json", "w", encoding="utf-8") as f:
    json.dump(serializable_qrels, f, indent=2)