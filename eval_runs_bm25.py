import pytrec_eval
import json

out_path = "bm25_eval.json"

subsets = ["prime", "mag", "amazon"]
gen = ["human", "synth"]
evals = dict.fromkeys(subsets)

# Get desired metrics from run and qrels (taken from assmt3 starter code)
def get_score(run, qrels):
  metrics = {
    'recall.10', 'P.10', 'recip_rank', 'ndcg_cut.10', 'recall.3', 'P.3', 'recall.5', 'P.5'
    }
  evaluator = pytrec_eval.RelevanceEvaluator(qrels, metrics)
  metrics = evaluator.evaluate(run)
  avg_metrics = {}
  for docid, doc_metrics in metrics.items():
      for metric, value in doc_metrics.items():
          avg_metrics[metric] = avg_metrics.get(metric, 0) + value
  for metric in avg_metrics:
      avg_metrics[metric] /= len(metrics)

  return avg_metrics

bm25_run_path = 'bm25_runs.json' # Stored run path file (change for different run)
qrels_path = 'qrels.json' # Stored qrels file (No reason to change)

with open(bm25_run_path, 'r') as f:
    bm_25_run = json.load(f)

with open(qrels_path, 'r') as f:
    qrels = json.load(f)

for subset in subsets:
    evals[subset] = dict.fromkeys(gen)
    for g in gen:
        evals[subset][g] = get_score(bm_25_run["bm25"][subset][g], qrels[subset][g])

print(json.dumps(evals, indent=2))
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(evals, f, indent=2)