import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

#SKB_ROOT = r"C:\Users\danny\646-Project\mag\processed"
#OUTPUT_PATH = r"C:\Users\danny\646-Project\stark_mag_nodes_flat_rels.jsonl"

SKB_ROOT = r"C:\Users\danny\646-Project\prime\processed"
OUTPUT_PATH = r"C:\Users\danny\646-Project\stark_prime_nodes_flat_rels.jsonl"

LABEL_KEYS = (
    "DisplayName",
    "display_name",
    "title",
    "Title",
    "name",
    "Name",
    "label",
    "Label",
)


def load_pkl(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_pt(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def build_relation_lookup(edge_type_dict: dict) -> dict:
    """Map every possible key representation (int or str) to its relation name."""
    rel_lookup = {}
    for k, v in edge_type_dict.items():
        rel_name = str(v)
        rel_lookup[k] = rel_name
        rel_lookup[str(k)] = rel_name
        if hasattr(k, "item"):
            rel_lookup[k.item()] = rel_name
            rel_lookup[str(k.item())] = rel_name
    return rel_lookup


def build_adjacency(edge_index: torch.Tensor, edge_types: torch.Tensor, rel_lookup: dict) -> dict:
    """Return adj[src_id][rel_name] -> list[dst_id]."""
    adj = defaultdict(lambda: defaultdict(list))

    src_list = edge_index[0].detach().cpu().tolist()
    dst_list = edge_index[1].detach().cpu().tolist()
    etype_list = edge_types.detach().cpu().tolist()

    for s, d, raw_et in zip(src_list, dst_list, etype_list):
        rel_name = rel_lookup.get(raw_et, rel_lookup.get(str(raw_et), str(raw_et)))
        adj[int(s)][rel_name].append(int(d))

    return adj


def extract_node_type(node_id: int, node_types: torch.Tensor, node_type_dict: dict):
    if node_types is None or node_id >= len(node_types):
        return None
    raw_t = node_types[node_id].item()
    if isinstance(node_type_dict, dict):
        return node_type_dict.get(raw_t, node_type_dict.get(str(raw_t), raw_t))
    return raw_t


def clean_scalar_or_list(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    if isinstance(val, (list, tuple, set, np.ndarray)):
        items = val.tolist() if isinstance(val, np.ndarray) else list(val)
        cleaned = [
            str(x).strip()
            for x in items
            if x is not None and not (isinstance(x, float) and np.isnan(x)) and str(x).strip()
        ]
        return ", ".join(cleaned)
    text = str(val).strip()
    return "" if text.lower() == "nan" else text


def extract_node_record(
    node_id: int,
    node_obj,
    node_types: torch.Tensor,
    node_type_dict: dict,
    adj_for_node: dict,
    labels_by_id: list,
) -> dict:
    if isinstance(node_obj, pd.Series):
        fields = node_obj.to_dict()
    elif isinstance(node_obj, dict):
        fields = dict(node_obj)
    else:
        fields = {"content": node_obj}

    node_type = extract_node_type(node_id, node_types, node_type_dict)

    lines = [f"node_id: {node_id}"]
    if node_type is not None:
        lines.append(f"node_type: {node_type}")

    record = {
        "node_id": node_id,
        "node_type": node_type,
    }

    for field, val in fields.items():
        text_val = clean_scalar_or_list(val)
        if text_val:
            lines.append(f"{field}: {text_val}")
            if field not in record:
                record[field] = text_val

    for rel_name in sorted(adj_for_node.keys()):
        dst_ids = adj_for_node[rel_name]
        if not dst_ids:
            continue
        labels = [
            labels_by_id[did] if 0 <= did < len(labels_by_id) else f"node_{did}"
            for did in dst_ids
        ]
        joined_labels = ", ".join(labels)
        lines.append(f"{rel_name}: {joined_labels}")
        record[rel_name] = joined_labels

    record["text"] = "\n".join(lines)
    return record


def main():
    node_info = load_pkl(os.path.join(SKB_ROOT, "node_info.pkl"))
    node_type_dict = load_pkl(os.path.join(SKB_ROOT, "node_type_dict.pkl"))
    edge_type_dict = load_pkl(os.path.join(SKB_ROOT, "edge_type_dict.pkl"))

    node_types = load_pt(os.path.join(SKB_ROOT, "node_types.pt"))
    edge_index = load_pt(os.path.join(SKB_ROOT, "edge_index.pt"))
    edge_types = load_pt(os.path.join(SKB_ROOT, "edge_types.pt"))

    nodes_by_id = {int(k): v for k, v in node_info.items()}
    max_id = max(nodes_by_id.keys(), default=-1)
    labels_by_id = [f"node_{i}" for i in range(max_id + 1)]

    for nid, nval in nodes_by_id.items():
        if isinstance(nval, pd.Series):
            d = nval.to_dict()
        elif isinstance(nval, dict):
            d = nval
        else:
            d = {}

        for key in LABEL_KEYS:
            if key in d:
                cleaned = clean_scalar_or_list(d[key])
                if cleaned:
                    labels_by_id[nid] = cleaned
                    break

    rel_lookup = build_relation_lookup(edge_type_dict)
    adj = build_adjacency(edge_index, edge_types, rel_lookup)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for nid in sorted(nodes_by_id.keys()):
            rec = extract_node_record(
                nid, nodes_by_id[nid], node_types, node_type_dict, adj.get(nid, {}), labels_by_id
            )
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(nodes_by_id)} nodes to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()