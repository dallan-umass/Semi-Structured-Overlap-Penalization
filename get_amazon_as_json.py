import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

SKB_ROOT = r"C:\Users\danny\646-Project\amazon\processed"
CACHE_TYPE_DIR = r"C:\Users\danny\646-Project\amazon\cache\brand-category-color"
OUTPUT_PATH = r"C:\Users\danny\646-Project\stark_amazon_nodes_flat_rels.jsonl"

LABEL_KEYS = (
    "DisplayName",
    "display_name",
    "title",
    "Title",
    "name",
    "Name",
    "brand",
    "Brand",
    "category",
    "Category",
    "label",
    "Label",
)


def load_pkl(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_pt(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def resolve_type_files(skb_root: str, cache_type_dir: str | None = None):
    """Find node_types.pt and node_type_dict.pkl in skb_root or a fallback cache dir."""
    candidates = [skb_root]
    if cache_type_dir:
        candidates.append(cache_type_dir)

    node_types_path = None
    node_type_dict_path = None

    for folder in candidates:
        if not folder or not os.path.isdir(folder):
            continue
        nt_p = os.path.join(folder, "node_types.pt")
        ntd_p = os.path.join(folder, "node_type_dict.pkl")
        if node_types_path is None and os.path.isfile(nt_p):
            node_types_path = nt_p
        if node_type_dict_path is None and os.path.isfile(ntd_p):
            node_type_dict_path = ntd_p

    node_types = load_pt(node_types_path) if node_types_path else None
    node_type_dict = load_pkl(node_type_dict_path) if node_type_dict_path else None
    return node_types, node_type_dict, node_types_path, node_type_dict_path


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


def clean_scalar_or_list(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    if isinstance(val, dict):
        parts = [clean_scalar_or_list(v) for v in val.values()]
        return ", ".join([p for p in parts if p])
    if isinstance(val, (list, tuple, set, np.ndarray)):
        items = val.tolist() if isinstance(val, np.ndarray) else list(val)
        cleaned = [
            clean_scalar_or_list(x)
            for x in items
            if x is not None and not (isinstance(x, float) and np.isnan(x))
        ]
        return ", ".join([c for c in cleaned if c])
    text = str(val).strip()
    return "" if text.lower() == "nan" else text


def extract_node_type(
    node_id: int,
    node_dict: dict,
    node_types,
    node_type_dict,
    aligned_tensor: bool = True,
):
    # 1. Prefer explicit inline type field if present on the node entry
    for k in ("type", "node_type"):
        val = node_dict.get(k)
        cleaned = clean_scalar_or_list(val)
        if cleaned:
            return cleaned

    # 2. Otherwise use aligned node_types tensor + node_type_dict
    if aligned_tensor and node_types is not None and 0 <= node_id < len(node_types):
        raw_t = node_types[node_id]
        raw_t = raw_t.item() if hasattr(raw_t, "item") else raw_t
        if isinstance(node_type_dict, dict):
            return node_type_dict.get(raw_t, node_type_dict.get(str(raw_t), raw_t))
        return raw_t

    return None


def extract_node_record(
    node_id: int,
    node_obj,
    node_types,
    node_type_dict,
    aligned_tensor: bool,
    adj_for_node: dict,
    labels_by_id: list,
) -> dict:
    if isinstance(node_obj, pd.Series):
        fields = node_obj.to_dict()
    elif isinstance(node_obj, dict):
        fields = dict(node_obj)
    else:
        fields = {"content": node_obj}

    node_type = extract_node_type(node_id, fields, node_types, node_type_dict, aligned_tensor)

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
    edge_type_dict = load_pkl(os.path.join(SKB_ROOT, "edge_type_dict.pkl"))
    edge_index = load_pt(os.path.join(SKB_ROOT, "edge_index.pt"))
    edge_types = load_pt(os.path.join(SKB_ROOT, "edge_types.pt"))

    node_types, node_type_dict, nt_path, ntd_path = resolve_type_files(SKB_ROOT, CACHE_TYPE_DIR)

    nodes_by_id = {int(k): v for k, v in node_info.items()}
    max_id = max(nodes_by_id.keys(), default=-1)
    labels_by_id = [f"node_{i}" for i in range(max_id + 1)]

    aligned_tensor = node_types is not None and len(node_types) > max_id
    if node_types is not None and not aligned_tensor:
        print(
            f"Warning: node_types length ({len(node_types)}) < max node_id + 1 ({max_id + 1}); "
            "skipping tensor index lookup to avoid mismatched types."
        )

    print("Loaded node_types from:", nt_path)
    print("Loaded node_type_dict from:", ntd_path)
    print("node_type_dict:", node_type_dict)
    print("edge_type_dict:", edge_type_dict)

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

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for nid in sorted(nodes_by_id.keys()):
            rec = extract_node_record(
                nid,
                nodes_by_id[nid],
                node_types,
                node_type_dict,
                aligned_tensor,
                adj.get(nid, {}),
                labels_by_id,
            )
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(nodes_by_id)} nodes to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()