import json

JSONL_PATH = r"C:\Users\danny\646-Project\stark_mag_nodes_flat_rels.jsonl"
MAX_TEXT_CHARS = 1500
MAX_FIELD_CHARS = 300


def print_examples_by_node_type(
    jsonl_path: str = JSONL_PATH,
    max_text_chars: int = MAX_TEXT_CHARS,
    max_field_chars: int = MAX_FIELD_CHARS,
) -> dict:
    """Print one sample JSONL record for each distinct node_type seen."""
    samples_by_type = {}
    total_lines = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            total_lines += 1
            rec = json.loads(line)
            ntype = rec.get("node_type")
            key = str(ntype) if ntype is not None else "None"

            if key not in samples_by_type:
                samples_by_type[key] = rec

    print(f"Scanned {total_lines} records across {len(samples_by_type)} node types.\n")

    for ntype, rec in samples_by_type.items():
        print("=" * 70)
        print(f"NODE TYPE: {ntype}  |  node_id: {rec.get('node_id')}")
        print("-" * 70)

        for field, val in rec.items():
            if field in ("node_id", "node_type", "text"):
                continue
            val_str = str(val)
            if len(val_str) > max_field_chars:
                val_str = val_str[:max_field_chars] + "... [truncated]"
            print(f"  {field}: {val_str}")

        text_val = str(rec.get("text", ""))
        print("\n[text]")
        if len(text_val) > max_text_chars:
            print(text_val[:max_text_chars] + "\n... [text truncated]")
        else:
            print(text_val)
        print()

    return samples_by_type


if __name__ == "__main__":
    print_examples_by_node_type()