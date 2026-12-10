import json


def inspect_zero_field_nodes(
    jsonl_path: str = "mag/stark_mag_nodes_flat_rels.jsonl",
    sample_limit: int = 2,
    ignore_empty: bool = False,
) -> int:
    zero_field_count = 0
    total_nodes = 0
    samples: list[dict] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            rec = json.loads(line)
            total_nodes += 1

            # Support records where fields live under "doc" or directly at top level
            doc = rec.get("doc") if isinstance(rec.get("doc"), dict) else rec
            if not isinstance(doc, dict):
                continue

            if ignore_empty:
                field_keys = [
                    k
                    for k, v in doc.items()
                    if k != "text" and v is not None and str(v).strip() != ""
                ]
            else:
                field_keys = [k for k in doc if k != "text"]

            if len(field_keys) == 0:
                zero_field_count += 1
                if len(samples) < sample_limit:
                    samples.append({"line": line_num, "record": rec})

    print(f"Total nodes inspected: {total_nodes}")
    print(f"Nodes with 0 fields: {zero_field_count}")

    for idx, sample in enumerate(samples, start=1):
        print(f"\n--- Example {idx} (line {sample['line']}) ---")
        print(json.dumps(sample["record"], indent=2, ensure_ascii=False))

    return zero_field_count

inspect_zero_field_nodes()
