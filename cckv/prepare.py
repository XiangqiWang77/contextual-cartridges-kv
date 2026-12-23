"""Convert local benchmark sources to separate document and held-out question files."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evaluate import read_lines, write_lines


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def longhealth(path):
    charts = read(path)
    for number in range(1, 11):
        key = f"patient_{number:02d}"
        chart = charts[key]
        document = "\n\n".join(chart["texts"][k] for k in sorted(chart["texts"]))
        questions = []
        for q in chart["questions"]:
            options = [q[f"answer_{letter}"] for letter in "abcde"]
            prompt = (
                q["question"]
                + "\n"
                + "\n".join(options)
                + "\nCopy exactly one option inside <answer> and </answer>."
            )
            questions.append(
                {
                    "question": prompt,
                    "audit_question": q["question"],
                    "options": options,
                    "references": [q["correct"]],
                    **annotations(q),
                }
            )
        yield key, document, questions


def annotations(row):
    """Optional annotations must refer to the final, assembled document text."""
    return {k: row[k] for k in ("gold_spans", "gold_passages", "gold_paragraphs") if k in row}


def qasper(path, test):
    papers = read(path)
    if test.suffix == ".parquet":
        import pyarrow.parquet as pq

        records = pq.read_table(test).to_pylist()
    else:
        records = read_lines(test)
    grouped = defaultdict(list)
    for row in records:
        question = row["question"] + "\nGive a concise answer inside <answer> and </answer>."
        ref = row["answer"]
        grouped[str(row["paper_id"])].append(
            {
                "question": question,
                "audit_question": row["question"],
                "references": ref if isinstance(ref, list) else [ref],
                **annotations(row),
            }
        )
    for i, (paper_id, questions) in enumerate(grouped.items(), 1):
        paper = papers[paper_id]
        sections = [paper["title"], paper["abstract"]]
        for section in paper["full_text"]:
            sections.extend([section.get("section_name") or "", *section["paragraphs"]])
        yield f"paper_{i:02d}", "\n\n".join(sections), questions


def mtob(path, test, words):
    document = path.read_text(encoding="utf-8") + "\n\n" + words.read_text(encoding="utf-8")
    questions = [
        {
            "audit_question": row["original"],
            "question": "Translate from Kalamang to English. Give only the translation.\n"
            + row["original"],
            "references": [row["ground_truth"]],
            **annotations(row),
        }
        for row in read(test)
    ]
    yield "book", document, questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("longhealth", "qasper", "mtob"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--words", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset != "longhealth" and not args.test:
        parser.error("QASPER and MTOB require --test")
    if args.dataset == "mtob" and not args.words:
        parser.error("Supply the word list with --words")
    if args.dataset == "longhealth":
        docs = longhealth(args.source)
    elif args.dataset == "qasper":
        docs = qasper(args.source, args.test)
    else:
        docs = mtob(args.source, args.test, args.words)
    for key, document, questions in docs:
        folder = args.out / key
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "dataset.json").write_text(
            json.dumps({"dataset": args.dataset}), encoding="utf-8"
        )
        (folder / "document.txt").write_text(document, encoding="utf-8")
        write_lines(folder / "questions.jsonl", questions)
        print(key, len(questions))


if __name__ == "__main__":
    main()
