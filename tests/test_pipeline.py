import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from cckv import cli
from cckv.cache import Cartridge
from cckv.demo import tiny
from cckv.evaluate import read_lines, write_lines
from cckv.prepare import longhealth, mtob, qasper

EXAMPLE = Path(__file__).resolve().parents[1] / "examples"


def test_offline_cli(tmp_path, monkeypatch):
    """Run the installed model-loading path without network access."""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "water": 3, "orchard": 4, "75": 5}
    codec = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    codec.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=codec,
        unk_token="[UNK]",
        eos_token="[EOS]",
        bos_token="[BOS]",
        pad_token="[UNK]",
    )
    tok.save_pretrained(tmp_path)
    tiny("qwen3").save_pretrained(tmp_path)
    common = ["--device", "cpu", "--model", str(tmp_path)]
    src = str(EXAMPLE / "document.txt")
    init, trained = [str(tmp_path / f"{stage}.safetensors") for stage in ("init", "trained")]
    cli.main(["fit", src, *common, "--steps", "0", "--init", "first", "--out", init])
    cli.main(
        [
            "fit",
            src,
            *common,
            "--steps",
            "2",
            "--pack",
            "64",
            "--chunk-size",
            "48",
            "--study",
            str(EXAMPLE / "study.jsonl"),
            "--out",
            trained,
        ]
    )
    assert Cartridge.load(trained).family == "qwen3"
    pred = tmp_path / "out.jsonl"
    cli.main(
        [
            "eval",
            *common,
            "--cache",
            trained,
            init,
            "--metric",
            "f1",
            "--max-new-tokens",
            "3",
            "--questions",
            str(EXAMPLE / "questions.jsonl"),
            "--out",
            str(pred),
        ]
    )
    assert "prediction" in read_lines(pred)[0]

    responses = iter(
        [
            '{"level":"Remember","type":"Factual","reason":"fact"}',
            (
                '{"question":"How much water?","answer":"75 liters",'
                '"citations":[{"passage":0,"span":"75 liters"}]}'
            ),
        ]
    )
    monkeypatch.setattr(cli.lm, "complete", lambda *a: next(responses))
    pool = tmp_path / "pool.jsonl"
    cli.main(["study", src, *common, "--draws", "1", "--out", str(pool)])
    assert read_lines(pool)[0]["answer"] == "75 liters"


def test_local_benchmark_conversion(tmp_path):
    raw = tmp_path / "source.json"
    item = {"question": "Pick", "correct": "b", **{f"answer_{c}": c for c in "abcde"}}
    patient = {"texts": {"z": "last", "a": "first"}, "questions": [item]}
    raw.write_text(json.dumps({f"patient_{i:02d}": patient for i in range(1, 11)}))
    docs = list(longhealth(raw))
    assert len(docs) == 10 and docs[0][1] == "first\n\nlast"
    assert docs[0][2][0]["references"] == ["b"]
    raw.write_text(
        json.dumps(
            {"p": {"title": "Title", "abstract": "A", "full_text": [{"paragraphs": ["Body"]}]}}
        )
    )
    q = tmp_path / "test.jsonl"
    write_lines(q, [{"paper_id": "p", "question": "which?", "answer": "secret"}])
    _, text, items = next(qasper(raw, q))
    assert "secret" not in text and items[0]["references"] == ["secret"]
    raw.write_text("grammar")
    words = tmp_path / "words.txt"
    words.write_text("word list")
    q.write_text('[{"original":"Input","ground_truth":"Translation"}]')
    _, text, items = next(mtob(raw, q, words))
    assert text == "grammar\n\nword list" and items[0]["references"] == ["Translation"]


def test_whole_kv_and_query_time_retrieval(tmp_path, monkeypatch, capsys):
    from cckv.demo import ByteTokenizer

    model = tiny("qwen3")
    tok = ByteTokenizer()
    src = tmp_path / "doc"
    src.write_text("North\nSouth")
    monkeypatch.setattr(cli.lm, "load", lambda *_: (model, tok))
    monkeypatch.setattr(cli.lm, "answer", lambda m, t, z, q, n: str(z.slots))
    cli.main(["ask", "--whole", str(src), "--question", "How?"])
    assert capsys.readouterr().out.strip() == "11"
    monkeypatch.setattr(cli.study, "passages", lambda *_: ["North", "Southern"])
    seen = []

    def rank(query, candidates):
        seen.append(query)
        return [0, 1]

    monkeypatch.setattr(cli.lm, "Reranker", lambda *_: rank)
    cli.main(["ask", "--evidence-icl", str(src), "--retrieve", "1", "--question", "How?"])
    assert capsys.readouterr().out.strip() == "8" and seen == ["How?"]


def test_seb_trace_from_ranked_groups(tmp_path, monkeypatch):
    from cckv.demo import ByteTokenizer

    class Tok(ByteTokenizer):
        def __call__(self, s, **kwargs):
            return {"offset_mapping": [(i, i + 1) for i in range(len(s))]}

    src, pool, trace, rankings = [tmp_path / f for f in ("doc", "pool", "trace", "ranks")]
    src.write_text("abcdefgh")
    monkeypatch.setattr(cli.lm, "load", lambda *_: (None, Tok()))
    monkeypatch.setattr(cli.lm, "Reranker", lambda *_: lambda anchor, others: [1] * len(others))
    answer = {
        "question": "Name?",
        "answer": "abcd",
        "citations": [{"passage": 0, "span": "abcd"}],
    }
    monkeypatch.setattr(cli.lm, "complete", lambda *_: json.dumps(answer))
    cli.main(
        [
            "study",
            str(src),
            "--draws",
            "2",
            "--passage-size",
            "4",
            "--no-bloom",
            "--out",
            str(pool),
            "--trace",
            str(trace),
            "--rankings",
            str(rankings),
        ]
    )
    assert len(read_lines(pool)) == 1
    assert read_lines(trace) == [
        {"anchor": 0, "ranges": [[0, 4], [4, 8]], "item": i} for i in (0, None)
    ]
    assert read_lines(rankings) == [
        {"anchor": 0, "scores": {"1": 1}},
        {"anchor": 1, "scores": {"0": 1}},
    ]
