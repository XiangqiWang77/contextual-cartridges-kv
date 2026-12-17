# Cartridges baseline and prompt ablation

The baseline here is **First-k + SCart**. The AM-Init-only variant trains on the very same SCart file. Use [Cartridges §4.1, Algorithm 1](https://arxiv.org/pdf/2506.06266#page=8) for the two speakers, [Appendix A.2](https://arxiv.org/pdf/2506.06266#page=24) for the generic-seed control and [Appendix C](https://arxiv.org/pdf/2506.06266#page=30) for the seed families and random windows.

## Prompt provenance

[`cckv/seeds.py`](../cckv/seeds.py) reads the [official resource definitions](https://github.com/HazyResearch/cartridges/blob/ef34ba97a06049c34820506e2c283746284ae5f0/cartridges/data/resources.py#L195-L310) at revision `ef34ba97a06049c34820506e2c283746284ae5f0`. The pinned file is part of the [Apache-2.0 upstream repository](https://github.com/HazyResearch/cartridges/blob/ef34ba97a06049c34820506e2c283746284ae5f0/LICENSE.md). The first SCart run downloads one public file, checks its SHA-256 before parsing and caches it. No local document, prompts or model outputs are sent. The file is parsed as syntax and string literals. It is never imported or executed. A missing or mismatched resource stops synthesis. There is no generic fallback.

```bash
python -m cckv.seeds
CCKV_OFFLINE=1 python -m pytest -q tests/test_scart.py
```

To run on a disconnected machine, set `CCKV_SEED_SOURCE` to the local `cartridges/data/resources.py` of that exact revision. Alternatively, preload with `python -m cckv.seeds` on a connected host and transfer the `cckv` folder from the XDG cache. Set `CCKV_OFFLINE=1` to disable seed downloads. Use local model paths or the Transformers offline settings separately.

For each conversation choose one of the five families with probability 0.2. Then draw the variant **within that family**. Sampling uniformly over all 19 texts would give the 12 structured requests too much weight.

| Family | Variation |
| --- | --- |
| `structuring` | Six formats (JSON, YAML, TOML, INI, XML, plain text) × two examples |
| `summarization` | Two ways to request a summary of an identified section |
| `question` | Three ways to elicit a specific question |
| `use_case` | One prompt for practical applications |
| `creative` | One prompt for a creative discussion |

The family and variant calls reproduce the upstream sampler for one conversation at a time. The unit tests check the digest of all 19 rendered prompts plus the generic control and compare 10,000 draws against the two-stage sampling rule. Sampling is independent with replacement. A small pool may omit a family. Inspect `by_family.attempted` and `by_family.accepted` in the counts file. The optional trace includes the family, variant index and window for each attempt.

## What the model sees

[`synthesize_scart`](../cckv/study.py) runs one round with two chats on the same frozen model. Each attempt gets a fresh [random token window](order.md). Both participants get the same system context. For the three experiments, a short description identifies a medical record in a collection, an excerpt from a research paper, or a Kalamang grammar. Set `--dataset longhealth`, `--dataset qasper` or `--dataset mtob` for a raw document. `cckv.prepare` writes `dataset.json` alongside each prepared document. `--patients` defaults to 10 for LongHealth. Raw documents without a profile use `plain`.

| Pass | System | User message | Assistant output |
| --- | --- | --- | --- |
| A | Context | Sampled seed | Synthetic user request $a$ |
| B | Context | $a$ | Answer $b$ |
| Teacher replay | Context | $a$ | Score the exact generated token IDs of $b$ |
| Student | Trainable prefix in place of context | $a$ | Match the teacher on $b$ |

Only A receives the seed. B starts a new chat. SCart imposes no JSON response schema, Bloom planning, quote verification or question deduplication. It discards empty messages and logs them. The student sees neither the context nor the seed. The stored assistant IDs preserve the generated tokenization and any sampled end token. Reuse the model and tokenizer for distillation.

The generation defaults follow the [released synthesizer](https://github.com/HazyResearch/cartridges/blob/ef34ba97a06049c34820506e2c283746284ae5f0/cartridges/synthesizers/self_study.py) with A at temperature 0.6 and up to 512 new tokens, B greedy with up to 1,024 new tokens, one round and no tools. Thinking is disabled. Ranking and SEB prompts are independent of this path.

## Matched evaluation

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
DOC=data/lh/patient_01
mkdir -p runs/cartridges
cckv study "$DOC/document.txt" --model "$MODEL" --dataset longhealth \
  --pool scart --scart-seeds five --seed 42 \
  --out runs/cartridges/pool.jsonl --trace runs/cartridges/calls.jsonl \
  > runs/cartridges/counts.json
cckv fit "$DOC/document.txt" --model "$MODEL" --seed 42 --init first \
  --study runs/cartridges/pool.jsonl --expect-pool scart --rho 0.10 \
  --steps 4096 --pack 2048 --out runs/cartridges/z.safetensors \
  > runs/cartridges/train.jsonl
cckv eval --questions "$DOC/questions.jsonl" --metric accuracy --model "$MODEL" \
  --cache runs/cartridges/z.safetensors --out runs/cartridges/predictions.jsonl
```

[`scripts/sweep.sh`](../scripts/sweep.sh) selects five families explicitly. Its `single` directory means one sampled context per conversation. Both `--pool single` and `--pool scart` select the same five-family method. Only `--scart-seeds generic` invokes the Appendix A.2 single-seed ablation, still with two separate chats. To compare the two prompt policies with the same attempted windows, supply a document directory, model, dataset, number of draws, seed and fresh output directory.

```bash
bash scripts/scart_ablation.sh "$DOC" "$MODEL" longhealth 100 42 runs/ablation-42
```

The two runs share the sampled windows, initialization, training settings and evaluation questions. The script checks the window sequences before training. It prints the two scores and their difference. Report generated lengths and accepted counts as well. They can differ between the two policies. The script defaults to 4,096 steps. Set `STEPS=1` for a short functional check.

**Earlier results.** The old joint JSON generator differs from both protocols. Its artifacts cannot support a five-family or A.2 generic result. Regenerate SCart, retrain First-k and AM-Init on it, and recompute dependent comparisons, swap tests and composed evaluations. The sweep checks the protocol on input and records a SHA-256 of the study file. Report aggregation rejects old headers, generic runs and changed pools. Handwritten demo files are allowed for manual fits without `--expect-pool`.

## Scope of replication

The default comparison follows the Contextual Cartridges design with Qwen3 or OLMo3, per-document budgets, one attempt per 512 tokens unless `--draws` is specified, and 4,096 updates with repeated 2,048-token packs. The two SCart variants share the same answer-token top-k distillation objective, optimizer and training budget as SEB. This implementation replays B in teacher forcing with the frozen model. It does not depend on a remote inference server's sparse log-probability export.

The [original scaling experiment](https://arxiv.org/pdf/2506.06266#page=9) also studied Llama models, 64 sequences per update, 1,024-token sequences and no example reuse. Those settings are distinct from the matched sweep. To study that budget, use a corpus and a large independent pool generated with the same Llama checkpoint and tokenizer. For example, the following uses the 1,024-slot prefix size in the seed ablation. The step count is illustrative.

```bash
cckv fit data/corpus.txt --model "$LLAMA_MODEL" --init first --slots 1024 \
  --study data/large-five.jsonl --expect-pool scart --pack 1024 \
  --packs-per-step 64 --no-reuse --truncate-answer --steps 64 \
  --out runs/single-pass.safetensors
```

The single-pass option stops if there are too few distinct packs. Gradient accumulation keeps one pack on the device at a time. Answer-tail truncation is opt-in and preserves the user request. These switches do not reconstruct the original corpus assembly, synthetic draws, checkpoints or published scores. Corpus descriptions follow Appendix C.2. The released code also contains task-specific samplers and optional thinking modes that differ from this uniform-window comparison.
