# Contextual Cartridges

**Where to Begin and What to Learn in KV Cache Compaction**

Train a reusable KV prefix for one document while keeping the language model frozen. A query then needs only the saved keys and values. Two or more cartridges trained with the same checkpoint can be loaded together.

This implementation covers Algorithm 1, the four initialization and study combinations, the three evidence-based synthesis ablations, and the paired order test in Figure 3. The repository contains an offline CPU demo, a training CLI, evaluation tools and tests. Benchmark data, model weights and precomputed paper results are excluded.

## Paper protocol

Both study pools make **250 candidate attempts per document and seed** before filtering (§§3.3–4, Algorithm 1). SEB samples a 512-token anchor uniformly with replacement on every attempt. It reranks the other passages, restores document order and runs fresh planning and generation even when an anchor repeats. Rejected candidates consume their draw. SCart independently draws 250 random windows. Each initialization reuses the same saved pool at every budget.

| Dataset profile | Neighbors per anchor | Maximum source tokens per SEB group |
| --- | ---: | ---: |
| LongHealth | 4 | 2,560 |
| QASPER | 3 | 2,048 |
| MTOB or unlabelled text | 3 | 2,048 |

The QA profiles follow the group lengths in Table 7. The paper permits three or four neighbors and does not specify a separate MTOB value. Three is the implementation default for MTOB. Use `--neighbors 4` to select the other setting. A short document contributes only the available passages. Set `--dataset` for raw text or use the `dataset.json` written by the data adapters.

The commands below implement the paper protocol. Historical study files, held-out row selections and per-seed predictions are not bundled. To rerun the comparison, generate new pools in a fresh output directory. Earlier versions made one attempt per passage by default. Their artifacts do not establish results under the 250-attempt protocol.

## Cartridges baseline

**First-k + SCart** uses the [original five seed families](docs/cartridges.md). Each independent conversation samples structuring, summarization, question, use case or creative with equal probability. The same frozen model generates a user request and then answers it in a fresh chat. Only the first speaker sees the seed. Distillation replays the answerer's context and exact continuation IDs.

The first SCart call fetches the public prompt definitions at a pinned upstream revision. The loader validates the file hash and reads string literals without executing downloaded code. Run `python -m cckv.seeds` to preload the resource or follow the [offline instructions](docs/cartridges.md). Regenerate older joint JSON pools before comparison.

[Exact sampler](cckv/seeds.py) · [Conversation generation](cckv/study.py) · [Five vs. generic ablation](scripts/scart_ablation.sh) · [Training and reproduction scope](docs/cartridges.md)

## Random chunks and swap follow rate

**SCart (§2)** draws an integer length uniformly from 512 to 4,096 tokens, then a start uniformly from all valid offsets at that length. The context contains the sampled text and an optional corpus description, with no location labels. Windows can overlap or cross boundaries. The training pack size of 2,048 is independent of this sampling rule.

**Swap follow rate (§3.1, Appendix A.2)** uses four A-minus-B logit gaps per question. For each cache subtract the reversed option order from the original order. Subtract the resulting preference on the swapped cache from that on the original cache. A positive difference scores 1, a tie 0.5, and a negative difference 0. Report 100 times the mean. A shift toward the new neighbor counts even when the top choice stays the same.

[Definitions, worked example and Figure 3 commands](docs/order.md) · [Window sampler](cckv/study.py) · [Pair construction and scoring](cckv/swap.py) · [Appendix diagnostics](docs/diagnostics.md)

## Quick start

Use Python 3.10–3.12 in a clean environment. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
cckv demo
cckv demo --family olmo3
cckv swap-rate examples/gaps.jsonl
python -m pytest -q
```

Both demos work offline after installation. They build tiny random transformers, fit a cache, run 12 updates on one repeated item, and check that the loss drops and the exported tensors reload exactly. Their random networks have no learned language ability. The three arithmetic examples score 1, 0.5 and 0, giving a swap follow rate of 50%. Preload the pinned prompt resource to include the upstream digest check in the test suite.

## Train and query a real model

These commands download a small pretrained model on first use. The included [orchard example](examples/document.txt) has a hand-written [study pool](examples/study.jsonl) so the first run is independent of generator quality.

```bash
MODEL=Qwen/Qwen3-0.6B
cckv fit examples/document.txt --model "$MODEL" \
  --study examples/study.jsonl --rho 0.20 --chunk-size 80 \
  --pack 192 --steps 3 --out runs/orchard.safetensors

cckv ask --model "$MODEL" --cache runs/orchard.safetensors \
  --question 'Which irrigation system replaced the sprinkler?'

cckv eval --model "$MODEL" --cache runs/orchard.safetensors \
  --questions examples/questions.jsonl --metric f1 --out runs/predictions.jsonl
```

Three steps check the workflow. They do not establish answer quality. Use the **same checkpoint and tokenizer** for training and inference. The CLI accepts a model directory in place of the model ID. It selects CUDA when available and otherwise uses CPU.

## Run the full method

Start with a UTF-8 document at `data/document.txt`. The default study command uses the selected instruction model for both planning and generation. It uses `Qwen/Qwen3-Reranker-0.6B` to link passages. For the second backbone set `MODEL=allenai/Olmo-3-7B-Instruct`.

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
mkdir -p runs
cckv study data/document.txt --model "$MODEL" --dataset longhealth --draws 250 \
  --seed 42 --out runs/eb.jsonl --trace runs/calls.jsonl > runs/counts.json
cckv fit data/document.txt --model "$MODEL" --init am --rho 0.10 \
  --study runs/eb.jsonl --steps 4096 --pack 2048 --seed 42 \
  --out runs/document.safetensors > runs/training.jsonl
cckv ask --model "$MODEL" --cache runs/document.safetensors \
  --question 'What changed between the first and last observations?'
```

Study synthesis and initialization are independent. Saving the pool first allows both initializations and all four budgets to consume the same questions. Inspect the rejection counts in `runs/counts.json` and sample the JSONL before a long run. An empty pool stops the command. Very short documents may have a single anchor. For a small functional test use `--draws 4 --passage-size 40` or the supplied pool.

### How the implementation maps to the paper

| Stage | Operation | Code |
| --- | --- | --- |
| SCart, §2 | Independently sample a length and a valid start per item. Keep source offsets out of the teacher input. | [study.py](cckv/study.py) |
| Paired order test, Figure 3 | Hold the anchor and candidates fixed across caches. Score both label orders on each cache. | [swap.py](cckv/swap.py) · [swap.sh](scripts/swap.sh) |
| AM-Init, §3.2 | Prefill independent chunks of at most 4,096 tokens at their source positions. Keep the highest-mass keys and solve for values in FP32. | [am.py](cckv/am.py) |
| Evidence linking, Eq. (3) | Draw 250 anchors with replacement. Score all other passages per distinct anchor, keep 3 or 4 neighbors and restore document order. | [study.py](cckv/study.py) · [lm.py](cckv/lm.py) |
| Planning and verification, §3.3 | Select one of six Bloom levels and four knowledge types. Require exact quotes and multi-passage support for the top three levels. Deduplicate across anchors. | [study.py](cckv/study.py) |
| Distillation, Eq. (2) | Precompute bounded-teacher top-k targets. Optimize only KV on answer tokens in isolated packed sequences. | [distill.py](cckv/distill.py) |
| Reuse and composition, §5.6 | Export plain key/value tensors and concatenate independent prefixes on their sequence axis. | [cache.py](cckv/cache.py) |
| Diagnostic splits and audits, Appendices C and E | Map evidence spans, assess co-visibility, coverage, linking and Bloom profiles. | [diagnostics.py](cckv/diagnostics.py) |
| Statistics, Appendices C–E | Bootstrap questions, compare fixed methods over seeds, and aggregate matched training runs. | [report.py](cckv/report.py) · [compare.py](cckv/compare.py) |

### Controlled comparisons

| Method | `cckv study` | `cckv fit` |
| --- | --- | --- |
| Cartridges | `--pool scart --scart-seeds five` | `--init first --expect-pool scart` |
| AM-Init only | `--pool scart --scart-seeds five` | `--init am --expect-pool scart` |
| Evidence-based study only | `--pool seb` | `--init first` |
| Contextual Cartridges | `--pool seb` | `--init am` |

For the original single-passage ablation use `cckv study --neighbors 0`. This shortens the evidence and excludes plans requiring multiple passages. Use `--no-bloom` or `--no-filter` separately for the other ablations. Use `cckv fit --steps 0` without `--study` to export initialization alone.

### Paired evidence selection

Use a new output directory. The following commands build two matched pools and compare them on the same [annotated questions](docs/diagnostics.md#diagnostic-splits-appendix-c-figure-9). Prepare `runs/mapped.jsonl` for this document using the same tokenizer. Only evaluation and scoring read it or its predictions.

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
DOC=data/qa/paper_01/document.txt
OUT=runs/link-control
cckv link-control "$DOC" --dataset qasper --model "$MODEL" --seed 42 --out "$OUT"
for arm in ranked random; do
  cckv fit "$DOC" --model "$MODEL" --seed 42 --rho 0.10 --init am \
    --study "$OUT/$arm.jsonl" --expect-pool "paired-$arm" --out "$OUT/$arm.safetensors"
  cckv eval --cache "$OUT/$arm.safetensors" --model "$MODEL" --metric f1 \
    --questions runs/mapped.jsonl --out "$OUT/$arm.pred.jsonl"
done
python -m cckv.diagnostics paired-splits "$OUT/ranked.pred.jsonl" \
  --control "$OUT/random.pred.jsonl" --metric f1
```

This additional control uses the same anchor, passage count, source length, tokenized evidence length, generation seed and assigned Bloom level and knowledge type in each pair. The random draw preserves a short final passage when needed. Both arms use the same shuffled schedule of 24 cells in place of adaptive planning. Only jointly valid pairs survive verification and deduplication. `pairs.jsonl` records rejected attempts and teacher lengths. Add `--match-teacher` to also require equal input lengths including the question and answer prefix. This can leave very few pairs. Check realized question types independently with `cckv audit` on each pool.

### Long documents and CPU offload

```bash
MODEL=allenai/Olmo-3-7B-Instruct
DOC=data/mtob/book/document.txt
cckv plan --model "$MODEL" --tokens 490000 --rho 0.20
cckv plan --model "$MODEL" --document "$DOC" --rho 0.20 --cpu-offload
CPU_OFFLOAD=1 POSITIONS=extrapolate bash scripts/sweep.sh data/mtob/book "$MODEL" chrf runs/mtob
```

The first two commands read the model configuration without loading weights. `--tokens` gives a lower bound for AM slots. `--document` also loads the tokenizer and uses actual chunk boundaries. The last command launches the full sweep. For individual `fit`, `ask --cache` and `eval --cache` commands, pass `--cpu-offload` and explicitly opt into `--positions extrapolate` if the position budget exceeds the configured limit. See [memory and position handling](docs/method.md#storage-and-scale) before running.

### Composition

For a joint query pass multiple files after `--cache`. Each must come from the same frozen checkpoint.

```bash
cckv ask --model "$MODEL" --cache runs/first.safetensors runs/second.safetensors \
  --question 'Which conclusion is supported by both documents?'
```

See [Evaluation and data preparation](docs/evaluation.md) for LongHealth, QASPER, MTOB, the 24-run sweep and question-level bootstrap. See [Implementation notes](docs/method.md) for numerical conventions, resource costs and limits.
