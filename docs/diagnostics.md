# Evaluation recipes and conventions

Run all synthesis and optimization on the document alone. Add gold evidence and test answers only during evaluation. Each trace, question list and ranking file below refers to a **single** document with the same tokenizer and normalized text. The scripts compute metrics from local inputs. They do not include the particular study draws or raw predictions used for the paper.

## Whole KV and Evidence ICL (§4)

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
DOC=data/document.txt
cckv eval --model "$MODEL" --whole "$DOC" --questions data/questions.jsonl \
  --metric f1 --out runs/whole.jsonl
cckv eval --model "$MODEL" --evidence-icl "$DOC" --retrieve 4 \
  --questions data/questions.jsonl --metric f1 --out runs/icl.jsonl
```

Whole KV prefills contiguous blocks into one continuing cache. For an overlong input such as MTOB, reserve the longest prompt and generation allowance and use the head and tail of the document that fit. Evidence ICL reranks 512-token passages separately for each question. The local default uses four passages restored to document order. For zero-shot composition supply two or three independent files to `cckv eval --cache` and score each target task separately. SnapKV, bias-augmented Attention Matching and the seven-template SPA generator are external baselines.

## Diagnostic splits (Appendix C, Figure 9)

Supply one of the following fields on each evaluation question. The adapters preserve these optional fields if supplied. The original benchmark annotations may require alignment to the assembled text.

| Field | Format |
| --- | --- |
| `gold_spans` | Zero-based character offsets in `document.txt`, e.g. `[[10,35],[1120,1150]]`. Ends are exclusive. |
| `gold_paragraphs` | List of verbatim paragraphs. For repeated or ambiguous text, supply explicit spans. |
| `gold_passages` | List of zero-based 512-token passage indices. |

```bash
cckv study "$DOC" --model "$MODEL" --out runs/eb.jsonl \
  --trace runs/calls.jsonl --rankings runs/ranks.jsonl
python -m cckv.diagnostics map data/questions.jsonl --document "$DOC" \
  --tokenizer "$MODEL" --out runs/mapped.jsonl
cckv eval --model "$MODEL" --cache runs/document.safetensors \
  --questions runs/mapped.jsonl --metric f1 --out runs/pred.jsonl
python -m cckv.diagnostics splits runs/pred.jsonl --trace runs/calls.jsonl \
  --rho 0.10 --metric f1
```

A token belongs to a span if their character intervals overlap. Map token $i$ to passage $\lfloor i/512\rfloor$. Let $G$ be the resulting set of gold passage IDs, $n$ the source length and $V_j$ the passages shown in call $j$.

- **Outside First-k** requires $512\min G\ge\lceil\rho n\rceil$. For pooled prefix coverage, repeat at the four budgets and pool the question counts.
- **Single / multiple** uses $|G|=1$ or $|G|\ge2$.
- **Seen together** requires $G\subseteq V_j$ for at least one call, including attempted calls rejected by the QA filter. Otherwise the question is **never seen together**.
- **View** averages $|G\cap(\bigcup_j V_j)|/|G|$ across questions. Two separate calls can yield full View and still count as never seen together.

A partial overlap at the edge of a random window is ambiguous. This implementation counts a passage as visible when a range contains all of it, including a shorter final passage. The default SEB segments align with these boundaries. Every attempted SEB draw logs its anchor ID, token ranges and accepted item index (null on rejection). Requesting `--rankings` also scores any unsampled anchors for Eq. (3) diagnostics, without adding calls to the synthesis trace. For direct comparisons of methods, apply the **same** reference trace to all prediction files so that the split membership is fixed.

## Study pools and retrieval (Tables 6–8)

```bash
python -m cckv.diagnostics profile runs/eb.jsonl
python -m cckv.diagnostics links runs/mapped.jsonl --rankings runs/ranks.jsonl
python -m cckv.diagnostics utility runs/mapped.jsonl --metric f1 \
  --pool runs/eb.jsonl
python -m cckv.diagnostics coverage runs/mapped.jsonl --metric f1 \
  --pool data/large_audit_pool.jsonl --trace data/large_audit_calls.jsonl \
  --tokenizer "$MODEL" --budget 40000 --draws 5 --count qa
cckv audit data/questions.jsonl --model "$MODEL" --sample 100 > runs/test.json
cckv audit data/large_audit_pool.jsonl --model "$MODEL" --sample 100 \
  --reference runs/test.json
```

- **Distinct** divides the number of normalized question strings by the pool size. **Bloom TV** uses independent Prompt 3 labels and half the sum of absolute differences between the six percentage shares. Unclassified responses are counted separately. Use raw question text in `audit_question` when the model-facing prompt contains choices or answer instructions.
- **Links** evaluates every gold anchor of each multi-passage question. Rank all other passages by descending score with passage index as a tie-break. nDCG@10 uses binary gains and $1/\log_2(j+1)$ discounts for one-based rank $j$, normalized by the ideal ranking. Recall@5 divides relevant hits in the top five by the number of other gold passages. Average both over question-anchor pairs. Link AUROC compares unique directed links across eligible anchors. A pair is positive if it co-occurs in any gold set. Equal scores receive half credit. A missing class yields `null`. A different retriever can supply the same JSONL schema, such as `{"anchor":0,"scores":{"1":0.7,"2":0.2}}` for a three-passage document.
- **Top-5 utility (Table 7)** uses the accepted items from a 250-candidate pool. When supplied a larger pool, the default samples 250 items without replacement. The report records the sample size and requires at least five items. Rank by question-only TF-IDF cosine similarity. Use the mean of five answer scores on a 0–1 scale.
- **MTOB answer match (Table 3)** uses five independent draws of 250 study questions per test sentence. Rank by TF-IDF, take the maximum sentence chrF among the five nearest answers, then average over draws. Scores are on a 0–100 scale. Run `python -m cckv.diagnostics answer-match data/mtob/book/questions.jsonl --pool data/mtob_audit_pool.jsonl`. Supply a separate audit pool of at least 250 retained items for sampling without replacement within a draw. Do not top up the training pool. Use the per-question output for the evidence-share analysis. The TF-IDF implementation uses case-folded word counts, smoothed IDF fitted on each candidate sample, L2 normalization and sample order to break ties.
- **Gold coverage** takes the best synthetic answer score per test question in each equal-budget draw, then averages over five draws. Use an unambiguous gold-option hit, maximum reference token F1, or sentence chrF divided by 100. Each draw shuffles accepted items and packs whole items without replacement up to 40,000 tokens. The default token count uses the question, a newline and the answer. Use `--count evidence` for an evidence-token budget. The script reports actual token usage and View from those same accepted calls. It rejects undersized pools. The token accounting and handling of partially visible passages are implementation conventions.

## Matched convergence and comparisons (Tables 1, 4 and 5, Figures 7 and 8)

```bash
MEASURE_EVERY=1 bash scripts/sweep.sh data/lh/patient_01 "$MODEL" accuracy runs/lh/patient_01
python -m cckv.compare convergence runs/lh/patient_* --pool seb
python -m cckv.report runs/lh/patient_* --metric accuracy > runs/lh-qwen.jsonl
python -m cckv.compare settings runs/lh-qwen.jsonl
```

`--measure-every 1` records KD at step zero and after each optimizer update using the same first packed QA batch. This extra forward pass is optional and leaves the training iterator untouched. The probe choice makes the comparison reproducible. The paper does not specify its exact probe stream. Ordinary log entries labeled `step` hold the pre-update loss for that batch. `updates` counts completed optimizer steps at measurement time.

For each matched document–budget pair, compute the initial AM / First-k ratio. At horizon $u$, find the first measured update $t$ where AM reaches or beats First-k's KD at $u$. Speed-up is $u/t$. Report the hit time and a null ratio if the threshold is already satisfied at step zero or is never met. Summaries include medians and valid counts. The stream hash checks the document, pool, budget and shared training settings. Fit cost divides the elapsed AM initialization time by the median AM update time. The reported CUDA memory is peak tensor allocation in decimal GB. Hardware and the extra diagnostics can affect these measurements.

Use `--pool single` for the other study pool. For the full mean, supply six report files to `settings`, one per model and task. At each budget the stronger single stage is selected **within each setting** before averaging. That retrospective comparison is descriptive. For the two-sided Welch tests, average fixed methods across the supplied settings separately for seeds 42, 43 and 44 at 10%. Compare those three per-method scores with C-Cart. Two constant samples yield `null`. Use the two files for one task to get task-level comparisons. Install `.[stats]` or `.[test]` for the SciPy test.
