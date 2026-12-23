# Evaluation and data preparation

## Input contract

Supply local benchmark files under their original terms. Each prepared directory has a UTF-8 `document.txt` and a held-out `questions.jsonl`. Each question record has a string `question`, an array of reference strings `references` and, for multiple choice, the option strings in `options`. Use the study and fit commands with the document only. Gold questions are read by evaluation.

A hand-written study file may contain just `question`, `answer` and `evidence` as strings. The generated files also include `level`, `kind`, `citations` and `passage_ids`. SCart adds the seed family, variant, dataset profile, revision and generated answer IDs under `scart`. The [baseline guide](cartridges.md) describes the checks performed by `--expect-pool`. The fit command accepts externally supplied pools when no specific protocol is requested. It never verifies that a hand-written file came from the indicated source.

## Dataset adapters

The following examples use local filenames. Supply the relevant study subset for each comparison. The adapters do not download or reconstruct unavailable evaluation splits.

```bash
python -m cckv.prepare longhealth data/benchmark_v5.json --out data/lh

python -m cckv.prepare qasper data/qasper-train-v0.3.json \
  --test data/qasper_questions.jsonl --out data/qa

python -m cckv.prepare mtob data/grammar_book.tex \
  --words data/word_list.txt --test data/test_examples_ke.json --out data/mtob
```

| Task | Inputs and target split | Metric |
| --- | --- | --- |
| LongHealth | The first ten fictional charts keyed by `patient_01` through `patient_10`, with 20 questions each | `accuracy` accepts a unique literal option or exact answer text. Missing or ambiguous choices score zero. |
| QASPER | Original paper texts and the selected 100 question rows for ten papers with fields `paper_id`, `question`, `answer` | `f1` uses normalized token overlap, counts repeated tokens and takes the best reference. |
| MTOB | Grammar and word list plus 50 Kalamang-to-English rows with `original` and `ground_truth` | `chrf` uses SacreBLEU corpus chrF with one English reference per sentence. |

For QASPER Parquet input install `python -m pip install -e '.[parquet]'` and pass the Parquet file to `--test`. Verify document and question counts against your selected split. The files and specific held-out IDs are outside this package.

## Budget and seed sweep

The script runs the four variants on **one document and one model**. It reuses each pool across initializations and budgets, runs seeds 42, 43 and 44 at 10% and uses seed 42 at 5%, 15% and 20%. This costs 24 fits of 4,096 updates each, with one packed sequence of up to 2,048 tokens per update. Both pools use 250 draws per document and seed. Each seed has two study files shared across cache initializations and budgets. Filtering can reduce the number of retained examples. Output includes raw predictions, training logs, final caches and study counts. Choose a fresh output directory for each run. The script selects the dataset from the metric. Set `SEB_NEIGHBORS=3` or `SEB_NEIGHBORS=4` to override the task default.

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
bash scripts/sweep.sh data/lh/patient_01 "$MODEL" accuracy runs/lh/patient_01
python -m cckv.report runs/lh/patient_01 --metric accuracy
```

For a full dataset, repeat the script per document and pass all matching output directories to the report command. Keep each model and task separate.

```bash
python -m cckv.report runs/lh/patient_* --metric accuracy --draws 2000
```

Each `counts.json` records the seed, task, model, attempts, accepted and rejected counts, pool digest and sampling settings. The training log header records the same digest and the training settings. Each step logs the actual number of supervised tokens. For a paper sweep, the report checks both pool digests, sampling budgets, initialization, seed, pack and training schedule. Earlier runs without those records remain on disk and need a separate analysis.

The report pools rows across documents before scoring. It checks that question order, references and choices agree across runs. The 10% summary gives the mean and sample standard deviation across seeds. The budget summary gives the mean over four settings and the bootstrap standard error from resampling the same question indices across budgets. Corpus chrF is recomputed for each resample.
