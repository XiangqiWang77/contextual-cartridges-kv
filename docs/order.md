# Random windows and swap follow rate

Section 2 defines the training sampler. Section 3.1 and Appendix A.2 define a separate paired evaluation. The scorer never sends probes or correct neighbors into training.

## What is a random chunk?

[`random_windows`](../cckv/study.py) tokenizes the document once, without special tokens. For each SCart attempt on a document of $n$ tokens, draw two independent random numbers in sequence. The start distribution is conditional on the sampled length.

1. Draw an **integer length** $L$ uniformly from $512,\ldots,\min(4096,n)$.
2. Draw an **integer start** $S$ uniformly from $0,\ldots,n-L$.
3. Use the contiguous slice `ids[S:S+L]`. The last possible window ends at $n$. Use that slice as the source in both chats and teacher replay. The optional corpus description is shared. Omit offsets, passage labels and document positions from both prompts.

For $n\ge4096$, each allowed length has probability $1/3585$ and a particular start-length pair has probability $1/[3585(n-L+1)]$. Sampling all possible intervals with equal probability would overweight shorter lengths. The sampler draws with replacement, so windows may repeat, overlap, or straddle any fixed boundary. Identical text at different starts keeps its multiplicity.

**Conventions for underspecified cases.** A document shorter than 512 tokens yields the whole document. Empty documents fail. Each pool makes 250 attempts per document by default (§4). For SCart each attempt samples a length and start. SEB instead draws an anchor with replacement. `--draws` overrides the attempt count for either pool. The accepted count can be smaller after filtering. The number of draws and seed are experiment inputs. There is no fixed 2,048-token grid for SCart. The 2,048-token pack size controls the student training batch. AM-Init independently uses text-aligned chunks of up to 4,096 tokens. SEB uses 512-token passages.

```bash
MODEL=Qwen/Qwen3-4B-Instruct-2507
cckv study data/document.txt --model "$MODEL" --pool scart --seed 42 \
  --window-min 512 --window-max 4096 --draws 250 \
  --out runs/scart.jsonl --trace runs/calls.jsonl
```

`--pool single` aliases `--pool scart`. Both use [five seed families](cartridges.md) by default. Regenerate pools made with the old fixed-block sampler or the joint JSON generator. For each attempted call, the optional local trace records half-open token ranges and the zero-based accepted item index, or `null` on rejection. The trainer reads only the study file.

For a download-free check of the sampler run

```bash
python - <<'PY'
from cckv.study import random_windows
for start, end in random_windows(10000, seed=42, draws=5):
    print(start, end, end - start)
PY
```

## Why order can be unobservable

A sufficient condition for the random-window control to be order-blind is an identical First-k prefix and an identical multiset of windows at each allowed length. In the token sequences $P G U G V G$ and $P G V G U G$, a repeated guard $G$ at least as long as the largest window prevents one window from touching both $U$ and $V$. Pairing identical windows by occurrence preserves the sampling law. Under these conditions the independently trained cache scores are exchangeable. Counting ties as half gives an expected rate of 50%. The [test](../tests/test_windows.py) enumerates a small example including repeated windows.

Ordinary swaps can change boundary windows. Equal prefixes alone do not imply this result. The Figure 3 driver checks the prefix and reports the actual measurements. It makes no window-multiset assumption about ordinary documents.

## How is swap follow rate calculated?

[`make_pair`](../cckv/swap.py) exchanges two chunks. For each anchor whose neighbor changes, ask which passage comes immediately after its trailing words, or immediately before its leading words. Track that same anchor in the reordered document. Denote the original neighbor by $y$ and the new neighbor by $y'$. Keep the question and both candidates fixed across documents.

The scorer uses the next-token logits for the distinct single-token labels A and B. Every presentation starts from a fresh copy of the cache container. For document $X$ let $\Delta_X(u,v)$ be logit(A) minus logit(B) with $u$ labeled A and $v$ labeled B.

| Recorded field | Cache | Option A | Option B |
| --- | --- | --- | --- |
| `D_ab` | Original | $y$ | $y'$ |
| `D_ba` | Original | $y'$ | $y$ |
| `pi_ab` | Swapped | $y$ | $y'$ |
| `pi_ba` | Swapped | $y'$ | $y$ |

Measure preference for the **original** neighbor on both caches. Subtracting the reversed presentation removes a fixed A/B label bias.

$$
s_i(X)=\Delta_{i,X}(y,y')-\Delta_{i,X}(y',y),\qquad
d_i=s_i(D)-s_i(\pi D).
$$

$$
\operatorname{SwapFollow}(\%)=\frac{100}{N}\sum_{i=1}^{N}
\left(\mathbf{1}[d_i>0]+\tfrac12\mathbf{1}[d_i=0]\right).
$$

Use an exact zero tie. Weight every paired question equally, regardless of gap magnitude. In the first [arithmetic example](../examples/gaps.jsonl), $s(D)=4-(-2)=6$ and $s(\pi D)=3-(-1)=4$. The model still prefers $y$, but $d=2$ means it shifted toward $y'$ and earns 1. The next two examples score 0.5 and 0. The result is $100(1+0.5+0)/3=50\%$. These hand-written gaps are unit-test inputs.

```bash
cckv swap-rate examples/gaps.jsonl
```

## Run the paired experiment

Appendix C uses natural paragraphs split on blank lines and excerpts of up to six words. The precise list of paragraph pairs is not distributed. `--separator` selects another literal separator. Choose distinct, zero-based chunk indices beyond the prefix. The default cue and candidate excerpts contain up to six words from the neighboring edges. Use `--words` to change this. Ambiguous cues, unchanged candidates and missing neighbors are skipped. A pair with no usable probes fails.

```bash
cckv swap-prepare examples/document.txt --left 1 --right 2 --words 6 --out runs/pair
cat runs/pair/probes.jsonl
MODEL=Qwen/Qwen3-4B-Instruct-2507
for side in original swapped; do
  cckv fit "runs/pair/$side.txt" --model "$MODEL" --steps 0 --rho 0.15 \
    --init first --out "runs/$side.safetensors"
done
cckv swap runs/pair --model "$MODEL" --rho 0.15 --require-prefix \
  --cache runs/original.safetensors runs/swapped.safetensors --out runs/first.jsonl
cckv swap runs/pair --model "$MODEL" --whole --out runs/whole.jsonl
cckv swap-rate runs/first.jsonl
```

The untrained First-k control should tie on every probe when the prefix is identical and inference is deterministic. The `--rho` option on `swap` sets the prefix check. The actual cache budget is set during `fit`. Supply the original cache first. `--whole` prefills the ordered document, retaining the head and tail if it would exceed the available context after reserving prompt space.

[`scripts/swap.sh`](../scripts/swap.sh) runs all five Figure 3 variants on the same probes at the 15% compact budget. Use a fresh directory for each pair. The script initializes First-k and AM-Init without study, then independently synthesizes and trains Cartridges and C-Cart for each order using seeds 42 and 43 respectively for the two orders. Whole KV is the reference. Each trained cache costs 4,096 updates.

```bash
bash scripts/swap.sh data/document.txt 3 7 "$MODEL" runs/doc01
cckv swap-rate runs/doc*/c-cart.jsonl
```

Use the same method, model and benchmark for all files in one aggregation. The command recomputes scores from the four raw gaps and pools questions across files. It reports counts for shifts toward the new neighbor, ties and shifts toward the old neighbor. The script does not supply the paper's original document permutations or logit records.
