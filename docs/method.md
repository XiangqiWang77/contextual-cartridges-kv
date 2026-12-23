# Implementation notes

## Attention-matched initialization

A causal decoder reads each chunk once. A hook captures its normalized queries, applies the layer's rotary embeddings and reads the post-rotation keys from the native cache. Query heads sharing one KV head contribute rows to a single fit. For each layer and KV head, the projection follows the unmasked equations in §3.2 and Appendix E.1.

$$
W=\operatorname{softmax}(QK^\top/\sqrt{d}),\qquad C=WV
$$

The retained indices are the largest column sums of $W$, sorted back into source order. The compact design matrix and solution are

$$
A=\operatorname{softmax}(QK_J^\top/\sqrt{d}),\qquad \hat V=A^+C.
$$

The original softmax is evaluated in row blocks. The CPU solver uses SVD-based least squares. CUDA uses the Moore–Penrose pseudoinverse. Both use a relative singular-value cutoff of `1e-6` in FP32. At full budget we return the original values, which give zero residual. Independent chunk prefills still lack inter-chunk attention, even at full budget.

AM-Init retains $\sum_i\lceil\rho n_i\rceil$ slots. First-k retains $\lceil\rho |D|\rceil$ slots from one contiguous prefix. Chunk-wise rounding can add up to one extra slot per boundary. The fit logs the actual count. Positions for new queries start at the original document length for AM-Init and the prefix length for First-k. Rotary position IDs and physical cache indices are separate.

## Evidence and supervision

A fast tokenizer maps token boundaries to source character offsets. For each of 250 draws, sample one of the 512-token passages uniformly with replacement using a seeded local random generator. The same anchor reuses its deterministic passage ranking. The planner and generator run independently on each occurrence. A rejected plan or generation counts toward the 250 attempts. No retries are used to fill a quota of accepted items. After ranking, the generator sees numbered passages in document order. The planner selects a cell according to available evidence. There is no fixed quota for each level. Analyze, Evaluate and Create require at least two distinct cited passages. Quotes are compared literally within the cited passage. The question deduplication key normalizes Unicode, whitespace, case and terminal punctuation.

The generator receives the planned cell and one evidence group. The teacher sees the group text, question and previous answer tokens. The student sees a shared KV prefix, the question and previous answer tokens. The prompt's last token predicts the first answer token. A block-causal mask isolates packed items, resets positions and respects native sliding windows. By default, an update packs complete QA items up to the token cap, carries overflow forward and refuses to truncate oversized items.

Verification proves quote provenance only. A supported quote can accompany an incorrect inference. Inspect the accepted study items. Never use a compressed cache alone to make clinical decisions.

## Implementation choices

The brief algorithm leaves several training and decoding choices open. Defaults here use Adam with a constant learning rate of 0.02, teacher top-k of 20, seed 42, and FP32 trainable KV. SEB synthesis uses temperature 0.6, top-p 0.95 and sampling top-k 20. Inference and post-hoc auditing are greedy.

For a teacher top-k set $I$ with retained mass $m$, the loss per answer position is

$$
\sum_{j\in I}p_j\,[\log(p_j/m)-\log q_j].
$$

The student normalizer covers the whole vocabulary. Centering by the detached teacher entropy leaves the gradient of the sparse probability-weighted cross-entropy unchanged. The reduction sums over answer positions and averages over items. A logged loss need not match another implementation with a different reduction.

SCart uses the [two-stage random window sampler](order.md) from §2 and the [five-family, two-speaker protocol](cartridges.md). A samples at temperature 0.6 with no top-k or nucleus restriction. B decodes greedily. Windows are sampled with replacement. Both pools use 250 attempts per document by default. The `--draws` override is available for either pool. No source ID enters the single-chunk prompt. The no-linking ablation keeps the anchor alone. The no-planning ablation keeps the citation schema. The no-filter ablation skips both citation checks and deduplication.

## Storage and scale

A safetensors file contains only `key.i` and `value.i` tensors of shape `[1, kv_heads, slots, head_dim]` in model dtype. Metadata holds the layer count, architecture family and continuation position. The file omits document text, paths and account details. Treat the tensors and study pools as data derived from the source document.

Composition preserves already-rotated keys and appends the sequence axes directly. The continuation position is the larger of the longest source position and total slot count. This is an inference convention for independently trained memories. Shape checks cannot distinguish revisions of the same model.

For large runs use a memory-appropriate CUDA machine. The reference pipeline uses one device. FP32 master parameters, gradients, Adam state, attention workspaces and activations add substantial memory beyond the exported cache. The design matrix grows with retained slots and the number of query heads per group. With P passages and U distinct sampled anchors, linking scores U(P−1) pairs. An explicit `--rankings` audit computes all P(P−1) scores, including unsampled anchors, for the retrieval diagnostics only. Lower `--rank-batch` to reduce its peak memory. Chunking bounds projection memory but does not bound optimization memory. Long documents may exceed the backbone's calibrated position range. Full book-scale performance and memory use have not been validated here.
