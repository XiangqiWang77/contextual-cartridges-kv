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

Use `cckv plan` to inspect the state budget in bytes. With L layers, H KV heads, width D and S slots, the FP32 master cache occupies `2 * L * H * D * S * 4` bytes. Dense training adds gradient storage and two FP32 Adam moments. The totals exclude model weights, activations, attention masks, transfer buffers, optimizer temporaries and export workspace. The fit preflight rejects state that alone exceeds the detected capacity. Passing it does not guarantee that the run fits.

The frozen backbone stays on one device without sharding. With `--cpu-offload`, FP32 KV, gradients and Adam state stay on the host. Training stages each layer and sends tensors saved for backward to CPU. Sliding layers need only the last `window - 1` prefix slots for the earliest query. Earlier slots remain in the exported cache and receive no optimizer state. Full layers use all slots. First-k reads contiguous blocks with a shared history. AM reads independent blocks and writes directly into host buffers. Host RAM and transfer time can still be substantial.

The CLI checks the original AM document length or First-k prefix length plus the requested pack or decoding allowance. The default `--positions strict` rejects out-of-range positions. `--positions extrapolate` keeps absolute IDs and the checkpoint's existing rotary settings, with no wrapping or rescaling. Quality beyond the configured range is unverified. Fit logs actual slot counts, position bounds, device, precision, offload policy and software versions. CUDA training also logs peak allocated and reserved memory in decimal GB. These fields describe the current invocation only.

For P passages and U distinct sampled anchors, linking scores U(P−1) pairs. An explicit `--rankings` audit computes all P(P−1) scores, including unsampled anchors. Lower `--rank-batch` to reduce reranker memory.
