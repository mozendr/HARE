# Hybrid Attention Recurrence Embeddings

Stateful text and multimodal embedding models that run a parallel generalized Householder gated delta-rule recurrence alongside pretrained sliding-window and global attention, enabling incremental encoding, portable state files, and semantic search over streaming text, coding sessions, video, and audio before downloads finish.

[![Try in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/SixOpen/HARE) [![Try in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/SixOpen/HARE-Omni) | [Hugging Face Weights](https://huggingface.co/SixOpen/HARE) | [Paper PDF](paper/main.pdf)

[![HARE Showcase](assets/hare_teaser.gif)](https://huggingface.co/SixOpen/HARE/resolve/main/assets/hare_showcase.mp4)

[Watch the full showcase video with audio (66s, 1080p)](https://huggingface.co/SixOpen/HARE/resolve/main/assets/hare_showcase.mp4)


Conventional embedding models are stateless: adding new content to an active stream requires re-encoding prior context because token representations depend on the full sequence.
HARE retains every pretrained local sliding-window and global attention layer and adds a parallel gated delta-rule branch alongside each layer.

Within each chunk, outgoing state is updated with current token values while the residual added to the transformer reads only from the incoming state of prior chunks (setting current values to `v = 0` during readout).
When `past_state=None`, this readout is zero while the outgoing state is still cached, preserving the frozen Phase 1 encoder identically on standalone inputs (and stock EmbeddingGemma 2 for HARE-Omni) while conditioning continuation chunks across long streams.
A fixed-size recurrent state per active stream (`1.41 MiB` payload / `1.48 MB` serialized in BF16; `2.78 MiB` FP32 runtime for Text HARE; `1.52 MiB` BF16 / `3.02 MiB` FP32 for HARE-Omni) carries prefix context forward in `O(N)` sequential chunk passes, and can be saved, transferred, forked across candidate continuations, or merged across histories as a portable `.hare` file.

## Key Use Cases

* **Continuous video memory and change gating:** Streams video frames at constant per-frame cost, skips idle frames via embedding cosine change detection (`0.9888` AUC, `78.2%` frames skipped at `95%` recall across 240 true scene cuts / 1,189 transitions), and recalls earlier scenes without re-encoding growing frame histories.
* **Multi-turn coding agent memory and speculative forking:** Carries debugging history across turns (`41.8x` faster final turn at 16K tokens vs. full prefix replay on SWE-bench) and forks a single prefix state across 50 candidate patches (`55.6x` speedup) without re-encoding the shared conversation.
* **Progressive search before downloads finish:** Indexes sequential or out-of-order text pieces and partial `fMP4` H.264 + AAC video and soundtrack byte streams as packets arrive, letting clients stop fetching as soon as a match is found without storing full files.
* **Portable `.hare` state files:** Compresses stream history into a fixed-size BF16 state file that can be transferred without raw prefix text, merged across histories, selectively suppressed, or carried cross-modally from text descriptions into silent video streams.

## Results

### Text HARE (192.7M params, 22 layers, 768d + 128d Matryoshka + SaliencePooler)

Mounts parallel generalized Householder gated delta-rule recurrence across all 22 layers of `Alibaba-NLP/gte-modernbert-base` (14 sliding-window + 8 global attention layers, 8 heads x 64d with slow-decay head initialization, a 128d Matryoshka token projection for compact late interaction, and an optional `SaliencePooler` for chunk-level single-vector scoring).

#### Causal Streaming Retrieval (460 long documents, 256-token chunks, nDCG@10)

Evaluated in 256-token streaming blocks across target entity separations `D` from 512 to 4,096 tokens under an identical single-vector per chunk budget. `D=4096 Avg` averages SummScreenFD, GovReport, and Qasper at 4,096-token separation (16 chunks apart).

| Method | Protocol | Wiki Anaphora | SummScreenFD | GovReport | Qasper | Macro Avg | D=4096 Avg |
|---|:---:|---:|---:|---:|---:|---:|---:|
| GTE-ModernBERT-base (`overlap64`) | Online stream | 82.51 | 66.22 | 91.88 | 70.36 | 77.74 | -- |
| HARE (`reset`, stateless) | Online stream | 84.85 | 69.47 | 93.09 | 65.55 | 78.24 | 70.59 |
| HARE (shuffled state) | State control | 84.54 | 69.20 | 93.70 | 66.01 | 78.36 | 70.72 |
| HARE (`overlap64`) | Online stream | 86.72 | 72.21 | 94.14 | 70.43 | 80.88 | 73.46 |
| **HARE (`stream_carry`, mean pool)** | **Online stream** | **91.52** | **78.05** | **95.90** | **74.27** | **84.94** | **79.27** |
| HARE (`stream_carry`, salience pool) | Online stream | 92.15 | 78.48 | 95.54 | 74.41 | 85.15 | 79.23 |
| GTE-ModernBERT-base (offline late chunking) | Full doc offline | 86.44 | 72.34 | 95.89 | 68.20 | 80.72 | -- |
| **HARE (offline late chunking)** | **Full doc offline** | **94.00** | **96.80** | **98.82** | **90.58** | **95.05** | **93.85** |

Online `HARE (stream_carry)` (500-step released checkpoint `SixOpen/HARE`) outperforms the reset, shuffled-state, and overlap baselines across all four benchmarks (`+6.70` macro and `+8.68` at `D = 4,096` over stateless `reset`; `+4.06` macro over `overlap64`), surpassing full-document offline late chunking on `GTE-ModernBERT-base` (`84.94` vs. `80.72`) without re-encoding prior chunks.

#### Evolving Wikipedia Streams (TimeQA-Stream, N=120 Held-Out Entity Pairs)

Evaluated with the 450-step `HARE-Unified` checkpoint (trained for selective updates on top of `SixOpen/HARE`; see paper Section 5.2 and Appendix B for checkpoint distinctions) under query-independent single-vector indexing (`Ind. Jnt.`), counterfactual update swaps holding chunk 0, fillers, closing summary, and candidates fixed (`CF Flip`), and 240-way competing version corpus retrieval (`Twin-240`, tie-averaged nDCG@10).

| Method | Ind. Jnt. (1K) | CF Flip (1K) | Ind. Jnt. (2K) | CF Flip (2K) | Twin-240 (2K) |
|---|---:|---:|---:|---:|---:|
| Stateless reset | 16.7% | 0.0% | 15.8% | 0.0% | 72.07 |
| Running mean | 31.7% | 1.7% | 26.7% | 1.7% | 88.42 |
| Similarity cache (soft) | 26.7% | 1.7% | 17.5% | 3.3% | 89.13 |
| Recency cache (0.85 soft) | 45.0% | 15.0% | 31.7% | 4.2% | 84.78 |
| Supervised matched cache | 51.7% | 20.8% | 50.8% | 20.8% | 88.89 |
| **HARE (`stream_carry`)** | **65.8%** | **42.5%** | **65.0%** | **45.8%** | **93.88** |

On 400 interleaved document streams (Wiki Anaphora, SummScreenFD, GovReport, Qasper), the same 450-step `HARE-Unified` checkpoint reaches `83.51` fixed and `84.37` randomized nDCG@10 vs. `80.44` to `80.50` stateless reset. On the 3-seed symmetric separate-chunk TimeQA-Stream control at 2K filler (`eval/eval_symmetric_timeqa.py`), zero-shot `HARE-Unified` reaches `67.1%` mean joint accuracy (`45.0%` CF Flip) and 3-seed symmetric-trained `HARE-Sym` (initialized from `SixOpen/HARE`) reaches `69.4 +/- 1.9%` (`49.4 +/- 2.2%` CF Flip) vs. `47.2%` / `49.2%` for 1-layer and 2-layer self-attending chunk caches and `36.7%` (`7.5%` CF Flip) for a zero-eviction 2-layer 128d token cache, maintaining significant gains on 68 strictly entity-disjoint pairs (`67.7%` vs. `53.7%`, seed-42 paired `p = 0.0033`).

#### Multi-Turn Coding Agent Session Memory (SWE-bench, 256-token turns)

Evaluated on 240 debugging sessions from `princeton-nlp/SWE-bench` (issue thread, discussion, test patch, and code diff) across turn separations `D = 1,024`, `2,048`, and `4,096` (`N = 81` long sessions at `D = 4,096`), plus counterfactual same-final-turn disambiguation (`SWE-bench` and `nebius/SWE-agent-trajectories`).

| Method | SWE `D=1024` | SWE `D=2048` | SWE `D=4096` | Same Final Turn (`D=2048` / `4096`) |
|---|---:|---:|---:|---:|
| BM25 lexical turn search | 45.40 | 38.49 | 38.92 | -- |
| GTE-ModernBERT-base (`reset`) | 62.85 | 61.06 | 61.44 | 50.0% / 50.0% |
| HARE (shuffled state) | 63.25 | 60.99 | 60.79 | 50.0% / 50.0% |
| HARE (`reset`, stateless) | 64.91 | 62.18 | 63.72 | 50.0% / 50.0% |
| GTE-ModernBERT-base (`overlap64`) | 68.20 | 63.03 | 65.59 | 77.5% / 78.8% |
| HARE (`overlap64`) | 68.31 | 63.03 | 66.43 | 77.5% / 80.0% |
| **HARE (`stream_carry`, mean pool)** | **72.91** | **71.55** | 68.79 | **100.0% / 93.75%** |
| **HARE (`stream_carry`, salience pool)** | 72.51 | **71.64** | **70.48** | **100.0% / 93.75%** |

On `nebius/SWE-agent-trajectories` counterfactual disambiguation, `HARE (stream_carry)` reaches `77.5%` (`D = 2,048`) and `77.0%` (`D = 4,096`) vs. `66.5%` for `overlap64` and `50.0%` for stateless `reset`.
On single-GPU turn-by-turn profiling (NVIDIA Tesla T4, 256-token turns), incremental `stream_carry` crosses over to faster per-turn latency at 2K tokens (`1.10x`) and faster cumulative time at 4K tokens, reaching **`3.97x` cumulative (`11.01x` turn) speedup at 8,192 tokens** and **`13.04x` cumulative (`5.39 s` vs. `70.25 s`) and `41.78x` final-turn (`76.46 ms` vs. `3,194.52 ms`) speedup at 16,384 tokens** (on RTX 3090 without a compiled Triton kernel, the PyTorch block-WY path reaches cumulative crossover around 16K tokens while keeping peak GPU memory flat at `417 MiB` vs. `4,534 MiB`).

#### Portable `.hare` State Files and State Operations

Because HARE compresses stream history into a fixed-size per-head associative state, saved `.hare` files support transfer, merging, branching, and subspace editing without shipping raw prefix text.

| Benchmark | HARE Result | Controls & References |
|---|---|---|
| Portable BF16 state transfer (`100` Wikipedia articles, no raw prefix sent) | **91.65 nDCG@10** (`88.0%` R@1) | `91.65` live FP32 (`0.00015` max diff), `84.88` reset, `84.55` mismatched state |
| Two-history state merge (`50` pairs = `100` continuations in one state) | 89.16 nDCG@10 (`83.0%` R@1) | `89.09` naive average, `84.88` reset, `91.65` two-state oracle |
| Subspace suppression (`50` pairs, rank `16`/head) | **29.54%** Topic A reduced, **99.03%** Topic B retained | Reversible via stored delta matrix |
| Speculative 50-branch fork (`8,192`-token SWE prefix across `50` candidate patches) | **655.5 ms** (`12,800` tok) | `36,452 ms` (`409,600` tok) sequential replay (**`55.6x` speedup**) |

#### LongEmbed 32K Retrieval (Needle/Passkey: nDCG@1; real document tasks: nDCG@10)

HARE streams 32,768-token documents in 512-token blocks with carried state and is reported at `768d` MaxSim, compact `128d` Matryoshka token MaxSim, and 1 vector per 256-token chunk budgets alongside `GTE-ModernBERT-base` (8K native context limit) and published MTEB LongEmbed single-vector references.

| Model | Params | Carries state | Scoring / 32K Index | Needle | Passkey | NarrativeQA | QMSum | WikimQA | SummScreenFD | Real Avg | All Avg |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HARE (32K stream, 768d)** | 0.19B | Yes | 768d MaxSim (48 MiB) | **81.5** | **98.3** | **69.2** | **73.1** | **99.4** | 97.8 | **84.9** | **86.5** |
| **HARE (32K stream, 128d MRL)** | 0.19B | Yes | 128d MaxSim (8 MiB) | 79.5 | 90.8 | 61.5 | 70.6 | 95.8 | 97.3 | 81.3 | 82.6 |
| **HARE (32K stream, Chunk256 salience)** | 0.19B | Yes | 1 vec / 256t (192 KiB) | 59.0 | 54.8 | 55.9 | 57.2 | 95.2 | 94.6 | 75.7 | 69.4 |
| HARE (32K stream, Chunk256 mean) | 0.19B | Yes | 1 vec / 256t (192 KiB) | 52.3 | 54.0 | 56.7 | 57.1 | 95.1 | 94.6 | 75.9 | 68.3 |
| GTE-ModernBERT-base (8K token MaxSim) | 0.15B | No | 768d MaxSim (12 MiB @ 8K) | 58.5 | 84.8 | 53.7 | 61.6 | 95.6 | 98.0 | 77.3 | 75.4 |
| GTE-ModernBERT-base (8K CLS chunks) | 0.15B | No | CLS MaxSim (48 KiB @ 8K) | 57.8 | 81.0 | 51.0 | 54.4 | 92.9 | 91.8 | 72.5 | 71.5 |
| voyage-multilingual-2 | API | No | 1 vec (MTEB) | 75.2 | 97.0 | 64.7 | 51.5 | 87.5 | **99.1** | 75.7 | 79.2 |
| voyage-law-2 | API | No | 1 vec (MTEB) | 80.5 | 93.8 | 55.8 | 57.3 | 87.1 | 98.7 | 74.7 | 78.9 |
| voyage-3 | API | No | 1 vec (MTEB) | 57.8 | 94.8 | 54.1 | 51.0 | 88.9 | 97.8 | 73.0 | 74.1 |
| inf-retriever-v1 | 7.1B | No | 1 vec (MTEB) | 61.5 | 78.8 | 60.7 | 55.1 | 85.8 | 97.4 | 74.8 | 73.2 |
| voyage-3-lite | API | No | 1 vec (MTEB) | 54.0 | 84.8 | 51.7 | 53.0 | 88.3 | 96.7 | 72.4 | 71.4 |
| inf-retriever-1.5b | 1.5B | No | 1 vec (MTEB) | 60.5 | 77.2 | 54.9 | 46.6 | 85.0 | 97.1 | 70.9 | 70.2 |
| jina-v4 | 3.9B | No | 1 vec (MTEB) | 60.8 | 69.8 | 58.7 | 46.1 | 87.0 | 97.0 | 72.2 | 69.9 |
| jina-v5-small | 0.6B | No | 1 vec (MTEB) | 44.5 | 80.5 | 52.9 | 43.8 | 79.7 | 96.9 | 68.3 | 66.4 |
| granite-eng-r2 | 0.15B | No | 1 vec (MTEB) | 43.0 | 81.8 | 47.8 | 41.6 | 85.9 | 93.7 | 67.3 | 65.6 |
| bge-m3 | 0.57B | No | 1 vec (MTEB) | 40.2 | 59.0 | 45.8 | 35.5 | 77.7 | 94.1 | 63.3 | 58.7 |

On LongEmbed (where target evidence typically resides inside a single local passage), carrying recurrent state across 64 consecutive blocks (`32,768` tokens) matches stateless block encoding within `0.3` to `0.8` points (`86.5` vs. `87.3` at 768d; `82.6` vs. `82.9` at 128d, with `stream_carry` scoring `81.3` vs. `81.1` on 128d Real Avg). At the 1 vector per 256-token chunk budget (`192 KiB` per 32K doc), optional `salience_pool` raises Needle nDCG@1 by `+6.75` points (`59.0` vs. `52.3`) and Chunk256 average from `68.3` to `69.4` carry (`70.9` reset). Under matched 8K single-pass token MaxSim, HARE scores `76.4` vs. `75.4` All Avg (`71.0` vs. `58.5` on Needle) against `GTE-ModernBERT-base`.

#### Short-Context BEIR and LoCo Core (nDCG@10)

LoCo Core averages 6 long-document tasks up to 8,190 tokens using 256-token chunk MaxSim (`43.35*` reflects CLS query vs. mean-pooled late chunk mismatch on `GTE-ModernBERT-base`).

| Model / Scoring | SciFact | NFCorpus | LoCo Stream | LoCo Offline |
|---|---:|---:|---:|---:|
| GTE-ModernBERT-base (CLS) | 76.20 | 34.37 | **80.34** (indep) | 43.35* |
| GTE-ModernBERT-base (mean) | 69.91 | 30.66 | 75.38 | 70.50 |
| HARE (single vector, mean pool) | 74.17 | 34.68 | 78.60 | 79.41 |
| HARE (single vector, salience pool) | 74.02 | 34.93 | 78.39 | **79.54** |
| HARE (128d Matryoshka token MaxSim) | 74.38 | 36.12 | -- | -- |
| **HARE (768d token MaxSim)** | **77.54** | **38.24** | -- | -- |

Standard `mean_pool` remains the default pooling path; optional `model.salience_pool(...)` is available for chunk-level single-vector retrieval (`+6.75` on LongEmbed Chunk256 Needle and `+1.69` on SWE-bench `D = 4,096`).

### HARE-Omni (Multimodal Video & Audio Streaming on Frozen EmbeddingGemma 2)

Attaches 24 parallel generalized Householder gated delta-rule adapters (`31.73M` adapter params, `60.6 MiB` BF16 checkpoint; 20 sliding-window + 4 global attention layers) plus a lightweight 2-layer BiGRU temporal query parser to frozen `google/embeddinggemma-2` (`740M`), unifying text, image, video, and 16 kHz audio in a shared 768d Matryoshka embedding space (`128d, 256d, 512d, 768d`).

On standalone inputs (`past_state=None`), HARE-Omni preserves stock `google/embeddinggemma-2` outputs across held-out benchmarks: `98.0%` zero-shot video-to-text R@1 on `100` `nateraw/kinetics-mini` clips, `100.0%` text-to-audio and audio-to-text R@1 on `250` `openslr/librispeech_asr` `test-clean` utterances, and `24.25%` top-1 / `58.0%` top-5 zero-shot environmental sound classification across `400` `ashraq/esc50` fold-5 clips (50 classes).

#### Multi-Scene Video Memory (Held-Out Kinetics-Mini, N=60 Families, 240 Queries / K)

Evaluated zero-shot across matched horizons `K in {3, 6, 16, 32}` intervening filler clips (`5` to `34` total frames, `1,292` to `8,774` visual tokens; 1 of 4 chance = `25.0%`).

| Method | Carries state | `K=3` (5 fr) | `K=6` (8 fr) | `K=16` (18 fr) | `K=32` (34 fr) |
|---|:---:|---:|---:|---:|---:|
| Swapped visual state (control) | Yes | 35.00% | 27.50% | 21.67% | 21.25% |
| Stateless frame reset (closing) | No | 46.46% | 46.46% | 46.46% | 46.46% |
| Stock sliding 8-frame window | Partial | 72.08% | 68.75% | 43.54% | 43.12% |
| Stock offline joint pixels (`O(N^2)`) | No | 72.08% | 68.75% | 64.17% | 67.08% |
| **HARE-Omni carry (parsed query, `O(N)`)** | **Yes** | 57.92% | 65.83% | **71.67%** | **72.08%** |
| **HARE-Omni carry (plain query, `O(N)`)** | **Yes** | 60.83% | 65.42% | **72.50%** | **75.00%** |
| Cosine frame mean pool (offline bag of frames) | Offline | **89.17%** | **88.33%** | **88.33%** | **87.50%** |
| Final-step latency (HARE vs. Joint) | -- | 408 vs. 1,638 ms (4.0x) | 409 vs. 2,641 ms (6.5x) | 402 vs. 6,994 ms (17.4x) | **422 vs. 13,932 ms (33.0x)** |

With slow-decay initialization across all 24 layers, HARE-Omni climbs from `K=3` to `K=32` on the nested K-sweep (`75.00%` plain query / `72.08%` parsed query vs. `67.08%` joint) and matches offline joint attention within sampling noise on separate paired 60-family evaluations (`75.4%` vs. `78.8%` at `K=16`, `p=0.471`; `75.8%` vs. `76.2%` at `K=32`, `p=1.0`) at **`33.0x` lower final-step latency** (`422 ms` vs. `13,932 ms`; cumulative 34-frame streaming time is `~14.3 s` vs. `13.9 s` for a single offline joint pass). Offline bag-of-frames `cosine_mean_pool` leads fixed whole-clip classification (`87.5%` to `92.9%`), while ignoring temporal order (`50.0%` chance) and degrading sharply on untrimmed localization below.

#### Untrimmed Localization, Cross-Modal Transfer, Order, and Progressive Streams

| Multimodal Streaming Benchmark | HARE-Omni Result | Baselines & Controls |
|---|---|---|
| **Untrimmed 40-frame (10,322 tok) event pair localization** (`N=100` streams per protocol, chance = `2.5%`) | **62.0% Premature-B** / **51.0% Sym. Dual** | Stateless reset: `54.0%` / `48.0%`; running mean: `20.0%` / `32.0%`; Final-B heuristic: `89.0%` / `43.0%` |
| **Zero-shot text state into silent video** (paired `N=60` families, `240` queries/K) | **`K=0`: 50.00%**; **`K=3`: 56.67%**; **`K=6`: 59.58%** (plain query) | `K=6` video-only: `48.12%`; text-only: `50.00%`; mismatched text state: `37.08%`; retained-vector 50/50 fusion: `96.25%` |
| **Directional temporal order (`A` then `B` vs. `B` then `A`)** (`150` trials / `600` comparisons per K; `2,400` total) | **89.3%** at `K=3` to **88.7%** at `K=32` (with BiGRU parser) | Plain query: `47.2%`; `cosine_mean_pool`: `50.0%`; stateless `reset + parser`: `88.2%` (driven primarily by the query parser) |
| **Progressive H.264 `fMP4` byte prefixes** (`N=60` families = `240` queries, chance = `25.0%`) | `15%`: `25.3%`; `50%`: `36.5%` (`47.2%` elig.); **`75%` (`88.2 KiB`): `46.4%` (`52.8%` elig.)**; `100%`: `51.7%` | Stateless reset: `42.1%` at `75%` bytes, `47.6%` at `100%` bytes (`83.1%` / `92.5%` same opening pair for carry) |

## Usage

### Single-Vector, 128d Matryoshka, and Optional SaliencePooler

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("SixOpen/HARE", trust_remote_code=True).cuda().eval()
tokenizer = AutoTokenizer.from_pretrained("SixOpen/HARE")

texts = [
    "Apple released a new iPhone model today",
    "The latest iPhone was announced by Apple",
]
enc = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
enc = {k: v.cuda() for k, v in enc.items()}

with torch.no_grad():
    hidden = model(**enc).last_hidden_state
    tok128 = model.project_colbert(hidden)
    sal_embs = model.salience_pool(hidden, enc["attention_mask"])

mask = enc["attention_mask"].clone()
mask[:, 0] = 0
lengths = enc["attention_mask"].sum(dim=1)
for i in range(mask.size(0)):
    if lengths[i] > 1:
        mask[i, lengths[i] - 1] = 0
m = mask.unsqueeze(-1).float()
mean_embs = F.normalize((hidden * m).sum(1) / m.sum(1).clamp(min=1e-9), p=2, dim=-1)
similarity = (mean_embs[0] @ mean_embs[1]).item()
```

### Stateful Streaming, Portable `.hare` State Files, Forking, and Merging

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("SixOpen/HARE", trust_remote_code=True).cuda().eval()
tokenizer = AutoTokenizer.from_pretrained("SixOpen/HARE")

chunks = [
    "Today we cover quantum computing fundamentals and qubits in superposition.",
    "Entanglement links qubit states across distance, enabling exponential speedups.",
    "Shor's algorithm factors large integers in polynomial time, impacting RSA.",
]

state = None
chunk_embs = []
with torch.no_grad():
    for text in chunks:
        enc = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        mask = enc["attention_mask"].cuda()
        hidden, state = model.encode_block(ids, mask, past_state=state, return_state=True)
        emb = F.normalize(hidden.mean(dim=1), p=2, dim=-1)
        chunk_embs.append(emb)

    model.save_cartridge(state, path="session.hare", meta={"topic": "quantum"})
    loaded_state = model.load_cartridge("session.hare", device="cuda")

    branch_states = model.fork_state(loaded_state, num_branches=2)
    merged_state = model.merge_cartridges(loaded_state, state)

chunk_mat = torch.cat(chunk_embs, dim=0)
```

### HARE-Omni Multimodal Streaming and Compositional Temporal Queries

```python
import sys
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoProcessor

pkg_dir = snapshot_download(
    "SixOpen/HARE",
    allow_patterns=["hare_v2.py", "omni/*"],
)
sys.path.insert(0, pkg_dir)
from omni.hare_omni import HareOmniModel

base = AutoModel.from_pretrained(
    "google/embeddinggemma-2",
    dtype=torch.bfloat16,
    attn_implementation="eager",
).cuda().eval()
processor = AutoProcessor.from_pretrained("google/embeddinggemma-2")

ckpt_path = f"{pkg_dir}/omni/hare_omni_adapters_bf16.pt"
omni = HareOmniModel.from_pretrained_adapters(base, ckpt_path).cuda().eval()

query_inputs = processor(
    text="A video showing archery after a scene of flying a kite.",
    return_tensors="pt",
)
query_inputs = {k: v.cuda() for k, v in query_inputs.items()}
with torch.no_grad():
    q_emb = omni.encode_query(query_inputs, truncate_dim=768)
```

## Architecture and Files

* **Text HARE (`model.pt`, 385.8 MB BF16):** `Alibaba-NLP/gte-modernbert-base` (149M) + 22 parallel generalized Householder gated delta-rule branches (`8` heads x `64d`, slow-decay initialization, optional `SaliencePooler`, Triton forward/backward scan kernel, and `.hare` state operations in `hare_v2.py`).
* **HARE-Omni (`omni/hare_omni_adapters_bf16.pt`, 60.6 MiB BF16):** 24 parallel generalized Householder gated delta-rule adapters (`8` heads x `64d` on `512d` hidden states with `768d` Matryoshka output projection) + 2-layer BiGRU temporal query parser mounted across all 20 sliding-window and 4 global attention layers of frozen `google/embeddinggemma-2` in `omni/hare_omni.py`.

## Training Data and Evaluation Splits

* **Text HARE:** Phase 1 mean-pool alignment distills `sentence-transformers/all-nli` (`triplet`, train) and `sentence-transformers/natural-questions` (train) from `Alibaba-NLP/gte-modernbert-base` and `Qwen/Qwen3-Embedding-0.6B`. Phase 2 freezes all 149M backbone weights and trains the 22 recurrent branches for 500 BPTT steps on `wikimedia/wikipedia` (`20231101.en`, train) and `HuggingFaceFW/fineweb-edu` (`sample-10BT`, train), followed by 450 unified steps alternating entity-disjoint `hugosousa/TimeQA` biography updates and associative overwrite alongside streaming distillation. None of SWE-bench, SummScreenFD, GovReport, Qasper, LongEmbed, BEIR, LoCo, or held-out TimeQA test entities appear in training.
* **HARE-Omni:** Trained for 320 BPTT steps on 11 disjoint action and music classes from `UCF101` and `FYQ12138/MUSIC_duet_videos`, excluding all 5 held-out `nateraw/kinetics-mini` evaluation classes (`archery`, `bowling`, `flying_kite`, `high_jump`, `marching`) as well as `openslr/librispeech_asr` and `ashraq/esc50`.

## Intended Uses and Scope

* Incremental semantic indexing over live transcripts, multi-turn coding agent sessions, distributed file transfers, and progressive `fMP4` video or audio streams where content must be searchable before download completion.
* Multi-vector (`768d` or `128d` Matryoshka token MaxSim) and single-vector chunk retrieval over short and 32K+ token documents, plus portable `.hare` state transfer, merging, and speculative branching.
* Streaming context is causal (left-to-right): each chunk or video frame conditions on all preceding context stored in the recurrent state while right context remains local to the current block (`O(N)` work applies to sequential append arrival; out-of-order fragment arrival caches one state per active contiguous span).

## Citation

```bibtex
@article{osman2026hare,
  title={Stateful Embeddings via State-Gated Parallel Recurrence},
  author={Osman, Alper-Ender},
  year={2026}
}
```
