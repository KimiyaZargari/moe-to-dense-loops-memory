# Assumptions, deviations and ambiguities (selection sweep)

Code: `experiments/selection_sweep/` (stats, scores, ppl, phase1, charts), tests: `tests/test_selection_sweep.py`.
Paper: Kim et al., arXiv 2605.28207. Authors' released code: github.com/krafton-ai/moe-to-dense (read, not run).
No existing file in `compress/`, `models/` or `results/` was modified.

## Reused from existing code / newly written
| Item | Status |
|---|---|
| `compress.calibrate_experts.Collector` (hook, chunking, dense evaluation of all experts, fp64 sums) | reused (subclassed in `stats.py`) |
| `compress.convert.convert` (dense FFN from kept experts, down_proj x 1/k) | reused unmodified; wrapper `build_dense` restores the fp32 rotary buffer (see below) |
| `compress.selection.select_experts` / `d_optimal_select` | reused only for the `repo-*` reference methods and the equivalence test |
| SF | new (`scores.py`); equals the repo's `sf` (freq) |
| PP, PS | **new** (not in the repo) |
| CP, ACP | **new paper-faithful versions**; the repo's versions are kept as `repo-cp`, `repo-acp` |
| DO-CP, DO-ACP | **new** Schur-complement greedy (Alg. 2) with the paper's lambda_reg; repo versions kept as `repo-do-cp`, `repo-do-acp` |
| random controls | new, `random.Random(seed).sample(range(E), 8)` per layer, seeds 0 and 1 |
| calibration cache | **new** (`results/selection_sweep/calib/`); the old caches (FineWeb-Edu 1M tokens, packed 1024; the 85K WikiText packed one in `selection_wikitext_*`) were made with other settings and are not used by the sweep |

## Where the repo differs from the paper (new code follows the paper)
1. **DO ridge.** Repo: normalises G and K to mean diagonal 1 and uses an absolute ridge 1e-3. Paper / released code:
   lambda_reg = (1/(K E)) sum_e K_ee (released: `mean(diag K)/k`), i.e. 1/K = 0.125 in the repo's normalised units, 125x larger.
   (`d_optimal_select(reg=1/K)` is exactly the paper objective; test `test_do_greedy_is_logdet_greedy_with_paper_lambda`.)
2. **ACP norm.** Repo: RMS of ||f_e|| over the tokens routed to e. Paper: E_t[||f_e(t)||^2] with E_t over the calibration
   tokens (same E_t as in the Gram G_ij); released code: sqrt(G_ee), all tokens. Used: all tokens.
3. **CP probabilities.** Repo: Granite's router weights = softmax over the top-k logits only (= p renormalised over the
   selected set, always >= p). Paper / released code: softmax over all E logits. Granite's router returns the full logits
   (`router_logits`, float32), so p = softmax(logits) is rebuilt in `SweepCollector`. Test: p sums to 1 over experts per token.
   PP/PS/CP all use this p.

## Paper vs released code (paper followed; listed for the report)
- Gram: paper E_t over calibration tokens; released `GramCollector` subsamples 128 random tokens per sample. Used: all tokens.
- Released code pads every sample to 2048 and hands the model an attention mask, but pad positions still pass through the MoE
  layers and the importance hooks count them. Used: no padding (the paper's ~167 tokens/sample imply real tokens).
- PPL: released code scores the first 128 WikiText-2 test paragraphs (>50 chars) one by one; task asks for non-overlapping
  2048-token windows. Used: the task's protocol (`ppl.py`); absolute values are not comparable with the paper's Tables 14-15.
- Released scripts differ on the length filter (`len(text) > 100` vs `len(text.strip()) > 100`); used the latter.
- Paper Tables 14-15 show, at K = 8, different PPL for SF/PP/PS/CP under different *grouping* methods although "one expert per
  group" should make all groupings identical. Not explained in the paper; not investigated (pure pruning only here).

## Calibration
WikiText-103-raw-v1 train (HF `Salesforce/wikitext`; the `wikitext` id no longer resolves), first 512 rows with
len(text.strip()) > 100 in dataset order (as the released scripts), each tokenised alone, truncated at 2048 (none reached it),
no BOS, no packing, no padding, bf16 teacher (as the existing calibration). Granite tokenizer: 512 sequences = 101,339 tokens
(mean 198/sample) vs the paper's 85,352 (167/sample, Qwen tokenizer): +18.7%, more than 10%, so a second cache `cap85k`
(shortest prefix of the same 512 reaching 85,352 tokens: 443 sequences, 85,524 tokens) is evaluated alongside. Calibration was
run once per cache; all methods read the cache.

## Other
- E = 32, top-k = 8, 24 layers, expert intermediate 512 (d_ff = 4096), verified from the config (cache `meta`).
- `convert()` ends in `.to(bf16)`, which truncates the non-persistent rotary `inv_freq` to bf16; a loaded checkpoint keeps fp32.
  `build_dense` restores it, so in-memory models equal their saved checkpoints (PPL identical to the last digit; without it
  4215 vs 4218 on the rebuilt DO-ACP). This affects only evaluation of in-memory models, not any existing result.
- Pre-distillation PPL of these dense models is in the thousands; differences between them are not interpretable as a ranking
  of what the methods will reach after distillation (the paper says the same: post-distillation PPL spread collapses).
- Ties in top-K/greedy: first index (argmax); no ties occurred in practice (float scores).
