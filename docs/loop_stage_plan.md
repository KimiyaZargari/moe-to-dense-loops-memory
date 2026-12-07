# Loop stage plan (Stage 2): recover MoE→dense quality with loops instead of parameters

> Legend: **[ASSUMPTION]** = not read from code. **[REPO ≠ PROMPT]** = the repo contradicts the prompt.

## Target update (2026-11-29)
**The target is no longer GSM8K.** It is recovering the teacher's arithmetic and multi-step in-context reasoning. Pre-registered main metric (fixed before any math-distilled checkpoint was evaluated): **A** = mean accuracy over lm_eval `arithmetic` 1dc, 2dm, 4da, 5ds; **V** = mean variable-chain accuracy over depths 2-6; **combined** = (A+V)/2, with A and V also reported separately. Secondary: `asdiv_spaced`, multi-number addition, GSM8K gold-solution NLL. Sanity: held-out finemath and FineWeb-Edu KL. Where this document says "GSM8K" as the metric or headline (the finished 5M-token pilot's decision rules), read it as historical: those rules stay as recorded for the pilot, but scaled-up runs are judged on the main metric. Baselines (bf16): teacher A 64.0%, V 13.2% (below the 25% floor of the chain task), distill_1B A 1.7%, V 18.7%. Before the loop stage, distill_1B is being math-distilled (`models/math_distill_100M`, ~100M finemath-4plus tokens, snapshots every 20M; `scripts/run_math_distill.sh`) and the loop arms will start from it; the loop pilot's distill_1B-based results remain valid as pilot evidence only. Evaluation tooling: `scripts/run_reasoning_eval.py` (chains, addition), `configs/lm_eval_tasks/asdiv_spaced.yaml` (the upstream asdiv scores 0% for every model by a missing leading space), `scripts/collect_math_distill.py`.

## core_loop: plain middle-block repetition (added 2026-11-30)
`LoopConfig(mechanism="core_loop", T, core_start=8, core_end=15)`: layers [0, a) once; layers [a, b] applied T times in sequence (pass t of layer l has its own KV slot l + L*(t-1), kv_mode "fresh"); layers (b, L) once. Plain repetition: no gates, no LoRA, no input re-injection, **no new parameters** (state_dict keys = the student's), so a core_loop checkpoint is the student's weights plus a config; T=1 is the unmodified stock forward (bit-equal, tested in fp32/bf16, eval/train). Forward FLOPs per token vs the student: 1.296 / 1.593 / 1.889 for T = 2 / 3 / 4 (`counters.core_loop_flop_ratio`, S=1024). Code: `loops/modeling.py` (`_core_forward`; diagnostics record per-pass residual norms in `model.model.rec`), `loops/verify.py` (class + forcing T=1 must change logits), `scripts/train_loop.py --mechanism core_loop`, tests `tests/test_core_loop.py` (identity, no new params, call counts, equivalence to a plain deeper stock Granite with copied weights, KV-cache equality, gradients, round trip). Evaluation commands: `scripts/run_core_loop.sh` (Stage 1 training-free T=1..4 via config-only symlinked checkpoints `scripts/make_core_loop_ckpts.py`; Stage 2 arm L vs C1' on the same 100M finemath tokens).

## Status (updated 2026-11-22, after the repo reorganisation)
Repo layout now: `compress/` (calibrate_experts, moe_to_dense, selection, convert, **distill**), `loops/` (this stage's package, importable after `pip install -e .`), `scripts/` (stage-independent CLIs: run_eval, make_config, summarize_results, plot_results, smoke_test, **train_loop**), `tests/`, `memory/` (stage 4, empty). `scripts/distill.py` no longer exists: the distillation code is `compress/distill.py` and `scripts/train_loop.py` imports its `PackedStream`, `lm_losses`, `hidden_loss`, `lr_at`.
* **Done:** `loops/` config, ghost gate, looped model, converter, counters; mechanisms `gated_loop` and `lora_loop` (variant (a) only); `scripts/train_loop.py` (also the C1 control via `--mechanism none`); `tests/test_gated_lora.py` (identity fp32/bf16 eval+train, gradients, counters, save/load round trip) all passing; real-student identity checked on `distill_1B`/`distill_200M` weights.
* **Smoke run (measured):** `gated_loop`, T=2, 8 middle layers, micro-batch 1, `distill_1B` → ~9.6k tok/s; mean α rose 0→0.065 in 160 steps and the ghost gate switched off in every layer.
* **Not done:** `attn_loop`, `routed_loop`, `core_loop`; `lora_loop` variants (b′)/(b″); `eval_kl.py` (**deferred at your request**), `analyze_loops.py`, `loop_suite.yaml`; `import loops` hook in `scripts/run_eval.py`; tiny-overfit and KV tests; C1 pilot throughput.
* **Decisions applied:** `distill_1B` (finished: 30,517 steps, 1B tokens, final train KL ≈0.29) is the base; path (B) (loop the existing k=8 student) is now the default.

## 0. Step-0 findings (read from the repo)

### 0.1 What the "students" actually are — [REPO ≠ PROMPT], most important finding
| Prompt says | Repo says |
|---|---|
| "S200 ≈ 200M params, ≈2 blocks" | **No such model exists.** `models/granite-1b-dense-doacp-k8` is **k=8 → d_ff=8·512=4096, 427.8M params** (my count: 24·(2d²+2d·d_kv+3d·d_ff)+V·d = 427.8M). The "200M" in `distill_200M` is **200M distillation *tokens***. |
| "S1B ≈ 1B params" | Nothing at 1B params. `models/distill_1B` is **1B distillation tokens** continuing from `distill_200M` (same 428M model). It has since **finished** (30,517 steps, final train KL ≈0.29, GPU free). |
| (implied) k=2 student ≈ 201M | would be d_ff=1024, 201.3M params — buildable with `moe_to_dense.py --k 2` but **not built or distilled**. k=16 → ~880M, k=32 (unpruned) → 1.33B. |

Consequences:
* Prompt's **C4 "≈430M, d_ff=4096"** *is the existing k=8 student*. So the prompt's design is coherent only if S200 = a **new k=2 student**. Either (A) build+distill k=2 as S200, with existing k=8 as C4 and teacher/k=16 as ceiling, or (B) loop the existing k=8 (428M) directly, with C4 = k=16 (~880M) and C5 = teacher. **Plan is parameterised by `--student`; default = (B)** (see Q1; (A) remains possible via `--student`).
* **routed_loop is feasible on k=8** (8 blocks/layer, not degenerate) — and on k=2 only 2 blocks (degenerate, as prompt says). So Experiment 3's "S1B" should simply be the k=8 student.

### 0.2 Student config (from `models/*/config.json`, = teacher config minus MoE keys)
d_model=1024, L=24, 16 heads / 8 KV heads (head_dim 64, d_kv=512), d_ff=4096, SwiGLU (`silu`), `GraniteRMSNorm` eps 1e-6, no biases, tied embeddings, vocab 49152, rope θ=1.5e6.
µP multipliers (verified identical in teacher config): `embedding_multiplier=12`, `attention_multiplier=0.015625` (=1/head_dim, used as SDPA `scaling`), `residual_multiplier=0.22`, `logits_scaling=6`. **`attention_dropout=0.1`** (see 0.6).
HF class: stock `transformers.GraniteForCausalLM` (transformers 5.22.1 in `.venv`, torch 2.11+cu128). Decoder layer is pre-norm: `h += 0.22·Attn(input_ln(h)); h += 0.22·MLP(post_attn_ln(h))`. `GraniteDecoderLayer` is a `GradientCheckpointingLayer`; attention takes `layer_idx` and calls `past_key_values.update(k,v,layer_idx)`.
Teacher router (`GraniteMoeTopKRouter`): logits=`x@Wᵣᵀ` [E=32], top-8, **softmax over the 8 logits only**; router input is `post_attention_layernorm(h)` — same tensor the dense FFN sees.

### 0.3 How the dense FFN was built (`compress/moe_to_dense.py`)
**Pure pruning, no merging.** DO-ACP picks k experts/layer; `gate`/`up` rows concatenated, `down` columns concatenated and **scaled by 1/k (=1/8) baked into `down_proj`**. Block *i* of layer *l* = columns/rows `[i·512,(i+1)·512)` = teacher expert `selection[l][i]`. Mapping is saved in `selection.json` (`{"method","k","selection":[[ids]·24]}`) next to every checkpoint (copied by `distill.py`), also in `distill_200M`. Router is dropped (teacher router rows are still in the HF cache). Calibration stats (cp, rms, freq, gram [24,32,32]) in `models/granite_calib_stats.pt` → usable to rank *dropped* experts for lora_loop(b′).
Caveat for routed_loop/lora_loop(b′): after 200M–1B tokens of distillation the blocks have drifted from the teacher experts; "init from teacher rows" is approximate (report cosine to teacher expert as a diagnostic).
Because of the baked 1/8: a routed block output must be rescaled by **×k** if gate weights g sum to 1 (see routed_loop).

### 0.4 Distillation loop (`compress/distill.py`)
Loss = 0.9·T²·KL(teacher‖student) + 0.1·CE + 0.5·hidden-MSE (every 6th layer + last, normalised by teacher second moment). T=1. **Teacher online** (bf16, frozen, eval) each step — no cached logits. Student fp32 master weights under bf16 autocast, AdamW(β=(0.9,0.95), wd 0, fused), lr 3e-5, warmup 100, cosine to 0.1×, clip 1.0, seq 1024, micro-batch 2 × accum 16 = 32,768 tok/step, `--grad-checkpoint` optional. Data: streamed FineWeb-Edu `sample-10BT`, packed (EOS-joined, no padding), `--skip-docs` (200M run: 20,000; 1B run: 185,000; loop runs default 1,500,000, past both). Checkpoint: `train_state.pt` {student, opt, step, docs_consumed} every 500 steps; final = HF `save_pretrained` **in bf16** (+tokenizer, selection.json, train_args.json, train_log.jsonl). Measured: **12.3k tok/s on RTX 5080 (16 GB)** at 428M student + online MoE teacher, loss KL≈0.46–0.48 at 200M tok. No new params possible: optimizer groups are `ndim≥2` / `<2` only; `PackedStream` has no seed/shuffle (order is deterministic given skip-docs — good for identical data order).
Held-out region: 1B run ends at ≈1.1M docs; sample-10BT ≈9.7M docs → use **skip ≥ 5,000,000 docs for held-out KL/ppl** [ASSUMPTION: verify doc count when first streaming].

### 0.5 Eval (`scripts/run_eval.py`, `configs/templates/*.yaml`)
lm_eval 0.4.13 via `simple_evaluate(model="hf", model_args={pretrained, dtype, ...})`; dtype **float16**, max_length 4096, batch 4, seed 0, `log_samples: true` (samples jsonl are git-ignored), results to `results/<run>_<ts>/{results.json,config.yaml,environment.json}`. Existing tasks: knowledge = triviaqa 5-shot, arc_easy 25-shot, mmlu_continuation 5-shot; reasoning = gsm8k 5-shot, hellaswag 10-shot, winogrande 5-shot; "medium" = limits 1000 (mmlu 30/subject). **No arc_challenge, piqa, lambada configs yet; no teacher-KL/ppl eval exists.** Only `triviaqa` (and gsm8k) are `generate_until` → need a correct KV cache; the rest are loglikelihood (single forward).
Reference numbers (200M-token distill, medium): triviaqa EM 0.051, arc_easy acc 0.566, mmlu_cont 0.268 → triviaqa is near floor at this size (low signal), mmlu near chance.

### 0.6 Findings worth fixing before the loop runs
1. **Attention dropout 0.1 is active during distillation** (`student.train()` + config 0.1; teacher in eval). Granite is trained with 0 in practice. All loop runs and controls should set `attention_dropout=0.0` (same for all, incl. C1). Identity tests run in `eval()`.
2. Checkpoints are saved bf16 → loop-phase continuation starts from bf16-rounded weights (fine, same for all arms). New loop params saved **fp32**.
3. Eval dtype fp16 ≠ train bf16: keep for comparability with existing numbers; identity tests run both.
4. Single 16 GB GPU (RTX 5080); free since `distill_1B` finished. Runs are sequential.

## 1. Open questions for you (defaults in bold)
- **Q1 Student set:** (A) build+distill k=2 as S200 [C4 = existing k=8; ceiling = teacher] or (B) loop the existing k=8 directly [C4 = k=16, ~880M, needs conversion+distill]? **Default now B** (confirmed by your clarification that `distill_200M` means tokens; C4 = k=16 needs conversion + distillation).
- **Q2 Base checkpoint for k=8 things:** `distill_200M` (more headroom) vs `distill_1B` final (strongest Stage-1 output; **ready**). **Default: `distill_1B` for all reported runs; `distill_200M` only for quick development.** Token accounting must be equal across arms.
- **Q3 Budget/GPU:** only RTX 5080 16 GB seen. How many GPU-days and is more than one GPU available? Estimates below assume 1×5080.
- **Q4** `attention_dropout=0` for all stage-2 runs OK? **Yes.**
- **Q5** Use gradient "ghost gate" trick (§4.1) for exact-identity + non-zero grads, vs α_t init ε? **Ghost gate.**
- **Q6** Full-test-set lm_eval for every run (cost, §6) or only final arms + teacher-KL/ppl for all? **Latter.**
- **Q7** Is the `models/` dir + `results/loop_*` naming (gitignore already allows `results/loop_*`) fine? **Yes.**

## 2. File / module layout (no Stage-1 file edited except a 1-line import in `scripts/run_eval.py`)
```
loops/                      # imported as `loops` (pyproject packages: compress, loops, memory)
  __init__.py               # [done] registers LoopedGraniteConfig / LoopedGraniteForCausalLM with the Auto classes
  config.py                 # [done] LoopConfig dataclass, LoopedGraniteConfig(GraniteConfig)
  modeling.py               # [done] LoopedGraniteDecoderLayer / LoopedGraniteModel / LoopedGraniteForCausalLM,
                            #        LoopFFN (alpha, gamma, per-iteration LoRA); gated_loop + lora_loop live here
  gates.py                  # [done] ghost gate `gated(alpha, f, eps)`
  convert.py                # [done] convert(student|path, LoopConfig) -> looped model (base keys unchanged)
  counters.py               # [done] param / FLOP / KV-bytes formulas
  attn.py                   # [todo] attn_loop (+ fresh/reuse KV)       cache.py  [todo] per-(layer,iter) cache slots
  routed.py                 # [todo] routed_loop (block-sliced FFN, router)
  core.py                   # [todo] core_loop (prelude / core / coda)   hooks.py  [todo] residual-norm / entropy logging
scripts/
  train_loop.py             # [done] continued distillation with/without a loop; imports compress.distill helpers
  run_eval.py               # EDIT [todo]: `import loops` before lm_eval so looped checkpoints load
  eval_kl.py                # [deferred] held-out teacher-KL + ppl (+ per-sequence arrays for paired bootstrap)
  analyze_loops.py          # [todo] paired bootstrap, kill criteria, tables
configs/loop/*.yaml         # [todo] one per run (currently runs are driven by CLI flags)
configs/templates/loop_suite.yaml   # [todo] arc_easy, arc_challenge, mmlu_continuation, triviaqa, hellaswag, piqa, lambada_openai, winogrande; full
tests/
  test_gated_lora.py        # [done] identity, grads, counters, round trip for gated_loop / lora_loop
  test_kv.py test_overfit.py test_routed.py ...   # [todo]
docs/loop_stage_plan.md     # this document
```
Why a package + subclassing: `LoopedGraniteDecoderLayer` **inherits** `GraniteDecoderLayer` and keeps attribute names (`self_attn`, `mlp`, `input_layernorm`, `post_attention_layernorm`) → the looped `state_dict` is a strict **superset** of the student's (base keys unchanged; new keys under `loop.*`). So `student → looped` = build looped model, `load_state_dict(student_sd, strict=False)`, assert missing keys ⊆ `loop.*`, then run mechanism init. Stage-1 code untouched.

**HF round trip / lm_eval:** `LoopedGraniteConfig(model_type="granite_loop", loop=...)`; `AutoConfig.register`+`AutoModelForCausalLM.register` in `loops/__init__.py`; `save_pretrained` writes config.json with the loop block. lm_eval loads via `pretrained=<dir>` once `import loops` ran (one-line edit in `run_eval.py`). Not loadable by a vanilla `GraniteForCausalLM` (documented; unmerged adapters / routers have no vanilla equivalent). Test: save→`AutoModelForCausalLM.from_pretrained`→logits bit-equal. Fallback if registration is fragile in transformers 5.x: ship `modeling.py` in the checkpoint with `auto_map` + `trust_remote_code=True` in run_eval model_args.

`LoopConfig` fields (implemented: `mechanism∈{gated_loop,lora_loop}`, `T`, `layers`, `lora_rank`, `ghost_eps`, `norm_per_iter`, `init_seed`; planned: `attn_loop`, `routed_loop`, `core_loop` and the rest): `mechanism∈{gated_loop,lora_loop,attn_loop,routed_loop,core_loop}`, `T`, `layers` (`all` | list | `middle:K`), `scope∈{ffn,block}` (gated_loop), `alpha_init` (default [1,0,0…]), `norm_per_iter`, `lora_rank`, `lora_targets`, `lora_init∈{zero_b,ghost_svd,lsq}`, `kv_mode∈{fresh,reuse}` (attn_loop/core_loop), `route_top_m`, `core_layers`, `train_T_dist`, `bptt_last`, `ghost_eps`.

## 3. Shared formulas (used by `counters.py` and tests)
d=1024, d_kv=512, d_ff=4096 (k=8) or 1024 (k=2), L=24, V=49152.
* P_attn = 2d² + 2d·d_kv = 3.146M/layer; P_ffn = 3·d·d_ff = 12.58M (k=8) / 3.15M (k=2).
* Fwd FLOPs/token ≈ 2·(ΣP) + attention-score term 2·L·S·d (causal, S=ctx). Train ≈ 3× fwd.
* ΔFLOPs per extra FFN iteration per layer = 2·P_ffn (+ 2·3r(d+d_ff) if LoRA; +2·d·(norm) negligible). Extra attention iteration = 2·P_attn + score term.
* LoRA ΔParams = (T−1)·K·3r(d+d_ff). (r=16,k=8,T=4,K=24 → 17.7M = 4.1%.)
* KV bytes/token (bf16) baseline = L·2·8·64·2 = 49,152 B; attn_loop-fresh = ×T on looped layers; attn_loop-reuse ×1.
* FLOP-match checks: k=2 S200 with FFN looped 4× on all layers has FFN FLOPs = k=8 dense FFN (C4) — the counter must confirm (attention/embedding terms unchanged ⇒ equal). 
* 3 hand-checked cases in `test_counters.py` assert counter == formula exactly and == `sum(p.numel())` for params.

## 4. Per-mechanism spec

Common to all: wrapper only changes layers in `loop_layers`; identity-at-init means **logits bit-equal to the student in eval mode, same dtype, for every T∈{1..8}** (α_1=1 uses the *original* `mlp`/`post_attention_layernorm` modules and the original op order; added terms are `h + 0.22·0·f(h)` = exactly `h` for finite `f`). Residual multiplier 0.22 is applied to every added branch via one helper `add_branch(h, f, alpha)`.

### 4.1 Gradient dead-zone fix (applies to lora_loop, gated_loop, routed_loop, attn_loop, core_loop gates)
Exact identity needs α_{t≥2}=0, but then ∂L/∂(γ_t, A_t, B_t, router, ghost params) ∝ α_t = 0 at step 0 (and ∂/∂A_t ∝ B_t=0 for LoRA). Only α_t itself gets gradient (0.22·⟨g,f⟩). Options:
1. **Ghost gate (recommended).** `out = α·f + (ε·f − (ε·f).detach())`. Forward is *exactly* `α·f` (the bracket is exactly 0 in floating point) ⇒ bit-identity preserved; backward behaves as gate (α+ε) ⇒ every downstream parameter gets non-zero gradient at step 0. ε=1e-2 held until |α_t| > ε then switched off (or annealed over the first 500 steps). With AdamW the update magnitude is normalised, so the surrogate scale barely matters. LoRA keeps standard init: A ~ Kaiming, B = 0. **Correction (found while testing):** B gets a non-zero gradient at step 0, but **A's gradient is exactly zero while B = 0** (∂L/∂A ∝ B) — the ghost gate cannot fix this. A becomes non-zero after B's first optimizer step. So the gradient test asserts: every new parameter except LoRA A has a non-zero gradient at step 0, A's gradient is exactly zero at step 0 and non-zero after one update.
2. α_t = ε>0 init: simple, but breaks bit-identity (perturbation ≈ 0.22·ε·‖f‖ relative); allowed only as a fallback with tolerance check (bf16 logits max-abs-diff < 1e-2, KL<1e-4).
3. Separate LR for α (**needed regardless**): α in own param group, lr_α≈1e-2 (vs 3e-5 base), wd 0, otherwise α takes ~1e4 steps to move. Same for γ_t (lr ≈1e-3, wd 0).
Test `test_grads.py`: at step 0 run fwd+bwd on a random batch with KL loss vs a perturbed copy of the model as target (so loss gradient ≠ 0 even at identity — **note at exact identity KL(student‖student)=0 gives zero gradient to everything; the test must use real teacher/perturbed-target logits**), assert `grad.abs().max() > 0` for every new parameter (LoRA A: after the first update, see above), and assert logits equal the unlooped student (bf16 ⇒ exact; fp32 ⇒ atol 0).

### 4.2 gated_loop — gated tied loop (+ main control C2)
```
# per looped layer l (FFN scope):  attention unchanged
h = h + 0.22*attn(input_ln(h))
for t in 1..T:
    x = gamma_t ⊙ post_attn_ln(h)            # t=1: gamma_1≡1 (not a param) → original module path
    h = h + 0.22 * alpha_t * mlp(x)          # mlp = ORIGINAL tied FFN_W
```
Block scope: loop the whole `GraniteDecoderLayer` body (attn+FFN, per-iteration γ for both norms, α for both branches; fresh KV or reuse per attn_loop rules — block scope + generation reuses §attn_loop cache design; implement after FFN scope).
New params per looped layer: α_{2..T} (scalars; 1 per branch), γ_{2..T} ∈ R^d init 1 (norm gain relative to existing weight). Tiny (T·K·1025).
Init: α=[1,0,…,0], γ=1. Layer choice: `all`, or `middle:K` (default K=8 → layers 8–15).
Tests: identity per T; grads (ghost gate); FLOP counter = +2·P_ffn per extra iteration per looped layer.
Risk: with tied W and tiny α the extra iterations are initially no-ops and the optimizer must raise α along a direction where re-applying the same FFN helps; if α_t→0 (kill criterion) the mechanism is dead. Mitigation: log α_t; α LR sweep {1e-3,1e-2}.

### 4.3 lora_loop — per-iteration LoRA on the looped FFN (your idea)
```
for t in 1..T:
    x = gamma_t ⊙ post_attn_ln(h)
    if t==1: y = mlp(x)                                      # unchanged
    else:    y = down(act(gate(x)+B_g,t A_g,t x) * (up(x)+B_u,t A_u,t x)) + B_d,t A_d,t(hidden)   # UNMERGED: W x + B(A x), never form W+BA
    h = h + 0.22*alpha_t*y
```
Adapters are applied as separate low-rank matmuls at inference (never merged — tied W stays shared). New params: per (t≥2, looped layer) 3r(d+d_ff).
Init variants
* **(a) zero-B + gate:** A~Kaiming-uniform, B=0, α_t=0 (+ghost gate). Then lora_loop(a) ⊃ gated_loop and starts exactly as gated_loop.
* **(b′) "ghost expert":** iteration t≥2 adds, *besides* tied FFN_W+LoRA-free path, a rank-r SwiGLU side path whose three matrices (each a 512×1024 / 1024×512 expert matrix) are initialised by **truncated SVD** (rank r) of one **dropped** teacher expert of that layer (default: highest ACP among the 24 dropped from `granite_calib_stats.pt`; option: gram-weighted average of top-j dropped = "Fisher-merged"), shapes: gate/up `B[512,r]A[r,1024]`, down `B[1024,r]A[r,512]`; down pre-scaled by 1/8 to match the student's baked scale; gated by α_t=0 (+ghost gate). [ASSUMPTION: this is the intended reading of "rank-r SwiGLU side path"; hidden width stays 512, only the *matrices* are rank-r.] **Pre-training diagnostic (go/no-go for b′):** report per layer the energy fraction ‖UΣ_rVᵀ‖²/‖W‖² and cosine of the truncated expert's output to the full expert's on calibration tokens; at r=16 of 512 expect low (~10–30%) — if <10% the ghost expert is little better than random and (b′) is dropped.
* **(b″) optional least-squares:** closed form exists only for the *down* projection: given student hidden activations H=act(gate x)*up x on teacher-input calibration tokens and residual R = (teacher MoE out − student FFN out), reduced-rank regression gives B_d A_d = rank-r truncation of (HᵀH)⁻¹HᵀR; gate/up stay variant (a). Requires a teacher-activation capture pass (hook `block_sparse_moe` in / out per layer, like `Collector` in calibrate_experts.py). Note the student sees its own stream, not the teacher's — fit is approximate. Optional, last.
Tests: identity per T; grads all new params at step 0 (ghost gate); param count == 3r(d+d_ff)(T−1)K; adapter output-norm logging; **unmerged check** (no `W+BA` materialised: assert module has no merged weight and `state_dict` base keys unchanged after training).
Risk: C3 (param-matched untied) and gated_loop may match it ⇒ the kill criterion "C3 ≥ lora_loop" is the real test; second risk, rank 16 of 4096-wide FFN is a very small update vs a full second FFN.

### 4.4 attn_loop — attention-only loop, FFN once ("MixerLoop"-style)
```
for t in 1..T:
    h = h + 0.22*alpha_t*attn_t(input_ln_t(h))   # attn weights tied; t=1 path = original module, alpha_1=1
h = h + 0.22*mlp(post_attn_ln(h))                # once, unchanged
```
KV variants:
* **fresh**: each iteration projects its own K,V from its input ⇒ KV cache ×T on looped layers. Needs T cache slots per layer. HF `DynamicCache` is indexed by `layer_idx`; calling `self_attn` T times with the same idx would *append* T entries to one layer's cache (sequence length corrupted). Solution: per-iteration lightweight attention view sharing weights with `layer_idx' = l·T + t` and cache built with `num_layers = Σ_l T_l` (`cache.py`; custom `Cache` subclass or `DynamicCache` with expanded layer list; `GraniteModel.forward` builds `DynamicCache(config=...)` itself ⇒ override in `LoopedGraniteModel.forward` / pass in a pre-built cache in `prepare_inputs_for_generation`).
* **reuse**: iteration-1 K,V (post-RoPE) are reused; iteration t≥2 computes only Q from its own input and attends over K₁,V₁ ⇒ cache ×1. Implement as a custom attention function taking external K,V (stash K₁,V₁ in a per-forward dict; no cache update for t≥2). Prefill/decode consistent because K₁,V₁ depend only on iteration-1 states.
Both variants: α_t (init 0 for t≥2) + optional per-iteration input-norm γ. `test_kv.py` asserts (i) logits(generate with cache) == logits(full forward) for both variants, (ii) measured `cache` bytes == formula (×T vs ×1), for T∈{2,4}. lm_eval impact: only triviaqa uses generate; loglik tasks need no cache but must still work with `use_cache` toggled (set `use_cache=False` default for eval to avoid fresh-KV cost on loglik; generation path tested).
Cost: extra iteration = 2·P_attn (+score term) ≈ 1/4 of a k=8 FFN iteration. Risk: fresh-KV cache indexing in HF 5.x `create_causal_mask` / `get_seq_length` assumptions (they read layer 0's length — make slot 0 of each layer the true one).

### 4.5 routed_loop — routed recurrence over the dense FFN's expert blocks ("MoE-in-time")
Iteration 1 = dense FFN unchanged. t≥2:
```
r = R_t(x)   # x = gamma_t ⊙ post_attn_ln(h);  R_t: Linear(d→k), k=8 blocks
idx, g = topM(softmax over top-M logits)         # matches teacher router semantics (softmax over selected)
y = k * Σ_{e∈idx} g_e * FFN_block_e(x)           # blocks sliced from gate/up rows [e*512:(e+1)*512], down cols; ×k undoes baked 1/k
h = h + 0.22*alpha_t*y
```
Block-sliced execution: gather the M selected 512-wide slices per token. Efficient path = sort tokens by expert, per-expert matmuls on `weight[e*512:(e+1)*512]` views (no copies); simple path for tests = dense compute of all 8 blocks then mask (reference implementation to verify the sparse one).
Init: R_t rows = **teacher router rows** `router.weight[selection[l][i]]` from the HF teacher (rows in `selection.json` order) [valid because Stage 1 kept experts intact as blocks and saved the mapping; drift after distillation ⇒ approximate]; α_t=0 (+ghost). Teacher logits are over 32 experts; restricted to the retained 8 the softmax renormalises — expected, since block order = `selection[l]` order.
New params: R_t (d·k per iter-layer = 8,192) + γ_t + α_t. Log per-iteration routing entropy and expert load balance (no aux loss initially; add Switch-style balance loss option if collapse).
Scope: K=8 middle layers (8–15); on k=2 S200 degenerate (2 blocks) ⇒ **run on k=8 only**.
Tests: identity; grads; sparse==dense-masked reference to 1e-5; with M=8 and g=1/8 uniform, y == mlp(x) ⇒ routed_loop reduces to gated_loop (equivalence test!).
Risk: routing collapse, and teacher-row init is poorly matched after distillation; compare to random-init R as ablation.

### 4.6 core_loop — prelude / recurrent core / coda with input re-injection
```
s0 = h after prelude layers [0, a)                 # a = 8
e  = s0                                            # injected input x
s  = s0
for t in 1..T: s = Core(Adapter_t? ([s ; e]))      # Adapter: Linear(2d→d), init [0 ; I]... 
h  = coda(s)  # layers [b, 24)
```
Adapter init `W=[0 | I]` as specified ⇒ input to Core = e = s0 at t=1 means the recurrence on `s` is **ignored** at init; identity at T=1 holds, but for T≥2 `Core(Adapter([s;x]))=Core(x)` ⇒ iteration 2 recomputes the *same* thing as iteration 1 (output unchanged ⇒ identity holds for every T, but there is **no gradient path via s** until W[:, :d] moves; the ghost trick doesn't apply). Alternative: `W=[αI | I]` with scaling by ghost gate on the s-block: use ghost gate on the `s` branch only. [ASSUMPTION about intended [0;I] meaning; flag to confirm.]
Careful with µP: Core = student layers 8–15 *including* their residual form `h = h + 0.22·…`; Adapter output is a stream, so the Core's residual connection carries it — no extra 0.22 needed at the adapter (it is not a branch), but any *additional* branch (e.g. final "s − e" correction) must use 0.22.
Core layers are the existing layers 8–15 weights, **tied across iterations** (rolled), prelude 0–7, coda 16–23 unchanged ⇒ at T=1 equals student exactly (core runs once).
Training: T ~ Poisson-lognormal (mean 2–3, clipped 1..8); backprop through the last `bptt_last=2` iterations (earlier iterations `torch.no_grad`); test sweep T∈{1..8}. Seeds for T sampling fixed per step for reproducibility. KV: fresh (T×8 layers cache slots; `cache.py`) or reuse (iteration-1 K,V for all iterations); both tested like attn_loop.
Cost: T·(8 layers) vs 1·(8): added FLOPs (T−1)·8·(2P_attn+2P_ffn).
Risk: highest — recurrent depth needs far more tokens than 0.4B to be useful (Huginn/retrofit use B-scale tokens), and the sampled-T training complicates equal-FLOP controls (compare at *mean* T and at fixed test T).

## 5. Tests (pytest, small random-init config for CPU speed + one real-student smoke)
1. **Identity at init**, per mechanism × T∈{1,2,4,8} × {fp32,bf16,fp16}, eval mode, `assert_equal(logits)`; plus `generate` equality with cache.
2. **Non-zero grads** at step 0 for every new param except LoRA A, which must be non-zero after one update (4.1). [done]
3. **Counters vs hand formulas** (§3), params == Σnumel, FLOPs checked also vs `torch.utils.flop_counter.FlopCounterMode` on the fwd.
4. **KV-cache bytes during `generate`** (attn_loop/core_loop, fresh vs reuse) vs formula.
5. **Tiny overfit**: 2-layer random model, 8 fixed sequences, ~200 steps, loss ↓ >10× for each mechanism (catches dead gradients / wrong detach).
6. Save/load round-trip bit-equal logits; routed_loop sparse==dense reference; routed_loop(M=k,uniform)==gated_loop.

## 6. Logging, controls, eval
**Logging** (`hooks.py` → `train_log.jsonl`, extends distill's schema): per layer/iter α_t, ‖h‖ after each iteration (RMS), adapter-output RMS / ‖y_t‖/‖y_1‖, routing entropy + load (routed_loop), grad norm per new-param group, loss-spike flag (loss > 3× rolling median), tok/s.
**Controls — identical tokens, data order (fixed `skip-docs`, no shuffle in `PackedStream`), teacher, seed, LR schedule, dropout=0, same loss (0.9 KL + 0.1 CE + 0.5 hidden):**
* C1 base student continued-distilled, no loop. C2 = gated_loop. 
* C3 param-matched untied: widen d_ff of looped layers by the LoRA budget (3r·(T−1) extra hidden units/layer; new rows initialised from the student's own FFN rows? **zero-init down columns** to keep identity).
* C4 FLOP-matched dense: with the k=8 base, a k=16 student (~880M) is the dense model with the FFN FLOPs of the k=8 FFN looped 2× on all layers; compute the exact match with `counters.py` for the actual loop settings (not assumed). C5 ceiling: k=32 / teacher. (Under path (A) with a k=2 base, C4 would be the existing k=8.)
**Primary metrics:** held-out teacher-KL (T=1, fp32 logits) and ppl on ≥2M tokens from docs ≥5M, same tokens for all models; per-sequence arrays saved ⇒ paired cluster-bootstrap (resample sequences, 10k reps).
**lm_eval:** arc_easy, arc_challenge, mmlu_continuation, triviaqa, hellaswag, piqa, lambada_openai, winogrande, **full sets** (`limit: null`), few-shot as existing templates (arc_easy 25, mmlu 5, triviaqa 5, hellaswag 10, winogrande 5; arc_challenge 25, piqa 0, lambada 0 [ASSUMPTION]), stderr from lm_eval, `log_samples` for paired bootstrap on per-doc correctness. New template `loop_suite.yaml`. Note: only triviaqa generates; gsm8k dropped (≈floor at this size) — tell me if you want it kept. [2026-11-29: GSM8K is no longer a target; add the arithmetic subtasks, `asdiv_spaced` and the chain/addition sets (see Target update) to the loop suite instead.]
**analyze_loops.py kill criteria (encoded):** (i) |Δ|<1 SE vs C1 (paired); (ii) C3 ≥ lora_loop; (iii) closes <25% of the C1→C4 gap at equal FLOPs; (iv) α_t→0 (|α|<0.05 mean over looped layers at end); (v) gains on triviaqa/mmlu without perplexity/KL improvement. Go/no-go for Exp1: lora_loop or gated_loop beats C1 by >2 paired-SE on teacher-KL.

## 7. Run matrix + GPU-hour estimates (base = k=8 student, 428M, `distill_1B`)
**Throughput:** Stage-1 distill measured 12.3k tok/s (micro-batch 2, no loop) ⇒ ≈3.4 GFLOP/token (training ≈6·428M = 2.6G student + ≈0.8G teacher forward). Each extra FFN iteration adds 2·P_ffn forward FLOPs per layer (training ×3), i.e. ≈0.075 GFLOP/token/layer with P_ffn = 12.6M. Throughput ∝ 1/GFLOP, ×1.15 overhead for looped small kernels. **One measurement exists:** `gated_loop` T=2, 8 middle layers, micro-batch 1 → 9.6k tok/s (the formula predicts ≈9.0k). Everything else below is an estimate until a C1 pilot at micro-batch 2 is run.
Looping **all 24 layers** is expensive on this base (T=4 ≈ 8.8 GFLOP/token ≈ 4k tok/s ⇒ ~27 GPU-h per 0.4B), so the default arms loop **8 middle layers** (`--layers middle:8`).

| Run (0.4B tokens, 8 middle layers) | GFLOP/tok | tok/s | GPU-h |
|---|---|---|---|
| C1 unlooped (`--mechanism none`) | 3.4 | ~12.3k | ~9 |
| gated_loop T=2 | 4.0 | ~9.6k (measured, mb 1) | ~11.5 |
| gated_loop T=4 | 5.2 | ~7k | ~16 |
| lora_loop (a) r=16 T=2 / T=4 | +~10% | | ~13 / ~17.5 |
| lora_loop (b′) r=16 T=2 / T=4 | | | ~13 / ~17.5 |
| **Experiment 1 total (7 runs)** | | | **≈ 98 GPU-h ≈ 4 days** |
| C4 = k=16 (~880M) convert + continued distill | ~6 | ~7k | ~16 (+ conversion) |

Experiment 2 (equal added FLOPs, 0.4B): gated_loop, attn_loop-fresh, attn_loop-reuse, core_loop (+C4) ≈ 5 × ~13 h ≈ 65 GPU-h; rank×T sweep r∈{0,8,32,128}×T∈{1,2,4} on the winner at 0.2B tokens: 8 new runs × ~7 h ≈ 56 GPU-h.
Experiment 3 (routed_loop vs gated_loop at equal FLOPs vs lora_loop(b′) at equal params, K=8 middle layers, 0.3B, k=8 base): 4 × ~9–11 h ≈ 40 GPU-h.
Evals: teacher-KL/ppl (deferred, ≈ minutes/run); full lm_eval suite ≈ [ASSUMPTION] 1–2 GPU-h/model, only for final arms + C1/C4/teacher (~10 models).
**Total ≈ 270–300 GPU-h ≈ 11–13 days on one RTX 5080.** Budget/GPU count still open (Q3).

## 8. Implementation order and milestones
- **Step 0 — DONE except the `run_eval` import:** `loops/config.py`, `counters.py`, `LoopedGraniteForCausalLM` scaffolding, convert/save/load round-trip, `run_eval` import. Gate: round-trip + `test_counters` pass. Throughput: smoke-measured (see Status); C1 pilot at micro-batch 2 still to do.
- **Step 1 — DEFERRED (eval_kl.py not wanted now):** `eval_kl.py` (+ held-out doc offset check), C1 and base eval numbers; `loop_suite.yaml`; `analyze_loops.py` skeleton with paired bootstrap on existing C1 data. Gate: teacher-KL of base student reproducible (±SE) and ≈ training KL.
- **Step 2 — mostly DONE (train_loop.py, ghost gate, identity/grad/counter/round-trip tests; tiny-overfit test and block scope missing):** **gated_loop FFN-scope + ghost gate + identity & grad tests + α/γ param groups + `train_loop.py` + logging**; controls C1/C3/C4 scripts. Gate: identity bit-equal all T; grads all non-zero; tiny overfit passes.
- **Step 3:** Run Experiment 1 minimum: C1, gated_loop T=2/4 (while lora_loop LoRA lands).
- **Step 4:** lora_loop LoRA variants (a), (b′ diagnostics first), then (b″) optional. Gate: tests; Exp1 remainder; **go/no-go**.
- **Step 5:** attn_loop + `cache.py` + KV tests; gated_loop block scope. Exp 2 placement + sweep.
- **Step 6:** routed_loop router + sparse block execution + equivalence tests; Exp 3.
- **Step 7:** core_loop core/prelude/coda (last, highest risk, needs ≫ tokens; only if gated_loop/attn_loop show recurrence helps).
Each milestone ends with: tests green, a tiny real-student smoke (forward only, CPU if GPU busy), results folder `results/loop_<run>_<ts>/`.

## 9. Verification (end-to-end)
`.venv/bin/python tests/test_gated_lora.py` (or `pytest tests/`; pytest is not installed in the venv) → C1 pilot: `python scripts/train_loop.py --student models/distill_1B --mechanism none --tokens 5_000_000 --out models/loop_pilot_c1` (measure tok/s at micro-batch 2, replace §7 estimates) → same with `--mechanism gated_loop --T 2 --layers middle:8` → `scripts/run_eval.py` on a saved looped checkpoint loads and runs (needs the `import loops` hook; check one loglikelihood task and `triviaqa` for the generate path) → `scripts/analyze_loops.py` kill-criteria table (once `eval_kl.py` or benchmark per-sample logs are available for pairing).
