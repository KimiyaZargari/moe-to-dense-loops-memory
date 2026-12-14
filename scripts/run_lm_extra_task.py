"""Run a repo-local lm_eval task (configs/lm_eval_tasks/) with the same settings as run_eval.py (bf16, 5-shot).
Separate from run_eval.py on purpose (run_eval.py has no include_path)."""
import argparse, json, platform, time
from pathlib import Path
import lm_eval, torch, yaml
from lm_eval.tasks import TaskManager

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--task", default="asdiv_spaced"); ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out-dir", default=None, help="default: results/reasoning_eval/lm_eval")
ap.add_argument("--num-fewshot", type=int, default=5); ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--T", type=int, default=None, help="core_loop checkpoints only: test-time passes over the core block")
a = ap.parse_args()
import loops  # noqa: F401  (registers the looped Granite classes, so looped checkpoints load)
from lm_eval.api.registry import get_model

cfgj = Path(a.model) / "config.json"
looped = cfgj.exists() and json.load(open(cfgj)).get("model_type") == "granite_loop"
tm = TaskManager(include_path=str(ROOT / "configs" / "lm_eval_tasks"))
lm = get_model("hf").create_from_arg_obj({"pretrained": a.model, "dtype": "bfloat16"},
                                         {"batch_size": a.batch_size, "max_batch_size": None, "device": None})
if looped:  # evaluate looped checkpoints AS looped
    assert type(lm.model).__name__ == "LoopedGraniteForCausalLM", type(lm.model).__name__
    print("looped model check:", type(lm.model).__name__, lm.model.config.loop, flush=True)
else:
    assert type(lm.model).__name__ != "LoopedGraniteForCausalLM"
if a.T is not None:  # no parameters depend on T, so any T can be run on a core_loop checkpoint
    lc = lm.model.config.loop_cfg if looped else None
    assert a.T >= 1 and lc and lc.mechanism == "core_loop" and lc.T > 1, "--T needs a core_loop checkpoint"
    lm.model.model.set_passes(a.T)
    assert lm.model.model.passes == a.T
    print("test-time T:", a.T, flush=True)
res = lm_eval.simple_evaluate(model=lm, tasks=[a.task], num_fewshot=a.num_fewshot, limit=a.limit, task_manager=tm,
                              log_samples=True, random_seed=0, numpy_random_seed=0, torch_random_seed=0,
                              fewshot_random_seed=0)
ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
run = (Path(a.out_dir) if a.out_dir else ROOT / "results" / "reasoning_eval" / "lm_eval") / f"{a.name}_{a.task}{'_limit%d' % a.limit if a.limit else ''}_{ts}"
run.mkdir(parents=True)
(run / "config.yaml").write_text(yaml.safe_dump(vars(a) | {"dtype": "bfloat16", "seed": 0}))
(run / "environment.json").write_text(json.dumps({"torch": torch.__version__, "lm_eval": lm_eval.__version__,
                                                   "python": platform.python_version()}, indent=1))
samples = res.pop("samples")
(run / "results.json").write_text(json.dumps(res, indent=1, default=str))
for t, rows in samples.items():
    (run / f"samples_{t}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
print(json.dumps(res["results"], indent=1)); print("wrote", run)
