"""Synthetic smoke test of f19b_select.py + f19b_report.py (no real results read)."""
import json, random, sys, itertools
from pathlib import Path
sys.path.insert(0, "/mnt/B-SSD/fachel/dh-upgd-sweep/scripts")
import f19b_select as S
import f19b_report as Rp
import f19b_queue as Q
T = Path("/tmp/f19b/synth"); 
import shutil; shutil.rmtree(T, ignore_errors=True)
S.OUT = Rp.OUT = Q.OUT = T
random.seed(0)
def hist(std):
    return [{"stage": s, "factor_mean": 0.5, "dispersion": {"accumulated": {"sum": 50.0, "sumsq": 100*(0.25+std**2), "elements": 100,
             "fraction_counts": {"lt_0.1": 1, "lt_0.25": int(100*std), "lt_0.4": 3, "gt_0.6": 1}},
             "snapshot": {"std": std}, "max_raw_u": 1e-3, "sigmoid_arg": {"quantiles": {"p99": 0.1}, "max": 6.7},
             "units": {"frac_units_mean_lt_0.25": 0.0}}} for s in range(5)]
for host in S.HOSTS:
    d = T / "stageA" / host; d.mkdir(parents=True)
    for lr, s_, wd in itertools.product(Q.LRS, Q.SIGMAS, Q.WDS):
        v = random.random()
        (d / f"V_{Q.tag(lr,s_,wd)}.json").write_text(json.dumps({"job": {"lr": lr, "sigma": s_, "wd": wd}, "arms": {"V": {"metrics": {"final_average_accuracy": v}}}}))
        for b, sc in itertools.product(Q.BETAS, Q.SCALINGS):
            std = random.random() * 0.2
            (d / f"M_{Q.tag(lr,s_,wd,b,sc)}.json").write_text(json.dumps({"job": {"lr": lr, "sigma": s_, "wd": wd, "beta": b, "scaling": sc, "epochs": 10},
                "arms": {"M": {"metrics": {"final_average_accuracy": random.random()}, "upgd_history": hist(std)}}}))
    (d / "M_placeholder_wd0.001.json").write_text(json.dumps({"dropped_by_budget_rule": "wd"}))
S.main()
sel = json.loads((T / "stageB_configs.json").read_text())
assert all(c["wd"] == 0.0 or c["labels"] == ["d"] for h in sel for c in sel[h]), "wd 1e-3 leaked"
Rp.stage_a()
jobs = Q.stage_b_jobs()
print("stage B jobs", len(jobs))
# fake stage B outputs for one config
for j in jobs[:9]:
    arms = {a: {"metrics": {"final_average_accuracy": random.random()}, "upgd_history": hist(0.1)} for a in j["arms"]}
    Path(j["out"]).parent.mkdir(parents=True, exist_ok=True); Path(j["out"]).write_text(json.dumps({"job": j, "arms": arms}))
Rp.stage_b()
