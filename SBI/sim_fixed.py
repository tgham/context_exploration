"""
sim_fixed.py

Simulate BAMCP with *fixed* parameter values on the expt-3 trial sequences faced by
each participant, and save a long-format CSV with the same schema as the PPC output
of tesbi_e2e.py (ppc.csv), plus one column per model parameter and a `param_set` index.

Mirrors tesbi_e2e.worker_ppc, so the simulator, env loading and column names are
identical to the PPC's (the simulated choice is `sim_chose_orthogonal`; `draw` is the
repetition index).

--t1_split additionally runs n_reps more simulations for each forced first-trial case:
the first choice of every city is forced to BAMCP's preferred path ('optimal', argmax Q)
or its non-preferred path ('suboptimal', argmin Q); later trials are chosen freely.
The `t1_choice` column ('free' / 'optimal' / 'suboptimal') labels the runs. On forced
trials, p_choice_*, Q_* and p_chose_orthogonal still give BAMCP's own (unforced)
preferences, while sim_chose_orthogonal and the later trials reflect the forced choice.

Any param not given with --set takes its value from FIXED_DEFAULTS / FIXED_PARAMS in
tesbi_e2e.py. Comma-separated values sweep that param; several swept params are
crossed (cartesian product).

================================================================================
USAGE EXAMPLES
================================================================================
--- LOCAL SMOKE TEST ---
    python SBI/sim_fixed.py --pids <pid1> <pid2> --set horizon=0,3 --n_samples 50 --n_reps 2 --out_name smoke
    python SBI/sim_fixed.py --pids <pid1> --n_samples 50 --t1_split --out_name smoke_split

--- HPC ---
    python SBI/hpc/sim_fixed.py --set horizon=0,1,2,3 --n_samples 20000 --n_reps 5
    python SBI/hpc/sim_fixed.py --set aligned_weight=1.5 orthogonal_weight=0.5 lapse=0.1 --n_samples 20000
    python SBI/hpc/sim_fixed.py --set horizon=0,3 --n_samples 20000 --n_reps 5 --t1_split
================================================================================
"""
import sys
import json
import random
import argparse
import itertools
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

## tesbi_e2e sits in the same directory (SBI/ locally, SBI/hpc/ on the cluster)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tesbi_e2e as te

### model params, in the order they are written as columns
PARAM_COLUMNS = list(te.FIXED_DEFAULTS) + ["n_samples", "exploration_constant", "discount_factor"]
SETTABLE = set(te.FIXED_DEFAULTS) | {"exploration_constant", "discount_factor"}
INT_PARAMS = set(te.DISCRETE_PARAMS)

OUT_ROOT = te.PROJECT_ROOT / "SBI/outputs/fixed_sims"

T1_CASES = ["free", "optimal", "suboptimal"]


def worker_fixed(pid, env_id, params, seed, draw=0, t1_choice="free"):
    """As tesbi_e2e.worker_ppc, but can force the first choice of each city
    (t1_choice = 'optimal' / 'suboptimal'; see run_grid's force_first_choice)."""
    if seed is not None:
        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)

    envs = te.load_env_objects(env_id)

    bamcp = te.make_agent(params)
    bamcp.force_first_choice = None if t1_choice == "free" else t1_choice
    sim_out = bamcp.run(
        te.HYPERPARAMS, agent_name="BAMCP", df_trials=None,
        envs=envs, yoked=False, progress=False,
    )

    df = pd.DataFrame(dict(sim_out))
    ## avoid colliding with the human `chose_orthogonal` when merged with the participant df
    df = df.rename(columns={"chose_orthogonal": "sim_chose_orthogonal"})
    df["pid"] = pid
    df["draw"] = draw
    df["t1_choice"] = t1_choice
    return df


def _cast(name: str, value: str):
    v = float(value)
    if name in INT_PARAMS:
        if v != int(v):
            raise ValueError(f"--set {name} must be an integer, got {value}.")
        return int(v)
    return v


def _parse_set(items: List[str]) -> Dict[str, list]:
    """Parse --set NAME=V[,V...] into {name: [values]}."""
    out = {}
    for item in items:
        name, sep, values = item.partition("=")
        name = name.strip()
        if not sep or not values:
            raise ValueError(f"--set expects NAME=V[,V...], got {item!r}.")
        if name not in SETTABLE:
            raise ValueError(f"Unknown --set param {name!r}; choose from {sorted(SETTABLE)}.")
        out[name] = [_cast(name, v) for v in values.split(",") if v.strip()]
    return out


def build_param_sets(sweep: Dict[str, list], n_samples: int) -> List[Dict]:
    """Full param dicts: defaults, updated with each combination of the swept values."""
    base = {**te.FIXED_DEFAULTS, **te.FIXED_PARAMS, "n_samples": int(n_samples)}
    base["horizon"] = int(base["horizon"])
    names = list(sweep)
    sets = []
    for combo in itertools.product(*(sweep[n] for n in names)):
        params = dict(base)
        params.update(dict(zip(names, combo)))
        sets.append(params)
    return sets


def _default_out_name(sweep: Dict[str, list], n_samples: int) -> str:
    parts = [f"{k}-{','.join(str(v) for v in vs)}" for k, vs in sweep.items()]
    return "_".join(parts + [f"ns{n_samples}"])


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Simulate BAMCP at fixed params on participants' sequences")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=V[,V...]",
                        help=f"Param values; comma-separated values are swept (crossed with other sweeps). "
                             f"Settable: {sorted(SETTABLE)}. Unset params use FIXED_DEFAULTS/FIXED_PARAMS.")
    parser.add_argument("--n_samples", type=int, default=te.FIXED_PARAMS["n_samples"],
                        help="BAMCP MCTS samples per decision")
    parser.add_argument("--n_reps", type=int, default=1,
                        help="Independent simulated runs per pid per param set (stored in `draw`)")
    parser.add_argument("--pids", nargs="+", default=None, help="Optional subset of pids (e.g. for smoke tests)")
    parser.add_argument("--out_name", type=str, default=None,
                        help="Output subdir under SBI/outputs/fixed_sims/ (default: built from --set)")
    parser.add_argument("--t1_split", action="store_true",
                        help="Also run n_reps sims with the first choice of each city forced to BAMCP's "
                             "preferred ('optimal') and non-preferred ('suboptimal') path")
    parser.add_argument("--seed", type=int, default=4242)
    args = parser.parse_args()

    sweep = _parse_set(args.set)
    param_sets = build_param_sets(sweep, args.n_samples)

    ### participants and their env ids
    df_all = pd.read_csv(str(te.PARTICIPANT_DATA_CSV), low_memory=False)
    pids = sorted(df_all["pid"].unique())
    if args.pids:
        missing = sorted(set(args.pids) - set(pids))
        if missing:
            raise ValueError(f"--pids not found in {te.PARTICIPANT_DATA_CSV}: {missing}")
        pids = [p for p in pids if p in set(args.pids)]
    id_mapping = te._load_id_mapping()
    pid_envs = []
    for pid in pids:
        if pid not in id_mapping:
            print(f"   [skip] {pid}: not in id_mapping"); continue
        pid_envs.append((pid, te._env_id_for_pid(id_mapping, pid)))

    ### tasks: param set x pid x t1 case x rep, each with its own seed
    t1_cases = T1_CASES if args.t1_split else ["free"]
    tasks = []
    for s, params in enumerate(param_sets):
        for pid, env_id in pid_envs:
            for t1 in t1_cases:
                for r in range(args.n_reps):
                    tasks.append((s, pid, env_id, params, args.seed + len(tasks), r, t1))

    print(f"\n [Fixed sims] {len(param_sets)} param set(s) x {len(pid_envs)} pids x {len(t1_cases)} t1 case(s) "
          f"{t1_cases} x {args.n_reps} rep(s) = {len(tasks)} runs ({te.N_JOBS} workers)")
    for s, params in enumerate(param_sets):
        print(f"   set {s}: " + ", ".join(f"{k}={params[k]}" for k in PARAM_COLUMNS))

    results = Parallel(n_jobs=te.N_JOBS, verbose=1)(
        delayed(worker_fixed)(pid, env_id, params, seed, rep, t1)
        for (_, pid, env_id, params, seed, rep, t1) in tasks
    )

    for df, (s, _, _, params, _, _, _) in zip(results, tasks):
        df["param_set"] = s
        for k in PARAM_COLUMNS:
            df[k] = params[k]

    df_out = pd.concat(results, ignore_index=True)

    out_dir = OUT_ROOT / (args.out_name or _default_out_name(sweep, args.n_samples))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sims.csv"
    df_out.to_csv(out_path, index=False)
    with open(out_dir / "config.json", "w") as f:
        json.dump({"args": vars(args), "hyperparams": te.HYPERPARAMS,
                   "param_sets": param_sets, "n_pids": len(pid_envs)}, f, indent=2)
    print(f"  [Fixed sims] Saved {len(df_out)} rows to {out_path}")


if __name__ == "__main__":
    main()
