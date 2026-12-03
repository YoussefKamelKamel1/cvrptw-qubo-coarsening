"""Effect of the fixed vehicle cost F on the number of routes, cost and feasibility.

F is scaled by 0, 1 (published) and 10 in the adaptive calibration; GNN coarsening
(released model), held-out Solomon test instances, N in {10, 20, 40}, seeds 0-2 (Supplementary Note 2).

  python experiments/vehicle_cost_check.py
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

MULTS = (0.0, 1.0, 10.0)


def task(t):
    import dataclasses
    import torch
    torch.set_num_threads(1)
    import src.experiment as ex
    from src import qubo
    from gnn_ensemble import load_any
    from review_runner import load, make_class, _repair_on_original
    from src.coarsening import graph_from_instance
    from src.gnn_coarsening import GNNCoarsener
    from src.solvers import SolverConfig
    from src.utils import set_global_seed

    name, N, mult = t
    orig = qubo.adaptive_penalties

    def patched(problem, cal=None):
        pw = orig(problem, cal)
        return dataclasses.replace(pw, vehicle_start_cost=pw.vehicle_start_cost * mult)

    ex.adaptive_penalties = patched
    model = load_any(str(HERE.parent / "results" / "gnn_model_rl.pt"), device="cpu")
    inst = load(name, "solomon", "fixed").truncate(N)
    out = []
    for seed in (0, 1, 2):
        g, d = graph_from_instance(inst)
        co = make_class(GNNCoarsener, "stored", "rank")(g, P=0.5, radiusCoeff=0.5, depot_id=d,
                                                       model=model, device="cpu")
        coarse, _ = co.coarsen()
        set_global_seed(seed)
        routes, m, _ = ex.solve_on_graph(coarse, co.depot_id, inst.capacity, "FQS",
                                         SolverConfig("sa", 200, 200, seed=seed),
                                         penalty_mode="adaptive", coarsener=co)
        out.append(dict(instance=name, N=N, mult=mult, seed=seed,
                        final_feasible=bool(m["is_feasible"]), pre_feasible=bool(m["pre_feasible"]),
                        vehicles=int(m.get("num_vehicles", -1)),
                        distance=float(m["total_distance"]),
                        ortools=float(m.get("ortools_cost") or float("nan"))))
    return out


if __name__ == "__main__":
    from src.datasets import train_test_split_instances
    ts = [(n, N, k) for k in MULTS for N in (40, 20, 10) for n in train_test_split_instances()[1]]
    with get_context("spawn").Pool(4) as pool:
        rows = [r for rs in pool.map(task, ts) for r in rs]
    (HERE / "results" / "vehicle_cost_check.json").write_text(json.dumps(rows))
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby(["N", "mult"]).agg(final=("final_feasible", "mean"), pre=("pre_feasible", "mean"),
                                       veh=("vehicles", "mean"), dist=("distance", "mean")).round(3))
