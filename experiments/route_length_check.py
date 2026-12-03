"""Longer routes with the same fleet: route-step limit ceil(n_c/n_v) + r for r = 1
(published), 2 and 3, with n_v = max(2, n_c // 2) unchanged. Held-out Solomon test
instances, seeds 0-2 (Supplementary Table S11). The "vars" field is filled in
afterwards by route_length_vars.py.

  python experiments/route_length_check.py --coarsen gnn --reads 200 --sweeps 200 --sizes 10 20 40 --tag base
  python experiments/route_length_check.py --coarsen gnn --reads 1000 --sweeps 1000 --sizes 10 20 --tag budget
  python experiments/route_length_check.py --coarsen none --reads 200 --sweeps 200 --sizes 10 20 40 --tag nocoarse
"""
import argparse
import json
import math
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

RADII = (1, 2, 3)


def task(t):
    import torch
    torch.set_num_threads(1)
    import src.solvers as sv
    import src.experiment as ex
    from gnn_ensemble import load_any
    from review_runner import load, make_class
    from src.coarsening import graph_from_instance
    from src.gnn_coarsening import GNNCoarsener
    from src.solvers import SolverConfig
    from src.utils import set_global_seed

    name, N, r, coarsen, reads, sweeps = t

    def k_max(num_customers, num_vehicles):
        avg = math.ceil(num_customers / num_vehicles) if num_vehicles else 0
        return min(avg + r, num_customers)

    sv._k_max_fqs = k_max
    inst = load(name, "solomon", "fixed").truncate(N)
    model = load_any(str(HERE.parent / "results" / "gnn_model_rl.pt"), device="cpu") if coarsen == "gnn" else None
    out = []
    for seed in (0, 1, 2):
        g, d = graph_from_instance(inst)
        if coarsen == "gnn":
            co = make_class(GNNCoarsener, "stored", "rank")(g, P=0.5, radiusCoeff=0.5, depot_id=d,
                                                           model=model, device="cpu")
            graph, _ = co.coarsen()
            depot = co.depot_id
        else:
            co, graph, depot = None, g, d
        set_global_seed(seed)
        routes, m, _ = ex.solve_on_graph(graph, depot, inst.capacity, "FQS",
                                         SolverConfig("sa", reads, sweeps, seed=seed),
                                         penalty_mode="adaptive", coarsener=co)
        out.append(dict(instance=name, N=N, r=r, seed=seed, coarsen=coarsen, reads=reads,
                        sweeps=sweeps, final_feasible=bool(m["is_feasible"]),
                        pre_feasible=bool(m["pre_feasible"]),
                        vehicles=int(m.get("num_vehicles", -1)),
                        distance=float(m["total_distance"]), vars=int(m["num_qubo_vars"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarsen", default="gnn", choices=["gnn", "none"])
    ap.add_argument("--reads", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=200)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from src.datasets import train_test_split_instances
    ts = [(n, N, r, a.coarsen, a.reads, a.sweeps) for r in RADII for N in sorted(a.sizes, reverse=True)
          for n in train_test_split_instances()[1]]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [x for rs in pool.map(task, ts) for x in rs]
    (HERE / "results" / f"route_length_{a.tag}.json").write_text(json.dumps(rows))
    import pandas as pd
    d = pd.DataFrame(rows)
    agg = dict(final=("final_feasible", "mean"), pre=("pre_feasible", "mean"),
               veh=("vehicles", "mean"), dist=("distance", "mean"), vars=("vars", "mean"))
    print(f"== {a.tag}: coarsen={a.coarsen} reads={a.reads} sweeps={a.sweeps}")
    print(d.groupby(["N", "r"]).agg(**agg).round(3))
    print(d.groupby("r").agg(**agg).round(3))
    # paired distance on runs feasible for every r
    piv = d[d.final_feasible].pivot_table(index=["instance", "N", "seed"], columns="r", values="distance")
    piv = piv.dropna()
    if len(piv):
        print(f"distance on {len(piv)} runs feasible for all r:", piv.mean().round(1).to_dict())


if __name__ == "__main__":
    main()
