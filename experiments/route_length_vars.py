"""Exact QUBO variable counts for route_length_check.py (step limit ceil(n_c/n_v) + r).

Rebuilds each (coarse) problem of a route_length_check.py run and writes the number
of QUBO variables for its step limit into the result file.

  python experiments/route_length_vars.py base nocoarse budget
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))


def count(problem, r):
    nc = len(problem.dests)
    nv = len(problem.capacities)
    k = min((math.ceil(nc / nv) if nv else 0) + r, nc)
    total = sum(problem.weights.get(j, 0) for j in problem.dests)
    slack = 0
    for cap in problem.capacities:
        if cap <= 0 or total <= cap:        # adaptive penalties drop non-binding capacity
            continue
        slack += math.floor(math.log2(max(1.0, min(cap, total)))) + 1
    return nv * nc * k + slack


def main(tags):
    from gnn_ensemble import load_any
    from review_runner import load, make_class
    from src.coarsening import graph_from_instance
    from src.gnn_coarsening import GNNCoarsener
    from src.qubo import vrp_problem_from_graph
    model = load_any(str(HERE.parent / "results" / "gnn_model_rl.pt"), device="cpu")
    cache = {}
    for tag in tags:
        f = HERE / "results" / f"route_length_{tag}.json"
        if not f.exists():
            print("missing", f.name)
            continue
        rows = json.loads(f.read_text())
        for x in rows:
            key = (x["instance"], x["N"], x["coarsen"])
            if key not in cache:
                inst = load(x["instance"], "solomon", "fixed").truncate(x["N"])
                g, d = graph_from_instance(inst)
                if x["coarsen"] == "gnn":
                    co = make_class(GNNCoarsener, "stored", "rank")(g, P=0.5, radiusCoeff=0.5,
                                                                   depot_id=d, model=model, device="cpu")
                    g, _ = co.coarsen()
                    d = co.depot_id
                cache[key] = vrp_problem_from_graph(g, d, inst.capacity)[0]
            x["vars"] = count(cache[key], x["r"])
        f.write_text(json.dumps(rows))
        import pandas as pd
        dd = pd.DataFrame(rows)
        print(f"== {tag}")
        print(dd.groupby(["N", "r"]).vars.mean().round(0).unstack())


if __name__ == "__main__":
    main(sys.argv[1:])
