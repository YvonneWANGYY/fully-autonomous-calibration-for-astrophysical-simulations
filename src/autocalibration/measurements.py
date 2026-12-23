"""Rescore the measured simulations in the December manuscript."""

import csv
import math
from collections import defaultdict
from pathlib import Path

from .measured_return import rank_measured
from .sage import ObservableLoss, read_json

DATA = Path(__file__).with_name("measurements")


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def select(records, weight, count):
    if sorted(r["evaluation"] for r in records) != list(range(1, count + 1)):
        raise ValueError(f"expected {count} distinct consecutive evaluations")
    eligible = [r for r in records if r["error"] is not None]
    winner, *_ = rank_measured(eligible, weight, "cost", 0, None)
    if winner is None:
        raise ValueError("no eligible measured simulation")
    return winner


def reproduce_sage(beta_final=0):
    study = DATA.parent / "paper_sage"
    target = read_json(study / "comparison_target.json")
    five = ObservableLoss(target, read_json(study / "study.json")["five_families"])
    eight = ObservableLoss(target)
    manual = read_json(study / "display_metrics.json")["Fiducial model"]
    yield dict(model="Published manual calibration", run_id="fiducial",
               L5=five(manual), L8=eight(manual))

    profiles = defaultdict(dict)
    for row in rows("sage_observable_vectors.csv"):
        key = row["campaign"], row["evaluation"], row["run_id"]
        profile = profiles[key]
        if row["metric_id"] in profile:
            raise ValueError(f"duplicate bin in {key}")
        profile[row["metric_id"]] = float(row["model"]) if row["model"] else None

    histories = defaultdict(list)
    controls = defaultdict(list)
    for row in rows("sage_search_and_LH_trajectories.csv"):
        campaign = row["campaign"]
        if row["method"] != "active":
            if row["error"]:
                controls[campaign].append(float(row["error"]))
            continue
        metrics = profiles[campaign, row["evaluation"], row["run_id"]]
        if len(metrics) != len(target["target_observational_metrics"]):
            raise ValueError(f"incomplete bin ledger for {row['run_id']}")
        losses = {"L5": five(metrics), "L8": eight(metrics)}
        histories[campaign].append(dict(
            run_id=row["run_id"], evaluation=int(row["evaluation"]),
            cost=float(row["runtime_seconds"]),
            **{k: v if math.isfinite(v) else None for k, v in losses.items()}))

    for case in rows("sage_seed_repeat_summary.csv"):
        campaign, score = case["campaign"], case["score"]
        records = histories[campaign]
        for record in records:
            record["error"] = record[score]
        winner = select(records, beta_final, 50)
        best_lh = min(controls[campaign])
        yield dict(winner, model=case["configuration"], campaign=campaign,
                   score=score, beta_final=beta_final, best_LH=best_lh,
                   reduction_vs_best_LH_percent=100 * (1 - winner["error"] / best_lh))


def reproduce_hydro(beta_final=None):
    histories = defaultdict(list)
    for row in rows("hydro.csv"):
        key = row["case"], float(row["beta"])
        histories[key].append(dict(evaluation=int(row["evaluation"]), run_id=row["run_id"],
                                   error=float(row["error"]), cost=int(row["cost"])))
    for case in ("sedov", "rotcyl"):
        baseline = select(histories[case, 0], 0, 25)
        for beta in (0, 0.1, 1):
            weight = beta if beta_final is None else beta_final
            winner = select(histories[case, beta], weight, 25)
            yield dict(winner, case=case, beta=beta, beta_final=weight,
                       reduction_vs_unpenalized_percent=100 * (1 - winner["cost"] / baseline["cost"]),
                       error_ratio=winner["error"] / baseline["error"])
