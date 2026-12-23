"""Create and run local calibration projects."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from . import AdaptiveCalibrationSession, ParameterSpec
from .cost import check_cost, cost_settings
from .measured_return import rank_measured


def numeric_map(values, label):
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{label} must be a nonempty JSON object")
    for name, value in values.items():
        if not name or type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{label} field {name!r} must have a name and finite numeric value")
    return values


def read_problem(path):
    problem = json.loads(path.read_text())
    if not isinstance(problem, dict):
        raise ValueError("problem must be a JSON object")
    bounds = problem["parameters"]
    if not isinstance(bounds, list):
        raise ValueError("parameters must be a list")
    parameters = []
    for item in bounds:
        spec = ParameterSpec(**item)
        if not isinstance(spec.name, str):
            raise ValueError("parameter name must be a string")
        numeric_map({"lower": spec.lower, "upper": spec.upper}, spec.name)
        parameters.append(spec)
    if len({spec.name for spec in parameters}) != len(parameters):
        raise ValueError("parameter names must be unique")

    session = AdaptiveCalibrationSession(parameters, numeric_map(problem["target"], "target"))
    command = problem["simulator"]
    if not isinstance(command, list) or not command or not all(isinstance(arg, str) and arg for arg in command):
        raise ValueError("simulator must be a nonempty list of command arguments")
    if "initial_data" in problem and "initial_samples" in problem:
        raise ValueError("choose initial_data or initial_samples")
    counts = {"adaptive_steps": 0, "candidate_pool_size": 1}
    if "initial_data" not in problem:
        counts["initial_samples"] = 1
    for key, minimum in counts.items():
        if type(problem[key]) is not int or problem[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(problem["seed"]) is not int:
        raise ValueError("seed must be an integer")
    return problem, session


def proposals(session, problem, output, imported, config):
    initial = problem.get("initial_samples", 0)
    pool = problem["candidate_pool_size"]
    seed = problem["seed"]
    if imported:
        for row in imported:
            yield {"kind": "imported", **row}
    else:
        yield from session.recommend(initial, candidate_pool_size=max(pool, initial), seed=seed)
    if config is not None:
        from .flow_search import flow_rounds
        yield from flow_rounds(session, problem, output, config)
        return
    for step in range(problem["adaptive_steps"]):
        yield from session.recommend(1, candidate_pool_size=pool, seed=seed + step + 1)


def return_weight(problem, cost):
    mode = problem.get("return_mode", "default")
    if mode not in ("default", "measured"):
        raise ValueError("return_mode must be default or measured")
    if mode == "default":
        if "beta_final" in problem:
            raise ValueError("beta_final requires return_mode measured")
        return None
    weight = problem.get("beta_final", cost["beta"] if cost else 0)
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("beta_final must be finite and nonnegative")
    if weight and not cost:
        raise ValueError("positive beta_final requires an explicit cost metric and beta")
    return weight


def measured_choice(output, cost, weight):
    """Re-select an in-budget evaluation from a completed local run."""
    records = []
    with (output / "evaluations.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "final_recommendation":
                continue
            metric = row["metrics"][cost["metric"]] if cost else 1
            records.append(dict(error=row["loss"], cost=metric, evaluation=row["evaluation"], row=row))
    winner, *_ = rank_measured(records, weight, "cost", 0, None)
    if not winner:
        raise ValueError("no eligible measured evaluation")
    return winner["row"]


def run(problem_path, output):
    problem, session = read_problem(problem_path)
    command = [sys.executable if arg == "{python}" else arg for arg in problem["simulator"]]
    cost = cost_settings(problem, session)
    weight = return_weight(problem, cost)
    explicit_cost = cost
    auto_cost = (problem.get("method") == "neural_spline_flow" and "cost" not in problem
                 and "cost" not in session.target_profile
                 and all(p.name != "cost" for p in session.parameters))
    columns = list(session.target_profile)
    if cost:
        columns.append(cost["metric"])
    imported = []
    if "initial_data" in problem:
        from .io import load_observations
        source = problem_path.parent / problem["initial_data"]
        if auto_cost and source.suffix.lower() == ".csv":
            with source.open(newline="") as stream:
                if "cost" in next(csv.reader(stream), []):
                    columns.append("cost")
        imported = load_observations(source,
                                     [p.name for p in session.parameters], columns)
        if not imported:
            raise ValueError("initial_data contains no observations")
        for row in imported:
            numeric_map(row["parameters"], "imported parameters")
            numeric_map(row["metrics"], "imported metrics")
            check_cost(row["metrics"], cost)
    method = problem.get("method", "nearest_neighbor")
    config = None
    if method == "neural_spline_flow":
        try:
            from .flow_search import settings
        except ModuleNotFoundError as exc:
            raise ValueError("flow tuning requires the [tuning] installation extra") from exc
        config = settings(problem, len(imported) or problem.get("initial_samples", 0))
    elif method != "nearest_neighbor" or "tuning" in problem:
        raise ValueError("select method neural_spline_flow to use tuning")
    output.mkdir(parents=True, exist_ok=False)
    (output / "problem.json").write_text(json.dumps(problem, indent=2) + "\n")
    # Keep the archived problem file as supplied. The first response establishes
    # whether this flow run carries a scalar cost.
    runtime = dict(problem, cost=cost)
    best = None
    with (output / "evaluations.jsonl").open("w") as history:
        for index, point in enumerate(proposals(session, runtime, output, imported, config), start=1):
            theta = point["parameters"]
            try:
                if point["kind"] == "imported":
                    metrics = point["metrics"]
                else:
                    completed = subprocess.run(
                        command, cwd=problem_path.resolve().parent, input=json.dumps(theta),
                        stdout=subprocess.PIPE, text=True, check=True,
                    )
                    metrics = numeric_map(json.loads(completed.stdout), "simulator metrics")
                if auto_cost and "cost" in metrics and cost is None:
                    if index != 1:
                        raise ValueError("supply cost from the first evaluation, including imported runs")
                    cost = {"metric": "cost", "beta": 0.1, "scale": "range"}
                    runtime["cost"] = cost
                check_cost(metrics, cost)
                session.add_observation(theta, metrics)
                loss = session.losses()[-1]
                row = dict(point, evaluation=index, metrics=metrics, loss=loss)
                history.write(json.dumps(row, allow_nan=False) + "\n")
                history.flush()
            except (ValueError, OverflowError, OSError, subprocess.SubprocessError) as exc:
                raise ValueError(f"evaluation {index} failed for {theta}: {exc}") from exc
            if best is None or loss < best["loss"]:
                best = row
    result = {"evaluations": len(session.observations), "best_observed": best}
    if weight is not None:
        result["beta_final"] = weight
        result["returned_simulation"] = measured_choice(output, explicit_cost, weight)
    elif config is not None:
        result["final_recommendation"] = row
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init", help="create an editable example project")
    init.add_argument("directory", type=Path)
    execute = commands.add_parser("run", help="evaluate a calibration problem locally")
    execute.add_argument("problem", type=Path)
    execute.add_argument("--output", type=Path, required=True, help="new run directory")
    reselect = commands.add_parser("reselect", help="select from saved initial and adaptive evaluations")
    reselect.add_argument("output", type=Path)
    reselect.add_argument("--beta-final", type=float, required=True)
    reproduce = commands.add_parser("reproduce-sage", help="reselect and score the manuscript SAGE models")
    reproduce.add_argument("directory", nargs="?", type=Path, default=None,
                        help="optional legacy study directory in v0.6.0 format")
    hydro = commands.add_parser("reproduce-hydro", help="select measured Sedov and cylinder simulations")
    for command in (reproduce, hydro):
        command.add_argument("--beta-final", type=float, help="override the measured return weight")
    proposal = commands.add_parser("propose-sage", help="train and rank the first SMF50 fixed-baryon proposal pool")
    proposal.add_argument("--output", required=True, type=Path, help="new directory")
    proposal.add_argument("--smoke", action="store_true", help="one epoch and 64 draws")
    args = parser.parse_args()
    try:
        if args.action == "init":
            args.directory.mkdir(parents=True, exist_ok=False)
            for name in ("problem.json", "simulate.py"):
                shutil.copyfile(Path(__file__).with_name("starter") / name, args.directory / name)
            print(f"Created {args.directory / 'problem.json'}")
        elif args.action == "reselect":
            problem, session = read_problem(args.output / "problem.json")
            cost = cost_settings(problem, session)
            problem.update(return_mode="measured", beta_final=args.beta_final)
            weight = return_weight(problem, cost)
            print(json.dumps(measured_choice(args.output, cost, weight), indent=2, allow_nan=False))
        elif args.action == "propose-sage":
            from .paper_sage.propose import propose
            propose(args.output, args.smoke)
        elif args.action == "reproduce-hydro":
            from .measurements import reproduce_hydro
            print(json.dumps(list(reproduce_hydro(args.beta_final)), indent=2, allow_nan=False))
        elif args.action == "reproduce-sage" and args.directory is None:
            from .measurements import reproduce_sage
            print(json.dumps(list(reproduce_sage(args.beta_final or 0)), indent=2, allow_nan=False))
        elif args.action == "reproduce-sage":
            if args.beta_final is not None:
                raise ValueError("legacy study directories lack measured costs")
            from .sage import replay
            print(json.dumps(list(replay(args.directory)), indent=2, allow_nan=False))
        else:
            result = run(args.problem, args.output)
            print(f"Completed {result['evaluations']} evaluations. Results in {args.output}")
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"autocalibration: {exc}\n")


if __name__ == "__main__":
    main()
