import argparse
import asyncio

from .experiment import load_config, run_grid


def main():
    parser = argparse.ArgumentParser(prog="evomech")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run every episode in a config grid")
    run.add_argument("config")
    run.add_argument("--out", help="output folder (default: output in the config)")
    run.add_argument("--populations", help="comma list of populations to run (default: all)")
    args = parser.parse_args()

    if args.command == "run":
        cfg = load_config(args.config)
        if args.populations:
            cfg["populations"] = {p: cfg["populations"][p] for p in args.populations.split(",")}
        out = args.out or cfg.get("output", "results/scratch")
        df = asyncio.run(run_grid(cfg, out))
        cols = [c for c in ("cooperation", "welfare", "fairness", "exploitability") if c in df]
        print(df.groupby(["game", "mechanism", "population"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
