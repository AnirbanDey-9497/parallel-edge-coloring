#!/usr/bin/env python3
"""Thread-sweep benchmark driver.

Runs ./build/ecolor for every (graph, algorithm, thread count) and appends to
results/results.csv (+ rounds.csv, hist.csv). Sequential baselines run once at
1 thread. Each run is its own process with its own timeout, so one slow
algorithm (e.g. Boost on a hub graph) cannot take the others down.

  python3 scripts/bench.py --graphs data/*.bin -g tet:100,100,100 \\
      --threads 1 2 4 8 16 32 64 128 --reps 3 --perf

  # CFD application benchmark (time per solver step vs coloring):
  python3 scripts/bench.py -g tet:120,120,120 --flux --threads 1 16 128
"""
import argparse
import os
import subprocess
import sys

SEQ = "seq-mg,seq-mg-rand,seq-greedy,boost-mg"
PAR = ("greedy,greedy-jp,greedy-jp-id,par-rand,par-rand-fg,par-rand-fg-loc,par-det-fg,"
       "hybrid-rand,hybrid-rand-fg,hybrid-rand-fg-loc,hybrid-det-fg")

ap = argparse.ArgumentParser()
ap.add_argument("--graphs", nargs="*", default=[], help="graph files (.txt/.mtx/.tet/.bin)")
ap.add_argument("-g", "--gen", nargs="*", default=[], help="generator specs, e.g. tet:60,60,60")
ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128])
ap.add_argument("--seq-algos", default=SEQ)
ap.add_argument("--algos", default=PAR)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--perf", action="store_true", help="record hardware counters")
ap.add_argument("--flux", action="store_true", help="run flux_bench instead of ecolor")
ap.add_argument("--flux-colorings", default="greedy,seq-greedy,greedy-jp-id,seq-mg,hybrid-rand-fg")
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--outdir", default="results")
ap.add_argument("--bindir", default="./build")
ap.add_argument("--timeout", type=int, default=3600, help="seconds per run")
ap.add_argument("--seq-timeout", type=int, default=1800, help="seconds per sequential run")
ap.add_argument("--numactl", action="store_true",
                help="run under 'numactl --interleave=all' (spread memory over both sockets)")
ap.add_argument("--extra", default="", help="extra ecolor arguments, e.g. '--prefix 1000000'")
ap.add_argument("--tag", default="", help="suffix added to algorithm names in the CSV (via --tag)")
ap.add_argument("--boost-timeout", type=int, default=600,
                help="seconds for boost-mg (very slow on high-degree graphs)")
args = ap.parse_args()

os.makedirs(args.outdir, exist_ok=True)
inputs = [("-i", g) for g in args.graphs] + [("-g", g) for g in args.gen]
if not inputs:
    sys.exit("no graphs given")


def run(cmd, threads, timeout):
    env = dict(os.environ, PARLAY_NUM_THREADS=str(threads))
    if args.numactl:
        cmd = ["numactl", "--interleave=all"] + cmd
    print(f"[{threads:>3} threads] {' '.join(cmd)}", flush=True)
    try:
        r = subprocess.run(cmd, env=env, timeout=timeout)
        if r.returncode != 0:
            print(f"  !! exit code {r.returncode} (invalid coloring or unknown algorithm?)", flush=True)
    except subprocess.TimeoutExpired:
        print(f"  !! timeout after {timeout}s", flush=True)


o = args.outdir
for flag, g in inputs:
    if args.flux:
        for t in args.threads:
            run([f"{args.bindir}/flux_bench", flag, g, "-c", args.flux_colorings,
                 "--steps", str(args.steps), "--csv", f"{o}/flux.csv"], t, args.timeout)
        continue
    common = ["-r", str(args.reps), "--csv", f"{o}/results.csv", "--rounds", f"{o}/rounds.csv",
              "--hist", f"{o}/hist.csv"] + (["--perf"] if args.perf else []) \
        + args.extra.split() + (["--tag", args.tag] if args.tag else [])
    for a in filter(None, args.seq_algos.split(",")):
        to = args.boost_timeout if a == "boost-mg" else args.seq_timeout
        run([f"{args.bindir}/ecolor", flag, g, "-a", a] + common, 1, to)
    for t in args.threads:
        for a in filter(None, args.algos.split(",")):
            run([f"{args.bindir}/ecolor", flag, g, "-a", a] + common, t, args.timeout)
