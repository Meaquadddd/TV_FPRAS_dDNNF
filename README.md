# CircuitTV

Code and benchmarks for the AAAI-27 paper
*An FPRAS for Total Variation Distance between Two Weightings of a d-DNNF*.

## Requirements

Python 3.11+, Bash, and GNU `timeout` (for brute-force enumeration).
The supplied experiments require no third-party Python packages.

## Experiments

```bash
bash run_experiments.sh test
bash run_experiments.sh rq1
bash run_experiments.sh rq2
bash run_experiments.sh ablation
bash run_experiments.sh bf
bash run_experiments.sh bn
bash run_experiments.sh rare-event
```

The scripts use the inputs in `benchmarks/` and write results to `results/`.
Each experiment has a 600-second per-run timeout. Use `bf` to compute
reference TV distances for RQ1 and RQ2.

The colouring inputs use the weight grid 0.05–0.95, except for the RQ2
instances with 25–29 vertices, which use 0.10–0.90.

To run a single instance:

```bash
python3 fpras_aa.py benchmarks/colouring/rq1/path_20_w0.csv
```

## Generate new benchmarks (optional)

Install d4 and make it available on PATH, then run:

```bash
python3 -m pip install -r requirements.txt
python3 generate_benchmarks.py
```
