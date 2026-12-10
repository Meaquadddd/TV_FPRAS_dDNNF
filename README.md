# CircuitTV

Code and benchmarks for the AAAI-27 paper
*An FPRAS for Total Variation Distance between Two Weightings of a d-DNNF*.

## Requirements

Python 3.11 or newer. The experiments use the standard library and the
supplied compiled circuits. Batch experiments require Bash (Linux or WSL);
brute-force enumeration also requires GNU `timeout`.

## Experiments

Run the following commands from the repository root:

```bash
bash run_experiments.sh test
bash run_experiments.sh rq1
bash run_experiments.sh rq2
bash run_experiments.sh ablation
bash run_experiments.sh bf
bash run_experiments.sh bn
bash run_experiments.sh rare-event
```

| Experiment | Runs |
| --- | ---: |
| RQ1: accuracy | 100 |
| RQ2: CircuitTV vs. naive MC | 100 (50 per method) |
| Epsilon ablation | 900 |
| Brute-force enumeration | 200 |
| Bayesian networks | 12 |
| Rare-event instances | 132 |

CircuitTV and naive MC use the same AA mean estimator with relative error
tolerance 0.25 and failure probability 1/3. The ablation varies epsilon from
0.10 to 0.50 in increments of 0.05. Graph-colouring estimates use seed 42;
the other seeds are specified in `benchmarks/jobs.csv`.

Every run has a 600-second external timeout, not an algorithmic sample cap.
Some naive MC runs are expected to time out. Batches continue after timeouts;
incomplete runs have no final estimate. The full BF and naive MC batches
can take substantial time.

## Benchmarks

```text
benchmarks/
    colouring/
        circuits/
        rq1/
        rq2/
    bn/
        insurance/
        win95pts/
    rare_event/
    jobs.csv
```

Both graph-colouring datasets contain five weight pairs for each path and
cycle with 20–29 vertices. They share the same 20 compiled circuits.
The perturbations are 10^-8 for RQ1 and 10^-5 for RQ2. The initial weight
grid is 0.05–0.95 for RQ1 and the RQ2 instances with 20–24 vertices,
and 0.10–0.90 for the remaining RQ2 instances. RQ2 compares the two
estimators only on the 50 instances with 20–24 vertices; BF uses all
100 instances in each dataset.

The rare-event dataset contains paths and cycles with 4–14 vertices.
The BN dataset contains the INSURANCE and WIN95PTS networks with
CPT rounding to six decimal places and row renormalization. For WIN95PTS,
rounding to four or six decimal places gives the same rounded weights.

Weight CSVs specify the two literal-weight functions. Each manifest maps
the weight files to their compiled circuits. The job list specifies the
BN and rare-event runs, including their reference TV distances.

## Individual runs

```bash
python3 fpras_aa.py benchmarks/colouring/rq1/path_20_w0.csv
python3 fpras_aa.py benchmarks/colouring/rq2/path_20_w0.csv --mode naive
python3 bf.py benchmarks/colouring/rq1/path_20_w0.csv --mode support
python3 run_bn_rare.py bn --case win95pts --mode circuittv --seed 7
```

Use `--eps`, `--delta` and `--seed` to change estimation parameters.
Use `--dry-run` with `run_bn_rare.py` to list jobs without sampling.

## Results

Experiments write to new subdirectories of `results/`, which is ignored
by Git. The BF command computes the reference distances for RQ1 and RQ2.
For an estimate and its reference distance d, the relative error is
`abs(estimate - d) / d`. Compare RQ2 runtime and sample counts on the
same input. Use completed runs for accuracy statistics.

AA runs write per-instance JSON records; BN and rare-event batches also
write a summary CSV. BF writes per-instance CSV records and a status CSV.
All timing fields are in seconds. CircuitTV's `fpras_total_time_sec`
excludes loading; add `load_time_sec` to include loading. Naive MC
already includes loading in preprocessing. `bf_total_time_sec` excludes
loading. Compilation time is excluded. Runtime and floating-point
estimates can differ across machines.

## Implementation

- `circuit.py`: d-DNNF loading and weighted model counting.
- `fpras.py`: coupling, importance sampling and fixed-sample estimator.
- `fpras_aa.py`: AA mean estimation used in the experiments.
- `naive_mc.py`: naive Monte Carlo baseline.
- `bf.py`: enumeration of the circuit's satisfying assignments.

To generate new graph-colouring benchmarks (optional):

```bash
python3 -m pip install -r requirements.txt
python3 generate_benchmarks.py
```

Install d4 separately and make it available on PATH, or specify its
executable with `--d4`. The generator creates new benchmarks;
use the supplied data to reproduce the paper's experiments.
