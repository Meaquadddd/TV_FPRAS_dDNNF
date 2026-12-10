#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python3}"
rq1=benchmarks/colouring/rq1
rq2=benchmarks/colouring/rq2
status=0
shopt -s nullglob

aa_batch() {
  local mode="$1" dataset="$2" eps="$3"
  shift 3
  if (( $# == 0 )); then
    echo "No instances found for $dataset" >&2
    return 1
  fi
  mkdir -p results
  local out
  out="$(mktemp -d "results/${dataset}_${mode}_eps${eps}_XXXXXX")"
  for instance in "$@"; do
    name="$(basename "$instance" .csv)"
    "$PYTHON" -B fpras_aa.py "$instance" --mode "$mode" --eps "$eps" \
      --delta 0.3333333333333333 --seed 42 --output "$out/$name.json" || status=1
  done
  echo "Results: $out"
}

case "${1:-help}" in
  test)
    "$PYTHON" -B test_circuittv.py
    ;;
  rq1)
    aa_batch circuittv rq1 0.25 "$rq1"/*_w*.csv
    ;;
  rq2)
    for mode in circuittv naive; do
      aa_batch "$mode" rq2 0.25 "$rq2"/{path,cycle}_2[0-4]_w*.csv
    done
    ;;
  ablation)
    for eps in 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50; do
      aa_batch circuittv rq1 "$eps" "$rq1"/*_w*.csv
    done
    ;;
  bf)
    command -v timeout >/dev/null || { echo "GNU timeout is required for BF." >&2; exit 1; }
    mkdir -p results
    out="$(mktemp -d results/bf_XXXXXX)"
    printf "dataset,instance,status\n" > "$out/status.csv"
    for dataset in "$rq1" "$rq2"; do
      label="$(basename "$dataset")"
      mkdir -p "$out/$label"
      for instance in "$dataset"/*_w*.csv; do
        name="$(basename "$instance")"
        result=completed
        if timeout 600 "$PYTHON" -B bf.py "$instance" --mode support > "$out/$label/$name"; then
          :
        else
          rc=$?
          result=error
          if [[ "$rc" == 124 ]]; then result=timeout; fi
          status=1
        fi
        printf "%s,%s,%s\n" "$label" "$name" "$result" >> "$out/status.csv"
        echo "$label/$name: $result"
      done
    done
    echo "Results: $out"
    ;;
  bn|rare-event)
    "$PYTHON" -B run_bn_rare.py "$1" || status=1
    ;;
  help|-h|--help)
    echo "Usage: bash run_experiments.sh {test|rq1|rq2|ablation|bf|bn|rare-event}"
    ;;
  *)
    echo "Unknown experiment: $1. Use --help." >&2
    exit 2
    ;;
esac
exit "$status"
