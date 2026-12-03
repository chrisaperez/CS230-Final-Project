#!/bin/bash
# Regenerate the Table-1 result files from the saved run outputs (CPU), for the reproduction check of compare_results.py. Run from the project root.
# Usage: scripts/run_g4_ra.sh [LOGDIR]   (output files go to results/)
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1
PY=python; S=scripts; L=${1:-.cache/logs}; mkdir -p "$L"
for n in t01_baselines t05_donor_baselines t03_summary t04_checks t07_error_bins t11_affine_parent; do
  /usr/bin/time -p $PY $S/$n.py > "$L/$n.log" 2>&1; echo "$n rc=$?"; tail -2 "$L/$n.log" | cut -c1-200
done
for w in base27 dres1k ctx4k; do
  /usr/bin/time -p $PY $S/t09_replication.py $w > "$L/t09_$w.log" 2>&1; echo "t09 $w rc=$?"; tail -2 "$L/t09_$w.log" | cut -c1-200
done
/usr/bin/time -p $PY $S/t10_bootstrap.py > "$L/t10_bootstrap.log" 2>&1; echo "t10 rc=$?"; tail -2 "$L/t10_bootstrap.log"
