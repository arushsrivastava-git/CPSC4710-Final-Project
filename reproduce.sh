#!/usr/bin/env bash
# Reproduce the results of the project, stage by stage. Run from anywhere; see README.md.
#
#   ./reproduce.sh check        tests + data checksums                                  (~30 s)
#   ./reproduce.sh tables       rebuild every report table/figure that does not need
#                               saved surrogates, from the committed runs/           (~5 min)
#   ./reproduce.sh surrogates0  refit and save the 1,544 ResNet-seed-0 surrogates that the
#                               explainer stages use, into artifacts/     (~1 h, 8-10 cores)
#   ./reproduce.sh explainers   surrogate-explainer analyses (needs 'surrogates0' first)
#                                                                            (~30-60 min)
#   ./reproduce.sh rescore      re-explain and re-score all 1,544 saved surrogates
#                               (runs/surrogate_explainers/), then 'explainers'   (hours)
#   ./reproduce.sh multiseed    3-seed V0/V1 replication (needs ResNet seed 1/2 surrogates,
#                               created by 'surrogates' below)                       (hours)
#   ./reproduce.sh targets      retrain the 8 target models                  (~5-10 min)
#   ./reproduce.sh baselines    local-linearity check + baseline explainers, 3 seeds (minutes)
#   ./reproduce.sh surrogates   fit and score the frozen V0-V3 surrogates and save them to
#                               artifacts/ (the expensive step; ~1 day on a laptop)
#   ./reproduce.sh tuning       re-run the surrogate hyperparameter searches (optional; hours)
#   ./reproduce.sh full         targets baselines surrogates rescore multiseed tables
#
# Several stages can be given at once and run in the order given. Every stage overwrites its
# committed outputs in runs/ and report/ in place; at the end, scripts/compare_outputs.py reports
# whether each regenerated table matches the committed one within floating-point tolerance
# (a looser one after surrogates are refitted; see README, "Determinism").
# `git checkout -- runs report docs` restores the committed results.
#
# Set PYTHON to choose the interpreter (default: python). Set WORKERS to cap the number of
# processes used by the surrogate-fitting stages (default: the value in each config).
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export MPLBACKEND=Agg
WORKERS_ARG=()
if [[ -n "${WORKERS:-}" ]]; then WORKERS_ARG=(--workers "$WORKERS"); fi

run() {
    echo
    echo ">>> $*"
    local t0=$SECONDS
    "$PY" "$@"
    echo "<<< done in $((SECONDS - t0)) s"
}

need_artifacts() {
    local n
    n=$(find artifacts/surrogates -name '*.pt' 2>/dev/null | wc -l | tr -d ' ')
    if [[ "$n" -lt 1544 ]]; then
        echo "artifacts/surrogates/ holds $n of the 1,544 saved surrogates this stage needs."
        echo "Build them first with: ./reproduce.sh surrogates0"
        exit 1
    fi
}

stage_check() {
    run scripts/download_data.py --check
    run -m pytest -q
}

stage_tables() {
    run scripts/run_eda.py
    run scripts/reference_logreg.py
    for r in surrogate_v0_ablation_stage1 surrogate_v0_ablation_stage2 \
             surrogate_v0_ablation_stage3_ck0 surrogate_v0_ablation_stage3_ck1 surrogate_v0_ablation_stage3_ck2; do
        run scripts/analyze_surrogate_ablation.py --run "$r"
    done
    run scripts/analyze_surrogate_tuning.py --run surrogate_tune_stage1 --ref default
    run scripts/analyze_surrogate_tuning.py --run surrogate_tune_stage2 --ref default \
        --include surrogate_tune_stage1:v1_lam=10,v2_lam=10
    run scripts/analyze_surrogates.py --runs surrogates_final_ck0 surrogates_final_ck1 surrogates_final_ck2 \
        --timing_run surrogates_timing_clean
    run scripts/analyze_baselines.py --config configs/baseline_analysis.yaml
    run scripts/build_report.py
    run scripts/analyze_exact_subsets.py
    run scripts/analyze_shapley.py
}

stage_explainers() {
    need_artifacts
    run scripts/analyze_surrogate_explainers.py --config configs/surrogate_explainers.yaml
    run scripts/test_covertype_path_fix.py
    run scripts/run_sigma_size_and_lime.py
    run scripts/run_target_arch_contrast.py
}

stage_rescore() {
    need_artifacts
    run scripts/run_surrogate_explainers.py --config configs/surrogate_explainers.yaml
    stage_explainers
}

stage_multiseed() {
    for s in 1 2; do
        if [[ ! -d artifacts/surrogates/magic/ck$s ]]; then
            echo "artifacts/surrogates/*/ck$s/ is missing: run the 'surrogates' stage first."
            exit 1
        fi
    done
    run scripts/run_multiseed_explainers.py
    run scripts/analyze_exact_subsets.py
    run scripts/analyze_shapley.py
}

stage_targets() {
    for c in breast_cancer_resnet spambase_resnet magic_resnet covtype_binary_resnet \
             magic_relu_resnet covtype_relu_resnet magic_small_mlp covtype_small_mlp; do
        run scripts/train_target.py --config "configs/target_$c.yaml" --no-log
    done
    run scripts/reference_logreg.py
}

stage_baselines() {
    for s in "" _seed1 _seed2; do
        run scripts/local_linearity_check.py --config "configs/local_linearity_check$s.yaml"
    done
    for s in "" _seed1 _seed2; do
        run scripts/run_baselines.py --config "configs/baselines$s.yaml"
    done
}

stage_surrogates0() {
    run scripts/run_surrogate_ablation.py --config configs/surrogates_final_ck0.yaml ${WORKERS_ARG[@]+"${WORKERS_ARG[@]}"}
}

stage_surrogates() {
    for c in surrogates_final_ck0 surrogates_final_ck1 surrogates_final_ck2 \
             surrogates_nonlinear_ck1 surrogates_nonlinear_ck2 surrogates_timing_clean; do
        run scripts/run_surrogate_ablation.py --config "configs/$c.yaml" ${WORKERS_ARG[@]+"${WORKERS_ARG[@]}"}
    done
}

stage_tuning() {
    for c in surrogate_ablation_stage1 surrogate_ablation_stage2 surrogate_ablation_stage3_ck0 \
             surrogate_ablation_stage3_ck1 surrogate_ablation_stage3_ck2 surrogate_tune_stage1 surrogate_tune_stage2; do
        run scripts/run_surrogate_ablation.py --config "configs/$c.yaml" ${WORKERS_ARG[@]+"${WORKERS_ARG[@]}"}
    done
    # the analyses of these runs are part of the 'tables' stage
}

if [[ $# -eq 0 ]]; then
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

COMPARE_ARGS=()
for stage in "$@"; do
    case "$stage" in surrogates0|surrogates|tuning|multiseed|full) COMPARE_ARGS=(--atol 1e-3 --rtol 5e-2) ;; esac
    case "$stage" in
        check)      stage_check ;;
        tables)     stage_tables ;;
        explainers) stage_explainers ;;
        rescore)    stage_rescore ;;
        multiseed)  stage_multiseed ;;
        targets)    stage_targets ;;
        baselines)  stage_baselines ;;
        surrogates0) stage_surrogates0 ;;
        surrogates) stage_surrogates ;;
        tuning)     stage_tuning ;;
        full)       stage_targets; stage_baselines; stage_surrogates; stage_rescore; stage_multiseed; stage_tables ;;
        *) echo "unknown stage '$stage' (run ./reproduce.sh with no arguments for the list)"; exit 2 ;;
    esac
done

if [[ "$*" != "check" ]]; then
    echo
    echo "=== Comparing regenerated outputs with the committed results ==="
    if [[ ${#COMPARE_ARGS[@]} -gt 0 ]]; then
        echo "(surrogates were refitted: comparing with the looser refit tolerance ${COMPARE_ARGS[*]})"
    fi
    "$PY" scripts/compare_outputs.py ${COMPARE_ARGS[@]+"${COMPARE_ARGS[@]}"}
fi
