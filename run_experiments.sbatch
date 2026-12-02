#!/bin/bash
#
# run_experiments.sbatch -- overnight run of all three experiments, one after another:
#
#   single    : 1 detector + 1 classifier
#   ensemble  : 3 detectors + 3 classifiers, different seeds, full training set
#   bootstrap : 3 detectors + 3 classifiers, each on a bootstrap resample
#
# Each experiment is trained, evaluated on the validation split with test.py
# (detector -> crop at predicted box -> classifier), and its models, plots, predictions
# and metrics are moved to results/<experiment>/ so the next one can't overwrite them.
#
# Submit from the REPO ROOT:   mkdir -p logs && sbatch run_experiments.sbatch
# Monitor:                     squeue -u $USER      tail -f logs/experiments_<jobid>.log
# Summary when done:           cat results/summary.txt

#SBATCH --job-name=bikerack-experiments
#SBATCH --account=eel5840
#SBATCH --qos=eel5840
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2                 # course limit: 2 CPUs per user
#SBATCH --mem=16gb                        # course limit: 16 GB per user
#SBATCH --time=12:00:00
#SBATCH --output=logs/experiments_%j.log  # the logs/ folder must exist before submitting

ENV_PATH="/blue/eel5840/andrewvalentini/envs/project_env/"
EPOCHS=${EPOCHS:-60}

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

module load conda
conda activate "$ENV_PATH"
cd "$SLURM_SUBMIT_DIR"                    # the folder you ran sbatch from (the repo root)

nvidia-smi
python -c "import tensorflow as tf; print('TensorFlow GPUs:', tf.config.list_physical_devices('GPU'))"

mkdir -p results models figs

# keep any models already in models/ (e.g. the committed detector_0.keras) out of the way
if ls models/*.keras >/dev/null 2>&1; then
    mkdir -p results/previous
    mv models/*.keras results/previous/
fi

run_experiment () {
    name=$1; shift                        # experiment name, then the train.py options
    out=results/$name
    mkdir -p "$out"
    echo
    echo "################ $name: train.py $* --epochs $EPOCHS ################ $(date)"

    if python scripts/train.py "$@" --epochs "$EPOCHS"; then
        python scripts/test.py --output "$out/predictions.csv" | tee "$out/metrics.txt"
        echo "== $name ($*)" >> results/summary.txt
        grep -E "Loaded|Mean IoU|IoU >=|AP@0.5|Weighted F1" "$out/metrics.txt" >> results/summary.txt
    else
        echo "!! $name FAILED -- see the log above" | tee -a results/summary.txt
    fi

    # move this experiment's outputs out of the way of the next one
    mv models/*.keras "$out/" 2>/dev/null || true
    mv figs/*loss_curves_*.pdf "$out/" 2>/dev/null || true
}

run_experiment single    --n-models 1
run_experiment ensemble  --n-models 3
run_experiment bootstrap --n-models 3 --bootstrap

echo
echo "================ SUMMARY ================"
cat results/summary.txt
echo "Finished $(date)"
