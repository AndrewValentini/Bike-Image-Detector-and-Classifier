#!/bin/bash
#
# train_job.sbatch -- train the detector and/or classifier on a GPU (EEL5840 allocation).
#
# Submit from the REPO ROOT. Anything after the script name is passed to scripts/train.py:
#
#   sbatch train_job.sbatch --detector                              # detector only
#   sbatch train_job.sbatch --classifier                            # classifier only
#   sbatch train_job.sbatch                                         # both
#   sbatch train_job.sbatch --detector --n-models 3 --bootstrap     # detector, bootstrapped ensemble
#   sbatch train_job.sbatch --classifier --n-models 3 --bootstrap   # classifier, bootstrapped ensemble
#   sbatch train_job.sbatch --n-models 3 --bootstrap                # both, bootstrapped ensembles
#   sbatch train_job.sbatch --detector --n-models 3                 # ensemble without bootstrapping
#
# Monitor:   squeue -u $USER        tail -f logs/train_<jobid>.log
# Cancel:    scancel <jobid>

#SBATCH --job-name=bikerack-train
#SBATCH --account=eel5840
#SBATCH --qos=eel5840
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2          # course limit: 2 CPUs per user
#SBATCH --mem=16gb                 # course limit: 16 GB per user
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_%j.log # the logs/ folder must exist before submitting

# ---- EDIT THIS: path to your conda environment ----
ENV_PATH="/blue/eel5840/andrewvalentini/envs/project_env/"

set -e                              # stop this job at the first error

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "train.py arguments: $*"

module load conda
conda activate "$ENV_PATH"

cd "$SLURM_SUBMIT_DIR"              # the folder you ran sbatch from (the repo root)

# confirm the GPU is visible before spending hours training
nvidia-smi
python -c "import tensorflow as tf; print('TensorFlow GPUs:', tf.config.list_physical_devices('GPU'))"

# train (all options are forwarded to train.py)
python scripts/train.py "$@"

# evaluate the detector(s) if any were saved
if ls models/detector_*.keras >/dev/null 2>&1; then
    echo "=== Evaluating detector(s) ==="
    python scripts/test.py
fi

echo "Finished $(date)"
