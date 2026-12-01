# Bike-Image-Detector-and-Classifier
Project developed for EEL 5840 Fundamentals of Machine Learning. Goal: develop model which correctly predicts the location of a bike rack in an image and its occupany.


note that anyone who uses this must import their own copy of the training data file, data_train.npy, and keep its name. This ensures that this file which is too large to be comitted to github is ignored by git.

## Environment Setup

All dependencies are listed in `requirements.txt` (Python 3.11).

1. Create a conda environment (one time only). Store it in `/blue`, since home folders have a small quota:
   ```bash
   module load conda
   conda create -p /blue/eel5840/<username>/envs/project_env python=3.11 -y
   ```

2. Activate it and install the requirements (run from the repo root):
   ```bash
   conda activate /blue/eel5840/<username>/envs/project_env
   pip install -r requirements.txt
   ```