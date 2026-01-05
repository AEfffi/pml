#!/bin/bash
#SBATCH --job-name=gpu_job
#SBATCH --partition=gpu-teaching-5h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=2
#SBATCH --output=logs/job-%j.out

cp -R /home/space/datasets/flowmatching_mnist /tmp/flowmatching_mnist

apptainer run --nv --bind /tmp:/tmp pml.sif python train.py #dataloading.py train.py
