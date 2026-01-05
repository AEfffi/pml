#!/bin/bash
#SBATCH --job-name=fid-calculation
#SBATCH --partition=gpu-teaching-5h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=2
#SBATCH --output=logs/job-%j.out

cp -R /home/space/datasets/cifar-10-batches-py /tmp/cifar-10-batches-py

apptainer run --nv --bind /tmp:/tmp pml.sif python eval.py --models alex_model
