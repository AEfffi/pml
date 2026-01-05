#!/bin/bash
#SBATCH --job-name=gpu_job
#SBATCH --partition=gpu-teaching-2d
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=2
#SBATCH --output=logs/job-%j.out

cp -R /home/space/datasets/cifar-10-batches-py /tmp/cifar-10-batches-py

apptainer run --nv --bind /tmp:/tmp pml.sif python eval_model_heat.py --model_path  model_1000_cifar10_2025-01-20_attention     
