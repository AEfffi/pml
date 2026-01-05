#!/bin/bash
#SBATCH --job-name=resnet18-cifar10
#SBATCH --partition=gpu-teaching-5h
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=2
#SBATCH --output=logs/job-resnet18-%j.out

# Copy CIFAR-10 dataset to temporary directory for faster I/O
cp -R /home/space/datasets/cifar-10-batches-py /tmp/cifar-10-batches-py

# Define the path to your ResNet-18 model checkpoint
MODEL_PATH="/home/space/models/resnet18_model.pth"

# Ensure the model checkpoint exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Model checkpoint not found at $MODEL_PATH. Exiting."
    exit 1
fi

# Bind the temporary dataset directory and model checkpoint to the container
apptainer run --nv --bind /tmp:/tmp,/home/space/models:/models pml.sif python .py --models resnet18_model --model_path /models/resnet18_model.pth