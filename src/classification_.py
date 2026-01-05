# prompt: classify mnist on this model

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

import torchvision.models as models

parser = argparse.ArgumentParser()
parser.add_argument("-model", "--model", help="name of the model",dest="model",type=str, default='resnet18')
parser.add_argument("-dataset", "--dataset", help="dataset_name_caps", type=str, default='generated_cifar10')
parser.add_argument("-output_dir", "--output_dir", help="output directory", 
dest=output_directory, type=str, default='./generated_cifar10')

# Load a pretrained model (e.g., ResNet18, 50, Micronet)
if args.model == "resnet18":
    model = models.resnet18(pretrained=True)
elif args.model == "resnet50":
    model = models.resnet50(pretrained=True)
else:
    raise ValueError(f"Model {args.model} is not supported. Please choose 'resnet18' or 'resnet50'.")

# Replace 'path/to/your/model.pth' with the actual path
# model.load_state_dict(torch.load('path/to/your/model.pth'))

model.eval()  # Set the model to evaluation mode

# muss angepasst je nachdem welche datensatz betrachte
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Define the transformations for the CIFAR_10 dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
 
dataset = GeneratedImageDataset(directory='generated_images', transform=transform)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)  # Adjust batch_size as needed

images = []
# Iterate over the DataLoader
for batch_idx, data in enumerate(dataloader):
    # Make a prediction using the loaded model
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    # print(f"Batch {batch_idx + 1}: {data.shape}")
    # Print the predicted class
    # print(f"Predicted class: {predicted.item()}")

# Plot a grid of images
grid = torchvision.utils.make_grid(images, nrow=4, padding=2)  # Change nrow to fit the number of images in the row
plt.figure(figsize=(10, 10))
plt.imshow(grid.permute(1, 2, 0))  # permute to get the correct shape (H, W, C)
plt.axis("off")  # Hide axis

# Add predicted labels to the images
for i in range(images.size(0)):  # Loop over the batch
    plt.text(
        x=images.size(2) * (i % 4) / 4,  # Position the label horizontally (change '4' to match your nrow)
        y=images.size(3) * (i // 4) / 4,  # Position the label vertically
        s=f'Class {predictions[i].item()}',  # Display the predicted class
        color='white', fontsize=12, ha='center', va='center', fontweight='bold'
    )

plt.show()

# # Display the image
# plt.imshow(image[0][0], cmap='gray')
# plt.title(f"Actual Class: {label.item()}") # Assuming you have the true label
# # plt.title(f"Predicted Class: {predicted.item()}") # Uncomment if you have a model
# plt.show()