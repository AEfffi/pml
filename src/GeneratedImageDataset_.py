import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class GeneratedImageDataset(Dataset):
    def __init__(self, directory, transform=None):
        """
        Args:
            directory (str): Path to the directory containing images.
            transform (callable, optional): Optional transform to apply on an image.
        """
        self.directory = directory
        self.transform = transform
        # List all image files in the directory
        self.image_files = [f for f in os.listdir(directory) if f.endswith('.png')]  # Adjust if you're using other formats (e.g., '.jpg')
    
    def __len__(self):
        # Return the number of images
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Get the image file at index idx
        img_name = os.path.join(self.directory, self.image_files[idx])
        img = Image.open(img_name).convert("RGB")  # Load image as RGB
        
        if self.transform:
            img = self.transform(img)
        
        return img

