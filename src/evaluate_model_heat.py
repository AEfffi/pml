"""
eval_model_heat.py

Script to evaluate a trained Flow Matching model on CIFAR-10 using Grad-CAM heatmaps with Captum.

Usage:
    python eval_model_heat.py --model_path path/to/model.pth --steps 20 --batch_size 16 --device cuda --output_dir heatmaps_output
"""

import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torchvision
import lazyloading
from torchvision import transforms, models
from captum.attr import LayerGradCam, LayerAttribution
import os
from tqdm import tqdm

# Import your Flow Matching model
from unet_attention import Model as FlowMatchingModel  # Ensure this path is correct

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Flow Matching model with Grad-CAM heatmaps.")
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the trained Flow Matching model file (e.g., model.pth)')
    parser.add_argument('--steps', type=int, default=20,
                        help='Number of steps for image generation (default: 20)')
    parser.add_argument('--batch_size', type=int, default=16, 
                        help='Number of images to generate and evaluate (default: 16)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', 
                        help='Device to use for computation (cuda or cpu)')
    parser.add_argument('--output_dir', type=str, default='heatmaps_output', 
                        help='Directory to save the generated heatmap images (default: heatmaps_output)')
    parser.add_argument('--dataset', type=str, default='cifar10', 
                        help='Dataset used for training (e.g., cifar10, mnist) (default: cifar10)')
    return parser.parse_args()

def load_flow_matching_model(model_path, device):
    """
    Load the Flow Matching model from the specified path.

    Args:
        model_path (str): Path to the saved model file.
        device (torch.device): Device to load the model onto.

    Returns:
        nn.Module: Loaded Flow Matching model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load the entire model object
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model

def step_euler(model, xt, t_start, t_end):
    """
    Perform a single Euler integration step.

    Args:
        model (nn.Module): The trained Flow Matching model.
        xt (torch.Tensor): Current state tensor.
        t_start (torch.Tensor): Start time tensor.
        t_end (torch.Tensor): End time tensor.

    Returns:
        torch.Tensor: Updated state tensor.
    """
    return xt + (t_end - t_start) * model(xt, t_start)

def preprocess_images(generated_images):
    """
    Preprocess generated images for the pre-trained classifier.
    Steps:
        - Resize from 32x32 to 224x224
        - Normalize using ImageNet mean and std
    """
    preprocess = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),  # Ensure the image is a tensor
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        )
    ])
    
    preprocessed_list = []
    for img in generated_images:
        # Convert tensor [3,32,32] in [0,1] to PIL Image
        img_pil = torchvision.transforms.functional.to_pil_image(img.cpu())
        img_prep = preprocess(img_pil)
        preprocessed_list.append(img_prep)
    
    preprocessed_images = torch.stack(preprocessed_list)  # Shape: [batch_size, 3, 224, 224]
    return preprocessed_images

def load_classifier(device):
    """
    Load a pre-trained ResNet-50 classifier.

    Args:
        device (torch.device): Device to load the classifier onto.

    Returns:
        nn.Module: Pre-trained ResNet-50 classifier.
    """
    classifier = models.resnet50(pretrained=True)
    classifier.to(device)
    classifier.eval()
    return classifier

def get_imagenet_labels():
    """
    Retrieve ImageNet labels for ResNet-50.

    Returns:
        list: List of ImageNet class labels.
    """
    from torchvision.models import ResNet50_Weights
    labels = ResNet50_Weights.DEFAULT.meta["categories"]
    return labels

def visualize_gradcam(original_img_tensor, heatmap, output_path, title="Grad-CAM"):
    """
    Visualize and save the Grad-CAM heatmap overlaid on the original image.

    Args:
        original_img_tensor (torch.Tensor): Tensor of shape [3, H, W] after normalization.
        heatmap (np.ndarray): 2D array of the heatmap.
        output_path (str): Path to save the visualization.
        title (str): Title for the plot.
    """
    # Unnormalize the image
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img_np = original_img_tensor.cpu().detach().numpy().transpose(1, 2, 0)  # [H, W, C]
    img_np = std * img_np + mean  # Unnormalize
    img_np = np.clip(img_np, 0, 1)
    
    # Rescale heatmap to [0,1]
    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)
    
    # Create figure
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    
    # Original Image
    axs[0].imshow(img_np)
    axs[0].set_title("Generated Image")
    axs[0].axis("off")
    
    # Heatmap Overlay
    axs[1].imshow(img_np, alpha=0.7)
    axs[1].imshow(heatmap, cmap='jet', alpha=0.3)
    axs[1].set_title(title)
    axs[1].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)

def main():
    # Parse command-line arguments
    args = parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Suppress the FutureWarning (Optional)
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.load")
    
    # Load Flow Matching model
    print(f"Loading Flow Matching model from {args.model_path}...")
    flow_model = load_flow_matching_model(args.model_path, device)
    print("Model loaded successfully.")
    
    # Load Data Loader
    print(f"Loading data for dataset: {args.dataset}...")
    transform = torchvision.transforms.ToTensor()
    loader, _ = lazyloading.load_data(args.dataset, transform, batch_size=args.batch_size, device=device)
    print("Data loaded.")
    
    # Generate images
    print(f"Generating {args.batch_size} images with {args.steps} steps...")
    images = []
    j = 0
    with torch.no_grad():
        for item in tqdm(loader, desc="Image Generation"):
            if j == args.batch_size:
                break
            x0 = torch.randn_like(item).to(device)  # Initialize random noise
            for i in range(args.steps):
                t_start = torch.tensor(i * (1 / args.steps)).to(device).view(-1, 1, 1, 1).expand(item.shape[0],1,1,1)
                t_end = torch.tensor((i + 1) * (1 / args.steps)).to(device).view(-1, 1, 1, 1).expand(item.shape[0],1,1,1)
                x0 = step_euler(flow_model, x0, t_start, t_end)
            img = x0[0].detach().cpu()
            images.append(img)
            j += 1
    print("Images generated.")
    
    # Preprocess images for classifier
    print("Preprocessing images for classifier...")
    preprocessed_images = preprocess_images(images).to(device)  # [batch_size, 3, 224, 224]
    print("Preprocessing completed.")
    
    # Load classifier
    print("Loading pre-trained classifier (ResNet-50)...")
    classifier = load_classifier(device)
    print("Classifier loaded.")
    
    # Get ImageNet labels
    imagenet_labels = get_imagenet_labels()
    
    # Classify images
    print("Classifying generated images...")
    with torch.no_grad():
        logits = classifier(preprocessed_images)  # [batch_size, 1000]
    predictions = torch.argmax(logits, dim=1)      # [batch_size]
    print("Classification completed.")
    
    # Setup Grad-CAM
    print("Setting up Grad-CAM...")
    target_layer = classifier.layer4
    gradcam = LayerGradCam(classifier, target_layer)
    print("Grad-CAM setup done.")
    
    # Loop through each image in the batch
    for i in range(args.batch_size):
        print(f"Processing image {i+1}/{args.batch_size}...")
        input_img = preprocessed_images[i].unsqueeze(0)  # [1, 3, 224, 224]
        pred_class = predictions[i].item()
        label_str = imagenet_labels[pred_class]
        
        # Compute Grad-CAM
        attribution = gradcam.attribute(input_img, target=pred_class)
        
        # Upsample attribution to input size
        attribution_upsampled = LayerAttribution.interpolate(
            attribution, 
            (224, 224)
        ).squeeze().cpu().detach().numpy()  # [224, 224]
        
        # Define output path
        output_path = os.path.join(args.output_dir, f"heatmap_image_{i+1}.png")
        title = f"Grad-CAM: {label_str}"
        
        # Visualize and save
        visualize_gradcam(preprocessed_images[i], attribution_upsampled, output_path, title)
        print(f"Heatmap saved to {output_path}.")
    
    print("Evaluation completed. All heatmaps are saved.")

if __name__ == "__main__":
    main()