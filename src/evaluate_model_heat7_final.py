"""
evaluate_model_heat7.py

Script to evaluate a trained Flow Matching model on CIFAR-10 using:
1) Logging of full probability distribution for each image
2) Integrated Gradients attributions for the top predicted class
3) Grad-CAM heatmaps with Captum

Usage:
    python evaluate_model_heat5.py --model_path path/to/model.pth --steps 50 \
        --batch_size 10 --device cuda --output_dir heatmaps_output
"""

import argparse
import os
import warnings

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torchvision
from torchvision import transforms, models

import lazyloading  # Make sure this is installed
from captum.attr import LayerGradCam, LayerAttribution, IntegratedGradients
from tqdm import tqdm

# Import your Flow Matching model definition
from unet_attention import Model as FlowMatchingModel  # Ensure this path is correct

##############################################################################
#                          1. HELPER FUNCTIONS                               #
##############################################################################

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Flow Matching model with Grad-CAM heatmaps on CIFAR-10.")
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the trained Flow Matching model file (e.g., model.pth)')
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of steps for image generation (default: 50)')
    parser.add_argument('--batch_size', type=int, default=10,
                        help='Number of images to generate and evaluate (default: 1)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for computation (cuda or cpu)')
    parser.add_argument('--output_dir', type=str, default='heatmaps_output',
                        help='Directory to save the generated heatmap images (default: heatmaps_output)')
    return parser.parse_args()

def load_flow_matching_model(model_path, device):
    """
    Load the Flow Matching model from the specified path in float32.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load the full model (no half precision)
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model

def step_midpoint(model, xt, t_start, t_end):
    mid_t = (t_start + t_end) / 2
    mid_x = xt + 0.5 * (t_end - t_start) * model(xt, t_start)
    return xt + (t_end - t_start) * model(mid_x, mid_t)


def get_cifar_labels():
    """Return CIFAR-10 class labels in correct order."""
    return [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

def preprocess_images(generated_images):
    """
    Preprocess generated images for the classifier.
    1) Resize to 224x224
    2) Convert to tensor
    3) Normalize using CIFAR-10 stats
    """
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])

    preprocessed_list = []
    for img in generated_images:
        img_pil = torchvision.transforms.functional.to_pil_image(img.cpu())
        img_prep = preprocess(img_pil)
        preprocessed_list.append(img_prep)
    
    return torch.stack(preprocessed_list)

##############################################################################
#                          2. VISUALIZATION HELPERS                          #
##############################################################################

def visualize_gradcam(original_img_tensor, heatmap, output_path, title="Grad-CAM"):
    """
    Visualize and save the Grad-CAM heatmap overlaid on the original image.
    """
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])

    img_np = original_img_tensor.cpu().detach().numpy().transpose(1, 2, 0)
    # Unnormalize
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    # Normalize heatmap to [0,1]
    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    # Original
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

def visualize_attribution_map(original_img_tensor, attributions, output_path, title="Integrated Gradients"):
    """
    Visualize and save an Integrated Gradients (or other pixel-level) attribution map.
    The attributions are typically shape [3, H, W].
    1) Sum across channels => [H, W].
    2) Normalize to [0,1].
    3) Overlay on the original image similarly to Grad-CAM.
    """
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])

    # Unnormalize the original image
    img_np = original_img_tensor.cpu().detach().numpy().transpose(1, 2, 0)
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    # Sum attributions across channels => [H, W]
    if attributions.ndim == 3 and attributions.shape[0] == 3:
        attributions_2d = attributions.sum(axis=0)
    else:
        attributions_2d = attributions.squeeze()

    # Normalize [0,1]
    attributions_2d = attributions_2d - attributions_2d.min()
    attributions_2d = attributions_2d / (attributions_2d.max() + 1e-8)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    # Original
    axs[0].imshow(img_np)
    axs[0].set_title("Generated Image")
    axs[0].axis("off")

    # Attribution Overlay
    axs[1].imshow(img_np, alpha=0.7)
    axs[1].imshow(attributions_2d, cmap='viridis', alpha=0.4)
    axs[1].set_title(title)
    axs[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)

##############################################################################
#                       3. PREDICTION & EXPLANATION                          #
##############################################################################

def predict(classifier, input_tensor):
    """
    Return predicted indices & confidence for each image in `input_tensor`.
    Also return the full probability distribution [N, 10] for logging.
    """
    with torch.no_grad():
        logits = classifier(input_tensor)  # [N,10]
        probs = torch.softmax(logits, dim=1)  # [N,10]
        confidence, pred_indices = torch.max(probs, dim=1)  # each [N]
    return pred_indices, confidence, probs

def explain_gradcam(gradcam, input_tensor, target_index):
    """
    Run Grad-CAM for a single image [1,3,224,224].
    Returns a 2D numpy heatmap of shape [224,224].
    """
    # Obtain raw attribution
    attribution = gradcam.attribute(input_tensor, target=target_index)
    # Upsample to [224, 224]
    attribution_upsampled = LayerAttribution.interpolate(attribution, (32,32))
    attribution_upsampled = attribution_upsampled.squeeze().cpu().detach().numpy()
    return attribution_upsampled

def explain_integrated_gradients(classifier, input_tensor, target_index):
    """
    Run Integrated Gradients for the predicted class on a single image [1,3,224,224].
    Returns an attributions tensor shape [3,224,224].
    """
    ig = IntegratedGradients(classifier)
    # n_steps=50 can be lowered if memory is an issue
    attributions = ig.attribute(input_tensor, target=target_index, n_steps=50)
    return attributions.squeeze().cpu().detach().numpy()

##############################################################################
#                               4. MAIN PIPELINE                             #
##############################################################################

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Optional: ignore some warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.load")

    # 1) Load Flow Matching model (float32)
    print(f"Loading Flow Matching model from {args.model_path}...")
    flow_model = load_flow_matching_model(args.model_path, device)
    print("Flow Matching model loaded successfully.")

    # 2) Load some CIFAR-10 data just for shape reference
    print("Loading CIFAR-10 test data...")
    transform = transforms.Compose([transforms.ToTensor()])
    loader, _ = lazyloading.load_data('cifar10', transform, batch_size=args.batch_size, device=device)
    print("Data loaded successfully.")

    # 3) Generate images using midpoint integration
    print(f"Generating {args.batch_size} image(s) with {args.steps} steps...")
    images = []
    num_collected = 0

    with torch.no_grad():
        for num in range(args.batch_size):

            # Start from random noise
            x0 = torch.randn(2,3,32,32).to(device)

            # Midpoint integration from t=0 to t=1
            for i in range(args.steps):
                t_start = (i / args.steps) * torch.ones((2, 1, 1, 1), device=device)
                t_end   = ((i+1) / args.steps)* torch.ones((2, 1, 1, 1), device=device)
                x0 = step_midpoint(flow_model, x0, t_start, t_end)

            x0 = x0.clamp(0, 1)

            # Take first image from this batch
            img = x0[0].detach().cpu()
            images.append(img)

    print("Images generated successfully.")

    # 4) Preprocess images for ResNet-18
    print("Preprocessing images for classifier...")
    preprocessed_images = preprocess_images(images).to(device)
    print("Preprocessing completed.")

    # 5) Load the ResNet-18 classifier
    print("Loading ResNet-18 classifier for CIFAR-10...")
    classifier_checkpoint = None  # If you have a .pth, specify here
    classifier = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet56", pretrained=True).to(device)
    print("Classifier loaded successfully.")

    # 6) Predict classes
    print("Classifying generated images...")
    pred_indices, confidences, probs = predict(classifier, preprocessed_images)
    cifar_labels = get_cifar_labels()
    print("Classification completed.")

    # 7) Set up Grad-CAM
    print("Setting up Grad-CAM...")
    # For ResNet-18, the last block is classifier.layer4
    gradcam = LayerGradCam(classifier, classifier.layer3)
    print("Grad-CAM setup done.")

    # 8) For each generated image: Inspect predictions, compute IG & Grad-CAM
    for i in range(args.batch_size):
        # single image shape: [1,3,224,224]
        input_img = preprocessed_images[i].unsqueeze(0)
        class_idx = pred_indices[i].item()
        label_str = cifar_labels[class_idx]
        confidence_val = confidences[i].item()
        all_probs = probs[i].cpu().numpy()

        print(f"\n--- Image {i+1} ---")
        print("Class Probabilities (in %):")
        for label_name, p in zip(cifar_labels, all_probs):
            print(f"  {label_name}: {p*100:.2f}%")
        print(f"Predicted class: {label_str} (conf={confidence_val*100:.2f}%)")

        # Integrated Gradients
        ig_attributions = explain_integrated_gradients(classifier, input_img, class_idx)
        ig_output_path = os.path.join(args.output_dir, f"integrated_gradients_{i+1}.png")
        visualize_attribution_map(preprocessed_images[i], ig_attributions, ig_output_path,
                                  title=f"Integrated Gradients: {label_str} ({confidence_val*100:.2f}%)")
        print(f"Integrated Gradients saved to {ig_output_path}")

        # Grad-CAM
        cam_heatmap = explain_gradcam(gradcam, input_img, class_idx)
        cam_output_path = os.path.join(args.output_dir, f"gradcam_{i+1}.png")
        visualize_gradcam(preprocessed_images[i], cam_heatmap, cam_output_path,
                          title=f"Grad-CAM: {label_str} ({confidence_val*100:.2f}%)")
        print(f"Grad-CAM heatmap saved to {cam_output_path}")

        # (Optional) Clear cache after each image
        torch.cuda.empty_cache()

    print("\nEvaluation completed. All attributions are saved.")

if __name__ == "__main__":
    main()