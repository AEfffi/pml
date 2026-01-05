"""
evaluate_model_heat5.py

Script to evaluate a trained Flow Matching model on CIFAR-10 using:
1) Logging of full probability distribution for each image
2) Integrated Gradients attributions for the top predicted class
3) Grad-CAM heatmaps with Captum

Usage:
    python evaluate_model_heat5.py --model_path path/to/model.pth --steps 50 \
        --batch_size 1 --device cuda --output_dir heatmaps_output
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
    parser.add_argument('--steps', type=int, default=50,  # <-- CHANGED to 50
                        help='Number of steps for image generation (default: 50)')
    parser.add_argument('--batch_size', type=int, default=3,  # <-- CHANGED to 1
                        help='Number of images to generate and evaluate (default: 1)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', 
                        help='Device to use for computation (cuda or cpu)')
    parser.add_argument('--output_dir', type=str, default='heatmaps_output', 
                        help='Directory to save the generated heatmap images (default: heatmaps_output)')
    return parser.parse_args()

def load_flow_matching_model(model_path, device):
    """
    Load the Flow Matching model from the specified path.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load the full model without weights_only
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model

def step_midpoint(model, xt, t_start, t_end):
    """
    Perform a single Midpoint (RK2) integration step for the Flow Matching model.
    midpoint = x_t + 0.5 * Δt * f(x_t, t_start)
    x_{t+Δt} = x_t + Δt * f(midpoint, (t_start + t_end)/2)
    """
    mid_t = (t_start + t_end) / 2
    mid_x = xt + 0.5 * (t_end - t_start) * model(xt, t_start)
    return xt + (t_end - t_start) * model(mid_x, mid_t)

def load_classifier(device, checkpoint_path=None):
    """
    Load a ResNet-50 classifier adapted for CIFAR-10.
    """
    classifier = models.resnet50(pretrained=False)

    # Adjust input conv for 32x32
    classifier.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    classifier.maxpool = nn.Identity()

    num_ftrs = classifier.fc.in_features
    classifier.fc = nn.Linear(num_ftrs, 10)

    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        classifier.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Classifier loaded from checkpoint: {checkpoint_path}")
    else:
        # Partially load ImageNet weights (optional, helpful if the classifier is otherwise uninitialized)
        pretrained_model = models.resnet50(pretrained=True)
        pretrained_dict = pretrained_model.state_dict()
        model_dict = classifier.state_dict()

        pretrained_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and "fc" not in k and "conv1" not in k
        }
        model_dict.update(pretrained_dict)
        classifier.load_state_dict(model_dict)
        print("Loaded partial ImageNet weights for ResNet-50 (except conv1 and fc).")

    classifier.to(device)
    classifier.eval()
    return classifier

def get_cifar_labels():
    """Return CIFAR-10 class labels in correct order."""
    return [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

def preprocess_images(generated_images):
    """
    Preprocess generated images for the classifier. 
    Resize to 224x224, convert to tensor, and normalize with CIFAR-10 stats.
    """
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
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
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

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
    The attributions are typically shape [3, H, W]. We'll:
      1) Sum across channels to get [H, W].
      2) Normalize to [0,1].
      3) Overlay on original image similarly to how we do Grad-CAM.
    """
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])

    # Unnormalize the original
    img_np = original_img_tensor.cpu().detach().numpy().transpose(1, 2, 0)
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    # Sum attributions across channels => shape [H, W]
    if len(attributions.shape) == 3 and attributions.shape[0] == 3:
        # sum across channel dimension
        attributions_2d = attributions.sum(axis=0)
    else:
        # if shape is [H, W] or something else, handle accordingly
        attributions_2d = attributions.squeeze()

    # Normalize attribution map to [0,1]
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
    Return predicted indices and confidence for each image in `input_tensor`.
    Also return the full probability distribution [N, 10] for logging.
    """
    with torch.no_grad():
        logits = classifier(input_tensor)  # [N,10]
        probs = torch.softmax(logits, dim=1)  # [N,10]
        confidence, pred_indices = torch.max(probs, dim=1)  # each [N]
    return pred_indices, confidence, probs  # also return probs for distribution

def explain_gradcam(gradcam, input_tensor, target_index):
    """
    Run Grad-CAM for a single image [1,3,224,224].
    Returns a 2D numpy heatmap of shape [224,224].
    """
    # Grad-CAM: get the raw attribution
    attribution = gradcam.attribute(input_tensor, target=target_index)
    # Upsample to match input resolution
    attribution_upsampled = LayerAttribution.interpolate(attribution, (224, 224))
    attribution_upsampled = attribution_upsampled.squeeze().cpu().detach().numpy()
    return attribution_upsampled

def explain_integrated_gradients(classifier, input_tensor, target_index):
    """
    Run Integrated Gradients for the predicted class on a single image [1,3,224,224].
    Returns an attributions tensor shape [3,224,224].
    """
    # Initialize IntegratedGradients with the classifier
    ig = IntegratedGradients(classifier)
    # Compute attributions
    # Typically you can adjust n_steps for more precise results
    attributions = ig.attribute(input_tensor, target=target_index, n_steps=50)
    # Convert to CPU NumPy
    attributions_np = attributions.squeeze().cpu().detach().numpy()  # shape [3,224,224]
    return attributions_np

##############################################################################
#                               4. MAIN PIPELINE                             #
##############################################################################

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Optional: ignore certain warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.load")

    # 1) Load Flow Matching Model
    print(f"Loading Flow Matching model from {args.model_path}...")
    flow_model = load_flow_matching_model(args.model_path, device)
    print("Flow Matching model loaded successfully.")

    # 2) Load CIFAR-10 data (just for shape reference or example)
    print("Loading CIFAR-10 test data...")
    transform = transforms.Compose([transforms.ToTensor()])
    loader, _ = lazyloading.load_data('cifar10', transform, batch_size=args.batch_size, device=device)
    print("Data loaded successfully.")

    # 3) Generate images
    print(f"Generating {args.batch_size} image(s) with {args.steps} steps...")
    images = []
    num_collected = 0

    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Image Generation"):
            if num_collected >= args.batch_size:
                break

            # Start from random noise of the same shape
            x0 = torch.randn_like(batch_data).to(device)

            # Midpoint integration from t=0 to t=1
            for i in range(args.steps):
                t_start = (i / args.steps) * torch.ones((batch_data.shape[0], 1, 1, 1), device=device)
                t_end = ((i + 1) / args.steps) * torch.ones((batch_data.shape[0], 1, 1, 1), device=device)
                x0 = step_midpoint(flow_model, x0, t_start, t_end)  # <-- CHANGED to Midpoint

            # Clamp result to [0,1]
            x0 = x0.clamp(0, 1)

            # Take first image from this batch
            img = x0[0].detach().cpu()
            images.append(img)
            num_collected += 1

            if num_collected >= args.batch_size:
                break

    print("Images generated successfully.")

    # 4) Preprocess images for the classifier
    print("Preprocessing images for classifier...")
    preprocessed_images = preprocess_images(images).to(device)
    print("Preprocessing completed.")

    # 5) Load the classifier (ResNet-50 on CIFAR-10)
    print("Loading pre-trained classifier (ResNet-50 for CIFAR-10)...")
    classifier_checkpoint = None  # Update if you have a .pth
    classifier = load_classifier(device, checkpoint_path=classifier_checkpoint)
    print("Classifier loaded successfully.")

    # 6) Predict classes, confidence, and probability distribution
    print("Classifying generated images...")
    pred_indices, confidences, probs = predict(classifier, preprocessed_images)
    cifar_labels = get_cifar_labels()
    print("Classification completed.")

    # 7) Set up Grad-CAM for explanation
    print("Setting up Grad-CAM...")
    target_layer = classifier.layer4  # the last conv block
    gradcam = LayerGradCam(classifier, target_layer)
    print("Grad-CAM setup done.")

    # 8) For each image: log distribution, pick top class, compute IG & Grad-CAM
    for i in range(args.batch_size):
        # Single image: [1, 3, 224, 224]
        input_img = preprocessed_images[i].unsqueeze(0)
        class_idx = pred_indices[i].item()
        label_str = cifar_labels[class_idx]
        confidence_val = confidences[i].item()
        all_probs = probs[i].cpu().numpy()

        print(f"\n--- Image {i+1} ---")
        print("Class Probabilities (in %):")
        for label, p in zip(cifar_labels, all_probs):
            print(f"  {label}: {p*100:.2f}%")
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

        # Clear cache after each image to free up GPU memory
        torch.cuda.empty_cache()

    print("\nEvaluation completed. All attributions are saved.")

if __name__ == "__main__":
    main()