"""
eval_model_heat_cifar.py

Script to evaluate a trained Flow Matching model on CIFAR-10 using Grad-CAM heatmaps with Captum.

Usage:
    python eval_model_heat_cifar.py --model_path path/to/model.pth --steps 20 --batch_size 16 --device cuda --output_dir heatmaps_output
"""

import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torchvision
from torchvision import transforms, models
import lazyloading  # Stellen Sie sicher, dass dies korrekt installiert ist
from captum.attr import LayerGradCam, LayerAttribution
import os
from tqdm import tqdm

# Import your Flow Matching model
from unet_attention import Model as FlowMatchingModel  # Stellen Sie sicher, dass dieser Pfad korrekt ist

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Flow Matching model with Grad-CAM heatmaps on CIFAR-10.")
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

    # Laden Sie das Modell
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
    Schritte:
        - Optional: Anpassen der Bildgröße (abhängig vom Klassifikator)
        - Normalisieren entsprechend den Trainingsdaten des Klassifikators
    """
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),  # ResNet-50 erwartet 224x224 Bilder
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],  # CIFAR-10 Mittelwerte
            std=[0.2023, 0.1994, 0.2010]    # CIFAR-10 Standardabweichungen
        )
    ])
    
    preprocessed_list = []
    for img in generated_images:
        # Konvertieren Sie Tensor [3,32,32] in [0,1] zu PIL Image
        img_pil = torchvision.transforms.functional.to_pil_image(img.cpu())
        img_prep = preprocess(img_pil)
        preprocessed_list.append(img_prep)
    
    preprocessed_images = torch.stack(preprocessed_list)  # Shape: [batch_size, 3, 224, 224]
    return preprocessed_images

def load_classifier(device, checkpoint_path=None):
    """
    Load a ResNet-50 classifier trained on CIFAR-10.

    Args:
        device (torch.device): Device to load the classifier onto.
        checkpoint_path (str, optional): Path to the classifier's checkpoint. If None, a new classifier is initialized.

    Returns:
        nn.Module: ResNet-50 classifier trained on CIFAR-10.
    """
    # Initialisiere ResNet-50 ohne Vortraining
    classifier = models.resnet50(pretrained=False)
    
    # Anpassung der ersten Convolution-Schicht für kleinere CIFAR-Bilder
    # ImageNet ResNet-50 verwendet kernel_size=7, stride=2, padding=3
    # Für CIFAR-10 können wir dies zu kernel_size=3, stride=1, padding=1 ändern
    classifier.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    classifier.maxpool = nn.Identity()  # Entferne das Maxpooling für kleinere Bilder

    # Anpassung der letzten Fully Connected-Schicht auf die Anzahl der CIFAR-10-Klassen
    num_ftrs = classifier.fc.in_features
    classifier.fc = nn.Linear(num_ftrs, 10)  # CIFAR-10 hat 10 Klassen

    # Laden der vortrainierten Gewichte, falls ein Checkpoint bereitgestellt wird
    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        classifier.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Classifier erfolgreich von {checkpoint_path} geladen.")
    else:
        # Optional: Laden von vortrainierten ImageNet-Gewichten für alle Schichten außer conv1 und fc
        # Dies kann die Leistung verbessern, erfordert aber eine sorgfältige Anpassung
        pretrained_model = models.resnet50(pretrained=True)
        pretrained_dict = pretrained_model.state_dict()
        model_dict = classifier.state_dict()

        # Filtere die vortrainierten Gewichte, die im aktuellen Modell existieren (außer conv1 und fc)
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and "fc" not in k and "conv1" not in k}

        # Aktualisiere das aktuelle Modell mit den gefilterten vortrainierten Gewichten
        model_dict.update(pretrained_dict)
        classifier.load_state_dict(model_dict)
        print("ImageNet vortrainierte Gewichte erfolgreich übertragen, außer für conv1 und fc.")

    # Senden Sie das Modell an das Gerät und setzen Sie es in den Evaluierungsmodus
    classifier.to(device)
    classifier.eval()
    return classifier

def get_cifar_labels():
    """
    Gibt die CIFAR-10 Klassenlabels zurück.

    Returns:
        list: Liste der CIFAR-10 Klassenlabels.
    """
    return ['airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck']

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
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    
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
    
    # Erstellen Sie das Ausgabe-Verzeichnis, falls es nicht existiert
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setzen Sie das Gerät
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Unterdrücken Sie FutureWarnings (Optional)
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.load")
    
    # Laden Sie das Flow Matching Modell
    print(f"Loading Flow Matching model from {args.model_path}...")
    flow_model = load_flow_matching_model(args.model_path, device)
    print("Flow Matching model loaded successfully.")
    
    # Laden Sie den CIFAR-10 Testdatensatz
    print("Loading CIFAR-10 test data...")
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    loader, _ = lazyloading.load_data('cifar10', transform, batch_size=args.batch_size, device=device)
    print("Data loaded successfully.")
    
    # Generieren Sie Bilder
    print(f"Generating {args.batch_size} images with {args.steps} steps...")
    images = []
    j = 0
    with torch.no_grad():
        for item in tqdm(loader, desc="Image Generation"):
            if j >= args.batch_size:
                break
            x0 = torch.randn_like(item).to(device)  # Initialisiere zufälliges Rauschen
            for i in range(args.steps):
                t_start = (i / args.steps) * torch.ones((item.shape[0], 1, 1, 1), device=device) 
                t_end = ((i + 1) / args.steps) * torch.ones((item.shape[0], 1, 1, 1), device=device)
                x0 = step_euler(flow_model, x0, t_start, t_end)
            # Clamp die generierten Bilder auf [0,1]
            x0 = x0.clamp(0, 1)
            img = x0[0].detach().cpu()  # Nimm das erste Bild aus dem Batch
            images.append(img)
            j += 1
    print("Images generated successfully.")
    
    # Vorverarbeiten der generierten Bilder für den Klassifikator
    print("Preprocessing images for classifier...")
    preprocessed_images = preprocess_images(images).to(device)  # [batch_size, 3, 224, 224]
    print("Preprocessing completed.")
    
    # Laden des Klassifikators
    print("Loading pre-trained classifier (ResNet-50 for CIFAR-10)...")
    # Geben Sie den Pfad zu Ihrem trainierten CIFAR-10 ResNet-50 Modell an, wenn vorhanden
    classifier_checkpoint = None  # Beispiel: 'path/to/cifar10_resnet50.pth'
    classifier = load_classifier(device, checkpoint_path=classifier_checkpoint)
    print("Classifier loaded successfully.")
    
    # Holen Sie sich die CIFAR-10 Labels
    cifar_labels = get_cifar_labels()
    
    # Klassifizieren der generierten Bilder
    print("Classifying generated images...")
    with torch.no_grad():
        logits = classifier(preprocessed_images)  # [batch_size, 10]
    predictions = torch.argmax(logits, dim=1)      # [batch_size]
    print("Classification completed.")
    
    # Setup Grad-CAM
    print("Setting up Grad-CAM...")
    target_layer = classifier.layer4  # Letzte Schicht vor der Fully Connected Layer
    gradcam = LayerGradCam(classifier, target_layer)
    print("Grad-CAM setup done.")
    
    # Loop durch jedes Bild im Batch
    for i in range(args.batch_size):
        print(f"Processing image {i+1}/{args.batch_size}...")
        input_img = preprocessed_images[i].unsqueeze(0)  # [1, 3, 224, 224]
        pred_class = predictions[i].item()
        label_str = cifar_labels[pred_class]
        
        # Berechnen Sie Grad-CAM
        attribution = gradcam.attribute(input_img, target=pred_class)
        
        # Upsample Attribution auf die Eingabegröße
        attribution_upsampled = LayerAttribution.interpolate(
            attribution, 
            (224, 224)
        ).squeeze().cpu().detach().numpy()  # [224, 224]
        
        # Definieren Sie den Ausgabe-Pfad
        output_path = os.path.join(args.output_dir, f"heatmap_image_{i+1}.png")
        title = f"Grad-CAM: {label_str}"
        
        # Visualisieren und speichern
        visualize_gradcam(preprocessed_images[i], attribution_upsampled, output_path, title)
        print(f"Heatmap saved to {output_path}.")
    
    print("Evaluation completed. All heatmaps are saved.")

if __name__ == "__main__":
    main()