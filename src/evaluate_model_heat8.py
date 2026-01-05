"""
evaluate_model_heat8.py

Überarbeitete Version mit zwei Verbesserungen:
1) Alle generierten Bilder speichern (nicht nur x0[0]).
2) Ein echtes ResNet18-CIFAR10-Checkpoint laden.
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

import lazyloading
from captum.attr import LayerGradCam, LayerAttribution, IntegratedGradients
from tqdm import tqdm

# Dein Flow-Matching-Modell
from unet_attention import Model as FlowMatchingModel

##############################################################################
#                          1. HELPER FUNCTIONS                               #
##############################################################################

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Pfad zum Flow Matching model.pth')
    parser.add_argument('--steps', type=int, default=20, help='Anzahl Integrationsschritte (default 50)')
    parser.add_argument('--batch_size', type=int, default=10, help='Anzahl zu generierender Bilder (default 10)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='heatmaps_output')
    parser.add_argument('--classifier_checkpoint', type=str, default='resnet18_cifar10.pth',
                        help='Pfad zum fertigen ResNet18-CIFAR10-Checkpoint')
    return parser.parse_args()


def load_flow_matching_model(model_path, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model


def step_midpoint(model, xt, t_start, t_end):
    mid_t = (t_start + t_end) / 2
    mid_x = xt + 0.5*(t_end - t_start)*model(xt, t_start)
    return xt + (t_end - t_start)*model(mid_x, mid_t)


def load_classifier(device, checkpoint_path):
    """
    Lädt ein bereits trainiertes ResNet18 für CIFAR-10.
    Erwartet z.B. resnet18_cifar10.pth (90%+ accuracy).
    """
    # ResNet18-Grundgerüst
    classifier = models.resnet18()#pretrained=True!!!!








    # Wir nehmen hier an, dass dein CIFAR-Checkpoint bereits die conv1 + fc usw. enthält.
    # Falls dein Checkpoint nur "state_dict" hat, musst du .load_state_dict(torch.load(...)) anpassen.
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    classifier.load_state_dict(checkpoint)  # ggf. .load_state_dict(checkpoint['state_dict'])
    classifier.to(device)
    classifier.eval()
    return classifier


def get_cifar_labels():
    return [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]


def preprocess_images(generated_images):
    """
    Preprocessing:
    1) Resize auf 224x224
    2) ToTensor()
    3) Normalisierung mit CIFAR10-Statistiken
    """
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    out_tensors = []
    for img in generated_images:
        pil_img = transforms.functional.to_pil_image(img.cpu())
        prep = preprocess(pil_img)
        out_tensors.append(prep)
    return torch.stack(out_tensors)


def visualize_gradcam(original_img_tensor, heatmap, output_path, title="Grad-CAM"):
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    img_np = original_img_tensor.cpu().numpy().transpose(1, 2, 0)
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(img_np)
    axs[0].set_title("Generated Image")
    axs[0].axis("off")

    axs[1].imshow(img_np, alpha=0.7)
    axs[1].imshow(heatmap, cmap='jet', alpha=0.3)
    axs[1].set_title(title)
    axs[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def visualize_attribution_map(original_img_tensor, attributions, output_path, title="Integrated Gradients"):
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    img_np = original_img_tensor.cpu().numpy().transpose(1, 2, 0)
    img_np = std * img_np + mean
    img_np = np.clip(img_np, 0, 1)

    if attributions.ndim == 3 and attributions.shape[0] == 3:
        att_2d = attributions.sum(axis=0)
    else:
        att_2d = attributions.squeeze()

    att_2d = att_2d - att_2d.min()
    att_2d = att_2d / (att_2d.max() + 1e-8)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(img_np)
    axs[0].set_title("Generated Image")
    axs[0].axis("off")

    axs[1].imshow(img_np, alpha=0.7)
    axs[1].imshow(att_2d, cmap='viridis', alpha=0.4)
    axs[1].set_title(title)
    axs[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def predict(classifier, input_tensor):
    with torch.no_grad():
        logits = classifier(input_tensor)
        probs = torch.softmax(logits, dim=1)
        conf, idx = torch.max(probs, dim=1)
    return idx, conf, probs


def explain_gradcam(gradcam, input_tensor, target_index):
    attr = gradcam.attribute(input_tensor, target=target_index)
    attr_up = LayerAttribution.interpolate(attr, (224, 224))
    return attr_up.squeeze().cpu().numpy()


def explain_integrated_gradients(classifier, input_tensor, target_index):
    ig = IntegratedGradients(classifier)
    attributions = ig.attribute(input_tensor, target=target_index, n_steps=50)
    return attributions.squeeze().cpu().numpy()

##############################################################################
#                               4. MAIN PIPELINE                             #
##############################################################################

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.load")

    # 1) Flow-Matching-Modell laden
    flow_model = load_flow_matching_model(args.model_path, device)

    # 2) CIFAR-Loader
    transform = transforms.Compose([transforms.ToTensor()])
    loader, _ = lazyloading.load_data('cifar10', transform, batch_size=args.batch_size, device=device)

    # 3) Bilder generieren
    images = []
    num_collected = 0
    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Image Generation"):
            if num_collected >= args.batch_size:
                break

            x0 = torch.randn_like(batch_data).to(device)
            # t=0 -> t=1
            for i in range(args.steps):
                t_start = (i/args.steps)*torch.ones((batch_data.size(0), 1, 1, 1), device=device)
                t_end   = ((i+1)/args.steps)*torch.ones((batch_data.size(0), 1, 1, 1), device=device)
                x0 = step_midpoint(flow_model, x0, t_start, t_end)

            x0 = x0.clamp(0,1)

            # *** Jetzt ALLE Bilder aus dem Batch sammeln (oder so viele wie nötig) ***
            for b_idx in range(x0.size(0)):
                images.append(x0[b_idx].cpu())
                num_collected += 1
                if num_collected >= args.batch_size:
                    break
            if num_collected >= args.batch_size:
                break

    # 4) Preprocessing
    preprocessed = preprocess_images(images).to(device)

    # 5) Klassifikator mit CIFAR-Checkpoint
    classifier = load_classifier(device, args.classifier_checkpoint)

    # 6) Vorhersage
    pred_idx, confs, probs = predict(classifier, preprocessed)
    labels = get_cifar_labels()

    # 7) Grad-CAM
    gradcam = LayerGradCam(classifier, classifier.layer4)

    # 8) Alle Bilder erklären
    for i in range(args.batch_size):
        input_img = preprocessed[i].unsqueeze(0)
        class_id = pred_idx[i].item()
        label_str = labels[class_id]
        conf_val = confs[i].item()
        all_probs = probs[i].cpu().numpy()

        print(f"\n--- Image {i+1} ---")
        print("Class Probabilities (in %):")
        for lbl, p_val in zip(labels, all_probs):
            print(f"  {lbl}: {p_val*100:.2f}%")
        print(f"Predicted class: {label_str} (conf={conf_val*100:.2f}%)")

        # IG
        ig_attr = explain_integrated_gradients(classifier, input_img, class_id)
        ig_path = os.path.join(args.output_dir, f"integrated_gradients_{i+1}.png")
        visualize_attribution_map(preprocessed[i], ig_attr, ig_path,
                                  title=f"Integrated Gradients: {label_str} ({conf_val*100:.2f}%)")

        # Grad-CAM
        cam_attr = explain_gradcam(gradcam, input_img, class_id)
        cam_path = os.path.join(args.output_dir, f"gradcam_{i+1}.png")
        visualize_gradcam(preprocessed[i], cam_attr, cam_path,
                          title=f"Grad-CAM: {label_str} ({conf_val*100:.2f}%)")

    print("\nEvaluation done. Heatmaps & attributions saved.")

if __name__ == "__main__":
    main()