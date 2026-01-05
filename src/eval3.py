import torch
import lazyloading
import torchvision
from torchmetrics.image.fid import FrechetInceptionDistance
import numpy as np
import argparse
import math
import random
from unet_attention import Model  # Stellen Sie sicher, dass das Modul korrekt benannt ist

# Argumente für das Skript definieren
parser = argparse.ArgumentParser(description="Evaluierung von Modellen mit FID-Score")
parser.add_argument("-steps", "--steps", help="Anzahl der Schritte", dest="steps", type=int, default=20)
parser.add_argument("-models", "--models", help="Liste der zu bewertenden Modelle", dest="models", default=[], nargs="+", type=str)
parser.add_argument("-dataset", "--dataset", help="Ausgewähltes Dataset", dest="dataset", type=str, default="cifar10")
parser.add_argument("-steptype", "--steptype", help="Wahl der Schrittart: linear, log, random", dest="steptype", type=str, default="linear")

def step_midpoint(model, xt, t_start, t_end):
    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt, t_start), t_start + (t_end - t_start) / 2)

def step_euler(model, xt, t_start, t_end):
    return xt + (t_end - t_start) * model(xt, t_start)

if __name__ == '__main__':
    args = parser.parse_args()
    print("Zu evaluierende Modelle:", args.models)
    
    # Bestimmen des verwendeten Geräts (GPU oder CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Verwendetes Gerät: {device}")

    for model_name in args.models:
        with torch.no_grad():
            # Modell laden
            try:
                model = torch.load(model_name, map_location=device)
                model.to(device)
                model.eval()  # Modell in den Evaluationsmodus setzen
                print(f"Modell {model_name} erfolgreich geladen und auf {device} verschoben.")
            except Exception as e:
                print(f"Fehler beim Laden des Modells {model_name}: {e}")
                continue

            # Daten vorbereiten
            transform = torchvision.transforms.ToTensor()
            try:
                _, test_loader = lazyloading.load_data(args.dataset, transform, batch_size=128, device=device)
                print(f"Daten für Dataset {args.dataset} erfolgreich geladen.")
            except Exception as e:
                print(f"Fehler beim Laden der Daten für Dataset {args.dataset}: {e}")
                continue

            generated_images_euler = []
            real_images = []
            j = 0
            for item in test_loader:
                x0_e = torch.randn_like(item).to(device)
                
                if args.steptype == "linear":
                    for i in range(args.steps):
                        # Korrektur: float zu Tensor konvertieren
                        t_start = torch.tensor(i * (1 / args.steps), dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        t_end = torch.tensor((i + 1) * (1 / args.steps), dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                elif args.steptype == "log":
                    timesteps = [math.log(((i / args.steps) * 10) + 1, 11) for i in range(args.steps)]
                    for i in range(args.steps):
                        if i != args.steps - 1:
                            t_start = torch.tensor(timesteps[i], dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                            t_end = torch.tensor(timesteps[i+1], dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        else:
                            t_start = torch.tensor(timesteps[i], dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                            t_end = torch.tensor(1.0, dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                elif args.steptype == "random":
                    timesteps = sorted([random.random() for _ in range(args.steps - 1)])
                    timesteps = [0.0] + timesteps + [1.0]
                    for i in range(args.steps):
                        t_start = torch.tensor(timesteps[i], dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        t_end = torch.tensor(timesteps[i+1], dtype=torch.float32).to(device).view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                x0_e = x0_e.clamp(0, 1)

                generated_images_euler.append(x0_e.cpu())
                real_images.append(item.cpu())

                j += 1

            # Zusammenführen aller generierten und realen Bilder
            generated_images_euler = torch.cat(generated_images_euler, dim=0)
            real_images = torch.cat(real_images, dim=0)

            # FID-Berechnung vorbereiten
            fid_euler = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

            # Batchweise FID aktualisieren
            batch_size = 500
            for i in range(0, generated_images_euler.size(0), batch_size):
                batch_gen = generated_images_euler[i:i+batch_size].to(device)
                batch_real = real_images[i:i+batch_size].to(device)
                fid_euler.update(batch_gen, real=False)
                fid_euler.update(batch_real, real=True)

            # FID-Score berechnen
            try:
                fid_score = fid_euler.compute().item()
                print(f"{model_name}: FID Score Euler ({args.steptype}): {fid_score}")
            except Exception as e:
                print(f"Fehler bei der Berechnung des FID-Scores für Modell {model_name}: {e}")