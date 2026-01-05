import torch
import lazyloading
import torchvision
from torchmetrics.image.fid import FrechetInceptionDistance
import numpy as np
import argparse
import math
import random

parser = argparse.ArgumentParser()
parser.add_argument("-steps", "--steps", help="Number of Steps", dest="steps", type=int, default=20)
parser.add_argument("-models", "--models", help="list of models to evaluate", dest="models", default=[], nargs="+", type=str)
parser.add_argument("-dataset", "--dataset", help="chosen dataset", dest="dataset", type=str, default="cifar10")
parser.add_argument("-steptype", "--steptype", help="choose how the steps are taken: linear, log, random", dest="steptype", type=str, default="linear")

def step_midpoint(model, xt, t_start, t_end):
    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt, t_start), t_start + (t_end - t_start) / 2)

def step_euler(model, xt, t_start, t_end):
    return xt + (t_end - t_start) * model(xt, t_start)

if __name__ == '__main__': 
    args = parser.parse_args()
    print(args.models)
    for model_name in args.models:
        with torch.no_grad():
            # Modell laden
            model = torch.load(model_name).to('cuda')  # Stelle sicher, dass das Modell auf das richtige Gerät geladen wird
            model.eval()  # Setze das Modell in den Evaluationsmodus

            transform = torchvision.transforms.ToTensor()
            _, test_loader = lazyloading.load_data(args.dataset, transform, batch_size=128, device='cuda')

            generated_images_euler = []
            real_images = []
            j = 0
            for item in test_loader:
                x0_e = torch.randn_like(item).to('cuda')
                if args.steptype == "linear":
                    for i in range(args.steps):
                        t_start = (i * (1 / args.steps)).to('cuda').view(-1, 1, 1, 1)
                        t_end = ((i + 1) * (1 / args.steps)).to('cuda').view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                elif args.steptype == "log":
                    timesteps = [math.log(((i / args.steps) * 10) + 1, 11) for i in range(args.steps)]
                    for i in range(args.steps):
                        if i != args.steps - 1:
                            t_start = torch.tensor(timesteps[i]).to('cuda').view(-1, 1, 1, 1)
                            t_end = torch.tensor(timesteps[i+1]).to('cuda').view(-1, 1, 1, 1)
                        else:
                            t_start = torch.tensor(timesteps[i]).to('cuda').view(-1, 1, 1, 1)
                            t_end = torch.tensor(1).to('cuda').view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                elif args.steptype == "random":
                    timesteps = sorted([random.random() for _ in range(args.steps - 1)])
                    timesteps = [0.0] + timesteps + [1.0]
                    for i in range(args.steps):
                        t_start = torch.tensor(timesteps[i]).to('cuda').view(-1, 1, 1, 1)
                        t_end = torch.tensor(timesteps[i+1]).to('cuda').view(-1, 1, 1, 1)
                        x0_e = step_euler(model, x0_e, t_start, t_end)
                x0_e = x0_e.clamp(0, 1)

                generated_images_euler.append(x0_e.cpu())
                real_images.append(item.cpu())

                j += 1

            # Zusammenführen aller generierten und realen Bilder
            generated_images_euler = torch.cat(generated_images_euler, dim=0)
            real_images = torch.cat(real_images, dim=0)

            # FID-Berechnung
            fid_euler = FrechetInceptionDistance(feature=2048, normalize=True).cuda()
            
            # Batchweise aktualisieren
            batch_size = 500
            for i in range(0, generated_images_euler.size(0), batch_size):
                batch_gen = generated_images_euler[i:i+batch_size].to('cuda')
                batch_real = real_images[i:i+batch_size].to('cuda')
                fid_euler.update(batch_gen, real=False)
                fid_euler.update(batch_real, real=True)
            
            fid_score = fid_euler.compute().item()
            print(f"{model_name}: FID Score Euler ({args.steptype}): {fid_score}")