import torch
import lazyloading
import torchvision
from torchmetrics.image.fid import FrechetInceptionDistance
import numpy as np
import argparse
import math
import random
parser = argparse.ArgumentParser()
parser.add_argument("-steps", "--steps", help="Number of Steps",dest="steps", type=int,default=20)
parser.add_argument("-models","--models", help="list of models to evaluate",dest="models",default=[],nargs="+",type=str)
parser.add_argument("-dataset","--dataset", help="chosen dataset",dest="dataset",type=str,default="cifar10")
parser.add_argument("-steptype","--steptype",help="choose how the steps are taken: linear, log, random",dest="steptype",type=str,default="linear")

def step_midpoint(model,xt,t_start,t_end):
    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt, t_start), t_start + (t_end - t_start) / 2)

def step_euler(model,xt,t_start,t_end):
    return xt + (t_end - t_start) * model(xt,t_start)

if __name__ == '__main__': 
    args = parser.parse_args()
    print(args.models)
    for model_name in args.models:
        with torch.no_grad():
            model = torch.load(model_name)
            transform = torchvision.transforms.ToTensor()
            test_loader, _ = lazyloading.load_data('cifar10',transform,batch_size=128, device='cuda')
            images = []
            real_images = []
            j = 0
            for item in test_loader:
                x0 = torch.randn_like(item)
                x0_e = x0
                if args.steptype == "linear":
                    for i in range(args.steps):
                        x0 = step_midpoint(model,x0,torch.tensor(i*(1/args.steps)).cuda().view(-1, 1, 1, 1).expand(item.shape[0],1,1,1),torch.tensor((i+1)*(1/args.steps)).cuda().view(-1, 1, 1, 1).expand(item.shape[0],1,1,1))
                        x0_e = step_euler(model,x0_e,torch.tensor(i*(1/args.steps)).cuda().view(-1, 1, 1, 1).expand(item.shape[0],1,1,1),torch.tensor((i+1)*(1/args.steps)).cuda().view(-1, 1, 1, 1).expand(item.shape[0],1,1,1))
                elif args.steptype == "log":
                    timesteps = [math.log(((i/args.steps)*10)+1,11) for i in range(args.steps)]
                    for i in range(args.steps):
                        if i != args.steps - 1:
                            x0 = step_midpoint(model,x0,torch.tensor(timesteps[i]).cuda(),torch.tensor(timesteps[i+1]).cuda())
                            x0_e = step_euler(model,x0_e,torch.tensor(timesteps[i]).cuda(),torch.tensor(timesteps[i+1]).cuda())
                        else:
                            x0 = step_midpoint(model,x0,torch.tensor(timesteps[i]).cuda(),torch.tensor(1).cuda())
                            x0_e = step_euler(model,x0_e,torch.tensor(timesteps[i]).cuda(),torch.tensor(1).cuda())
                elif args.steptype == "random":
                    timesteps = [torch.rand(1).item() for i in range(args.steps - 1)]
                    timesteps.sort()
                    for i in range(args.steps-1):
                        if i == 0:
                            x0 = step_midpoint(model,x0,torch.tensor(0).cuda(),torch.tensor(timesteps[i]).cuda())
                            x0_e = step_euler(model,x0_e,torch.tensor(0).cuda(),torch.tensor(timesteps[i]).cuda())
                        elif i != args.steps - 2:
                            x0 = step_midpoint(model,x0,torch.tensor(timesteps[i]).cuda(),torch.tensor(timesteps[i+1]).cuda())
                            x0_e = step_euler(model,x0_e,torch.tensor(timesteps[i]).cuda(),torch.tensor(timesteps[i+1]).cuda())
                        else:
                            x0 = step_midpoint(model,x0,torch.tensor(timesteps[i]).cuda(),torch.tensor(1).cuda())
                            x0_e = step_euler(model,x0_e,torch.tensor(timesteps[i]).cuda(),torch.tensor(1).cuda())
                x0 = x0.clamp(0,1)
                x0_e = x0_e.clamp(0,1)
                if j == 0:
                    images = x0
                    images_euler = x0_e
                    real_images = item
                else:
                    images = torch.cat([images,x0],dim=0)
                    images_euler = torch.cat([images_euler,x0_e],dim=0)
                    real_images = torch.cat([real_images,item],dim=0)
                j = j+1
            #print(f"Memory Cached: {torch.cuda.memory_reserved() / 1e6} MB")
            #print(f"Memory Allocated: {torch.cuda.memory_allocated() / 1e6} MB")
            torch.cuda.empty_cache()
            #print(f"Memory Cached: {torch.cuda.memory_reserved() / 1e6} MB")
            #print("checkpoint")
            #images = torch.stack(images)
            #real_images= torch.stack(real_images)
            
            evaluator = FrechetInceptionDistance(feature=2048,normalize=True).cuda()
            for i in range(0, images.size(0), 500):
                batch = images[i:i+500]
                real_batch = real_images[i:i+500]
                evaluator.update(batch,False)
                evaluator.update(real_batch,True)
                #print(results)
            print(model_name + ": FID Score Midpoint: "+ args.steptype + " steptype: " + str(evaluator.compute().item()))
            evaluator = FrechetInceptionDistance(feature=2048,normalize=True).cuda()
            for i in range(0, images.size(0), 500):
                batch = images_euler[i:i+500]
                real_batch = real_images[i:i+500]
                evaluator.update(batch,False)
                evaluator.update(real_batch,True)
            print(model_name + ": FID Score Euler: "+ args.steptype + " steptype: " + str(evaluator.compute().item()))

