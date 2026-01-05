import torch
import lazyloading
import torchvision
from torchmetrics.image.fid import FrechetInceptionDistance
import numpy as np
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-steps", "--steps", help="Number of Steps",dest="steps", type=int)

def step_midpoint(model,xt,t_start,t_end):
    t_channel = t_start.view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))
    xt_expanded = torch.cat([xt, t_channel], dim=1)
    term = (t_start + (t_end - t_start) / 2).view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))
    return xt + (t_end - t_start) * model(torch.cat([xt + model(xt_expanded) *(t_end - t_start) / 2,term],dim=1))

def step_euler(model,xt,t_start,t_end):
    t_channel = t_start.view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))
    xt_expanded = torch.cat([xt, t_channel], dim=1)
    return xt + model(xt_expanded)*(t_end - t_start)

if __name__ == '__main__': 
    args = parser.parse_args()
    args.steps
    with torch.no_grad():
        model = torch.load("model")
        transform = torchvision.transforms.ToTensor()
        _, test_loader = lazyloading.load_data('cifar10',transform,batch_size=1, device='cuda')
        images = []
        real_images = []
        j = 0
        for item in test_loader:
            if j == 20:
                break
            real_images.append(item[0])
            x0 = torch.randn_like(item)
            for i in range(args.steps):
                x0 = step_midpoint(model,x0,torch.tensor(i*(1/args.steps)).cuda(),torch.tensor((i+1)*(1/args.steps)).cuda())
            img = x0[0]
            #img = F.normalize(img)
            images.append(img)
            j = j+1
        print(f"Memory Cached: {torch.cuda.memory_reserved() / 1e6} MB")
        print(f"Memory Allocated: {torch.cuda.memory_allocated() / 1e6} MB")
        torch.cuda.empty_cache()
        print(f"Memory Cached: {torch.cuda.memory_reserved() / 1e6} MB")
        print("checkpoint")
        images = torch.stack(images)
        real_images= torch.stack(real_images)
        results = []
        for i in range(0, images.size(0), 500):
            batch = images[i:i+500]
            real_batch = real_images[i:i+500]
            evaluator = FrechetInceptionDistance(feature=192,normalize=True).cuda()
            evaluator.update(batch,False)
            evaluator.update(real_batch,True)
            results.append(evaluator.compute().item())
            print(results)
        print(np.mean(results))
