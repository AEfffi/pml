import torch
import lazyloading
import torchvision
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torchvision.utils import save_image

parser = argparse.ArgumentParser()
parser.add_argument("-model","--model", help="name of the model",dest="model",type=str)
parser.add_argument("-steps", "--steps", help="Number of Steps",dest="steps", type=int,default=20)
parser.add_argument("-output_dir", "--output_dir", help="output directory", 
dest=output_directory, type=str, default='./dataset_cifar')


def step_midpoint(model,xt,t_start,t_end):
    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt, t_start), t_start + (t_end - t_start) / 2)

def step_euler(model,xt,t_start,t_end):
    return xt + (t_end - t_start) * model(xt,t_start)

if __name__ == '__main__': 
    transform = torchvision.transforms.ToTensor()
    args = parser.parse_args()
    model = torch.load(args.model)
    dataset= 'cifar10'
    if(torch.cuda.is_available):
        device = 'cuda'
    else:
        device = 'cpu'
    loader, _ = lazyloading.load_data(dataset,transform,batch_size=16, device=device)
    images = []
    j = 0
    with torch.no_grad():
        for item in loader:
            if j == 16:
                break
            x0 = torch.randn_like(item)
            for i in range(args.steps):
                x0 = step_euler(model,x0,torch.tensor(i*(1/args.steps)).to(device).view(-1, 1, 1, 1).expand(item.shape[0],1,1,1),torch.tensor((i+1)*(1/args.steps)).to(device).view(-1, 1, 1, 1).expand(item.shape[0],1,1,1))
            img = x0[0].detach().cpu()
            images.append(img)
            # save image to folder
            # save_image(img, os.path.join(output_dir, f'generated_image_{j}.png'))
            j = j + 1
        grid = torchvision.utils.make_grid(images).numpy()
        plt.imshow(np.transpose(grid,(1,2,0)))
        plt.axis("off")
        plt.savefig(f'images_{args.model}_{args.steps}.png')
        plt.show()