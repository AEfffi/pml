import torch.nn as nn
import torch
import torch.utils.data
import torchvision.transforms
from tqdm import tqdm
from typing import Callable
import lazyloading
import standard_unet
import numpy as np
import matplotlib.pyplot as plt
import unet

def training_loop(model: nn.Module, optimizer: torch.optim.Optimizer,loss_fn, n_epochs,device):
    losses = []
    for e in tqdm(range(n_epochs)):
        dataloader, _ = lazyloading.load_data('cifar10', transform, batch_size=2, device=device)
        #losses = []
        for item in tqdm(dataloader):
            optimizer.zero_grad()
            t = torch.rand(1)
            x0 = torch.randn_like(item)
            xt = calculate_xt(x0,item,t.item())
            loss = loss_fn(model(xt,t),(item-x0))
            loss.backward()
            optimizer.step()
    #return losses


def calculate_xt(x0:torch.Tensor,x1:torch.Tensor,t):
    mu_t = x1 * t  # Example mean function
    sigma_t = 1 - (1 - 0.01) * t
    return (1-t)*x0 + t*x1

def step(model,xt,t_start,t_end):
    #t_channel = t_start.view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))
    #xt_expanded = torch.cat([xt, t_channel], dim=1)
    term = (t_start + (t_end - t_start) / 2).view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))

    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt,t_start),(t_end - t_start) / 2)

if __name__ == '__main__':
    if(torch.cuda.is_available):
        device = 'cuda'
    else:
        device = 'cpu'
    transform = torchvision.transforms.ToTensor()
    #model = standard_unet.StandardUNet(in_channels=4,out_channels=3).cuda()
    model = unet.Model(3,3,1,16)
    optimizer = torch.optim.Adam(model.parameters())
    loss_fn = nn.MSELoss()
    loader, _ = lazyloading.load_data('cifar10',transform,batch_size=64, device=device)

    training_loop(model, optimizer, loss_fn, 1,device)
    images = []
    j = 0
    for item in loader:
        if j == 16:
            break
        x0 = torch.randn_like(item)
        for i in range(20):
            x0 = step(model,x0,torch.tensor(i*(1/20)),torch.tensor((i+1)*(1/20)))
        img = x0[0].detach().cpu()
        images.append(img)
        j = j + 1
    grid = torchvision.utils.make_grid(images).numpy()
    plt.imshow(np.transpose(grid,(1,2,0)))
    plt.axis("off")
    plt.savefig('test_cpu.png')
    plt.show()
    #torch.save(model,"model_with_t")