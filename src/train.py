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
import datetime as dt
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import csv

def training_loop(model: nn.Module, optimizer: torch.optim.Optimizer,loss_fn, n_epochs,device,dataset,scheduler):
    epoch_losses = []
    for e in tqdm(range(n_epochs)):
        dataloader, _ = lazyloading.load_data(dataset, transform, batch_size=128, device=device)
        losses = []
        for item in tqdm(dataloader):
            optimizer.zero_grad()
            t = torch.rand(item.shape[0]).to(device) # change to MS2 every sample gets own t
            t = t.view(-1, 1, 1, 1)
            x0 = torch.randn_like(item).to(device)
            xt = calculate_xt(x0,item,t)
            loss = loss_fn(model(xt,t),(item- 0.999*x0))
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        print("mean loss: " + str(np.mean(losses)))
        epoch_losses.append(np.mean(losses))
        scheduler.step()
        if e % 100 == 0 and e != 0:
            torch.save(model, f'checkpoint{e}_{dataset}_from{n_epochs}_model')
    with open(f'model_losses_{dataset}_{n_epochs}.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        for entry in epoch_losses:
            writer.writerow([entry])
    return n_epochs, dataset
    #angepasst, kann später rausgenommen werden 


def calculate_xt(x0:torch.Tensor,x1:torch.Tensor,t):
    #mu_t = x1 * t  # Example mean function
    #sigma_t = 1 - (1 - 0.01) * t
    return (1-0.999*t)*x0 + t*x1

def step(model,xt,t_start,t_end):
    #t_channel = t_start.view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))
    #xt_expanded = torch.cat([xt, t_channel], dim=1)
    #term = (t_start + (t_end - t_start) / 2).view(1, 1, 1, 1).expand(xt.size(0), 1, xt.size(2), xt.size(3))

    #t = t_start + (t_end-t_start) / 2 
    #xt = xt + ((t_end-t_start)/2) * model(xt,t_start)

    return xt + (t_end - t_start) * model(xt + ((t_end - t_start) / 2) * model(xt,t_start),t_start + (t_end - t_start) / 2)

if __name__ == '__main__':
    ##ANPASSEN !!! 
    #imagenet32


    dataset= 'cifar10'#'imagenet32'
    epochs = 1000
    if(torch.cuda.is_available):
        device = 'cuda'
    else:
        device = 'cpu'
    transform = torchvision.transforms.ToTensor()
    #model = standard_unet.StandardUNet(in_channels=4,out_channels=3).cuda()
    #model = unet.Model(3,3,2,32).to(device)
    if(dataset=='mnist'):
        model = unet.Model(1,1,2,8).to(device)
    else:
        model = unet.Model(3,3,2,32).to(device)#ggf unet_MNIST 
    optimizer = torch.optim.Adam(model.parameters(),lr=0.005)#0.0005
    poly_scheduler = lr_scheduler.PolynomialLR(optimizer,total_iters=epochs)
    loss_fn = nn.MSELoss()
    loader, _ = lazyloading.load_data(dataset,transform,batch_size=16, device=device)

####EPOCHEN Anpassen 1000 statt 1 
    epoch, dataset_name = training_loop(model, optimizer, loss_fn, epochs,device, dataset,poly_scheduler) ##### 1000 statt 1
    datum = dt.date.today()
    #torch.save(model,"model_1k")
    torch.save(model,f'model_{epoch}_{dataset_name}_{datum}')
    images = []
    j = 0
    with torch.no_grad():
        for item in loader:
            if j == 16:
                break
            x0 = torch.randn_like(item)
            for i in range(20):
                x0 = step(model,x0,torch.tensor(i*(1/20)).to(device).view(-1, 1, 1, 1).expand(16,1,1,1),torch.tensor((i+1)*(1/20)).to(device).view(-1, 1, 1, 1).expand(16,1,1,1))
            img = x0[0].detach().cpu()
            images.append(img)
            j = j + 1
        grid = torchvision.utils.make_grid(images).numpy()
        plt.imshow(np.transpose(grid,(1,2,0)))
        plt.axis("off")
        #plt.savefig('model_1k.png')
        plt.savefig(f'model_{epoch}_{dataset_name}_{datum}.png')
        plt.show()