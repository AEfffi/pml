import torch.utils.data

def load_data(dataset='<dataset>',
              transformation=None,
              n_train=None, n_test=None,batch_size=1,num_workers=1):
    if dataset == 'cifar10':
        from torchvision.datasets import CIFAR10
        trainset = CIFAR10(root='../data', train=True,
                                        download=True, transform=transformation)
        valset = CIFAR10(root='../data', train=False,
                                        download=True, transform=transformation)
    
    elif dataset == 'imagenet32':
        import Imagenet
        trainset = Imagenet.Imagenet32(root='../data',train=True,transform=transformation)
        valset = Imagenet.Imagenet32(root='../data',train=False,transform=transformation)
    elif dataset == 'imagenet64':
        import Imagenet
        trainset = Imagenet.Imagenet64(root='../data',train=True,transform=transformation)
        valset = Imagenet.Imagenet64(root='../data',train=False,transform=transformation)

    elif dataset == 'mnist':
        from torchvision.datasets import MNIST
        trainset = MNIST(root='../data', train=True,
                        download=True, transform=transformation)
        valset = MNIST(root='../data', train=False,
                        download=True, transform=transformation)


    else:
        return None

    #EDITED     
    print(trainset.shape())
    print(trainset[0])
    
    return (torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                          shuffle=True, num_workers=num_workers),
            torch.utils.data.DataLoader(valset, batch_size=batch_size,
                                          shuffle=True, num_workers=num_workers))

def show(x, outfile=None):
    import matplotlib.pyplot as plt
    import numpy as np
    npimg = x.numpy()
    plt.imshow(np.transpose(npimg,(1,2,0)))
    plt.axis("off")
    if outfile is not None:
        plt.savefig(outfile)
    plt.show()