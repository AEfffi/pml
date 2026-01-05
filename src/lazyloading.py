import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms
import torch
from torchvision.datasets import MNIST

def show(x,outfile=None,nrow=8,visualization='grid'):
    x = torchvision.utils.make_grid(x,nrow=nrow)
    x = x.numpy()
    figure = plt.figure(figsize=(11,11))
    plt.imshow(np.transpose(x,(1,2,0)))
    plt.axis("off")
    if outfile is not None:
        plt.savefig(outfile, bbox_inches='tight',dpi=figure.dpi)
    plt.show()


def load_data(dataset='cifar10',transform=transforms.ToTensor(),batch_size=1,device='cpu'):

    def unpickle(file):
        with open(file, 'rb') as f:
            return pickle.load(f, encoding='bytes')
    
    def load_mnist_images(file):
        with open(file, 'rb') as f:
            # Lesen Sie die ersten 16 Bytes für den Header
            magic, num, rows, cols = np.frombuffer(f.read(16), dtype='>i4')
            # Laden Sie die restlichen Daten und formen Sie sie in die richtige Struktur um
            images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
            return images    

    size = 32
    # File paths for all batches (training and test)
    if dataset == 'cifar10':
        batch_files =[os.path.join('../../../tmp/cifar-10-batches-py', f"data_batch_{i}") for i in range(1, 6)]
        test_file = os.path.join('../../space/datasets/cifar-10-batches-py', "test_batch")
        key = b'data'
    elif dataset == 'imagenet32':
        batch_files = [os.path.join('../../../tmp/flowmatching_imagenet32', f"train_data_batch_{i}") for i in range(1, 11)]
        test_file = os.path.join('../../space/datasets/flowmatching_imagenet32', "test_batch")
        key = 'data'
    elif dataset == 'imagenet64':
        batch_files = [os.path.join('../../space/datasets/flowmatching_imagenet64', f"train_data_batch_{i}") for i in range(1, 11)]
        test_file = os.path.join('../../space/datasets/flowmatching_imagenet64', "test_batch")
        size = 64
        key = 'data'
    elif dataset == 'mnist':
        batch_files = [os.path.join('../../../tmp/flowmatching_mnist', "train-images-idx3-ubyte")]
        test_file = os.path.join('../../space/datasets/flowmatching_mnist', "t10k-images-idx3-ubyte")
        size = 28
        key = None


    else:
        return None,None

    # Yield data lazily from each batch file
 #   def train_generator():
 #       for batch_file in batch_files:
 #           if not os.path.exists(batch_file):
 #               continue
 #           batch_data = unpickle(batch_file)
 #           train_images = batch_data[key].reshape(-1, 3, size, size).transpose(0, 2, 3, 1)
 #           np.random.shuffle(train_images)
 #           batch = []
 #           for img in train_images:
 #               batch.append(transform(np.array(img)).to(device))
 #               if len(batch) == batch_size:
 #                   yield torch.stack(batch)
 #                   batch = []
 #           if batch:
 #               yield torch.stack(batch)

    def train_generator():
        for batch_file in batch_files:
            if not os.path.exists(batch_file):
                continue
            if dataset == 'mnist':
                train_images = load_mnist_images(batch_file).copy()
            else:
                batch_data = unpickle(batch_file)
                train_images = batch_data[key].reshape(-1, 3, size, size).transpose(0, 2, 3, 1)
            np.random.shuffle(train_images)
            batch = []
            for img in train_images:
                if dataset == 'mnist':
                    img = np.array(img).squeeze()  # Remove single channel dimension
                batch.append(transform(img).to(device))
                if len(batch) == batch_size:
                    yield torch.stack(batch)
                    batch = []
            if batch:
                yield torch.stack(batch)

    def test_generator():
        if dataset == 'mnist':
            test_images = load_mnist_images(test_file)
        else:
            test_data = unpickle(test_file)
            test_images = test_data[key].reshape(-1, 3, size, size).transpose(0, 2, 3, 1)
        batch = []
        for img in test_images:
            if dataset == 'mnist':
                img = np.array(img).squeeze()  # Remove single channel dimension
            batch.append(transform(img).to(device))
            if len(batch) == batch_size:
                yield torch.stack(batch)
                batch = []
        if batch:
            yield torch.stack(batch)



    return train_generator(),test_generator()


#    def test_generator():
#        test_data = unpickle(test_file)
#        test_images = test_data[key].reshape(-1, 3, size, size).transpose(0, 2, 3, 1)
#        batch = []
#        for img in test_images:
#            batch.append(transform(np.array(img)).to(device))
#            if len(batch) == batch_size:
#                yield torch.stack(batch)
#                batch = []
#        if batch:
#            yield torch.stack(batch)
#
#    return train_generator(),test_generator()

if __name__ == '__main__':
    transform = transforms.ToTensor()
    datasets = ['cifar10','imagenet32','imagenet64','mnist']

    for dataset in datasets:
        loader, tester = load_data(dataset, transform)
        images = []
        index = 0
        for image in loader:
            images.append(image[0])
            index = index + 1
            if index == 64:
                break
        show(images, outfile= dataset + '.png', nrow=16)