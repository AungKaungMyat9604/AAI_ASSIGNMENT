"""
Deep Convolutional Generative Adversarial Network (DCGAN)
Based on: Radford et al. "Unsupervised Representation Learning with Deep Convolutional GANs" (2015)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import MNIST, CIFAR10
import matplotlib.pyplot as plt
import numpy as np
import os


class Generator(nn.Module):
    """Generator network for DCGAN"""
    
    def __init__(self, nz=100, ngf=64, nc=3, img_size=32):
        super(Generator, self).__init__()
        self.nz = nz
        self.img_size = img_size
        
        # Calculate the size after upsampling
        if img_size == 32:
            self.main = nn.Sequential(
                # Input: Z (nz x 1 x 1)
                nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False),
                nn.BatchNorm2d(ngf * 4),
                nn.ReLU(True),
                # State: (ngf*4) x 4 x 4
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 2),
                nn.ReLU(True),
                # State: (ngf*2) x 8 x 8
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf),
                nn.ReLU(True),
                # State: (ngf) x 16 x 16
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
                nn.Tanh()
                # Output: (nc) x 32 x 32
            )
        elif img_size == 28:  # For MNIST
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False),
                nn.BatchNorm2d(ngf * 4),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 2),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf),
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
                nn.Tanh()
            )
    
    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    """Discriminator network for DCGAN"""
    
    def __init__(self, nc=3, ndf=64, img_size=32):
        super(Discriminator, self).__init__()
        
        if img_size == 32:
            self.main = nn.Sequential(
                # Input: (nc) x 32 x 32
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
                # State: (ndf) x 16 x 16
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                # State: (ndf*2) x 8 x 8
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                # State: (ndf*4) x 4 x 4
                nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
                nn.Sigmoid()
            )
        elif img_size == 28:  # For MNIST
            self.main = nn.Sequential(
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
                nn.Sigmoid()
            )
    
    def forward(self, input):
        return self.main(input).view(-1, 1).squeeze(1)


class DCGAN:
    """DCGAN Trainer"""
    
    def __init__(self, device, nz=100, ngf=64, ndf=64, nc=3, img_size=32, lr=0.0002, beta1=0.5):
        self.device = device
        self.nz = nz
        
        # Initialize networks
        self.netG = Generator(nz, ngf, nc, img_size).to(device)
        self.netD = Discriminator(nc, ndf, img_size).to(device)
        
        # Initialize weights
        self.netG.apply(self._weights_init)
        self.netD.apply(self._weights_init)
        
        # Setup optimizers
        self.optimizerG = optim.Adam(self.netG.parameters(), lr=lr, betas=(beta1, 0.999))
        self.optimizerD = optim.Adam(self.netD.parameters(), lr=lr, betas=(beta1, 0.999))
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Fixed noise for visualization
        self.fixed_noise = torch.randn(64, nz, 1, 1, device=device)
        
    def _weights_init(self, m):
        """Initialize weights"""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def train_step(self, real_data):
        """Perform one training step"""
        batch_size = real_data.size(0)
        real_label = torch.full((batch_size,), 1.0, dtype=torch.float, device=self.device)
        fake_label = torch.full((batch_size,), 0.0, dtype=torch.float, device=self.device)
        
        # Train Discriminator
        self.netD.zero_grad()
        
        # Real data
        output = self.netD(real_data)
        errD_real = self.criterion(output, real_label)
        errD_real.backward()
        D_x = output.mean().item()
        
        # Fake data
        noise = torch.randn(batch_size, self.nz, 1, 1, device=self.device)
        fake = self.netG(noise)
        output = self.netD(fake.detach())
        errD_fake = self.criterion(output, fake_label)
        errD_fake.backward()
        D_G_z1 = output.mean().item()
        
        errD = errD_real + errD_fake
        self.optimizerD.step()
        
        # Train Generator
        self.netG.zero_grad()
        output = self.netD(fake)
        errG = self.criterion(output, real_label)
        errG.backward()
        D_G_z2 = output.mean().item()
        self.optimizerG.step()
        
        return errD.item(), errG.item(), D_x, D_G_z1, D_G_z2
    
    def generate_samples(self, num_samples=64, noise=None):
        """Generate image samples"""
        self.netG.eval()
        with torch.no_grad():
            if noise is None:
                noise = torch.randn(num_samples, self.nz, 1, 1, device=self.device)
            fake = self.netG(noise)
        self.netG.train()
        return fake
    
    def save_model(self, path):
        """Save model checkpoints"""
        torch.save({
            'generator': self.netG.state_dict(),
            'discriminator': self.netD.state_dict(),
            'optimizerG': self.optimizerG.state_dict(),
            'optimizerD': self.optimizerD.state_dict(),
        }, path)
    
    def load_model(self, path):
        """Load model checkpoints"""
        checkpoint = torch.load(path, map_location=self.device)
        self.netG.load_state_dict(checkpoint['generator'])
        self.netD.load_state_dict(checkpoint['discriminator'])
        self.optimizerG.load_state_dict(checkpoint['optimizerG'])
        self.optimizerD.load_state_dict(checkpoint['optimizerD'])


def train_dcgan(dataset='CIFAR10', epochs=50, batch_size=128, save_dir='results'):
    """Train DCGAN model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Load dataset
    if dataset == 'CIFAR10':
        transform = transforms.Compose([
            transforms.Resize(32),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
        nc = 3
        img_size = 32
    elif dataset == 'MNIST':
        transform = transforms.Compose([
            transforms.Resize(28),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
        nc = 1
        img_size = 28
    
    dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # Initialize model
    dcgan = DCGAN(device, nc=nc, img_size=img_size)
    
    # Training loop
    print("Starting training...")
    G_losses = []
    D_losses = []
    
    for epoch in range(epochs):
        for i, data in enumerate(dataloader):
            real_data = data[0].to(device)
            
            errD, errG, D_x, D_G_z1, D_G_z2 = dcgan.train_step(real_data)
            
            G_losses.append(errG)
            D_losses.append(errD)
            
            if i % 100 == 0:
                print(f'[{epoch}/{epochs}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD:.4f} Loss_G: {errG:.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}')
        
        # Save generated images
        if (epoch + 1) % 5 == 0:
            fake_images = dcgan.generate_samples()
            save_image_grid(fake_images, f'{save_dir}/epoch_{epoch+1}.png', normalize=True)
            dcgan.save_model(f'{save_dir}/dcgan_epoch_{epoch+1}.pth')
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(G_losses, label='Generator Loss')
    plt.plot(D_losses, label='Discriminator Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('DCGAN Training Losses')
    plt.savefig(f'{save_dir}/training_losses.png')
    plt.close()
    
    print("Training completed!")
    return dcgan


def save_image_grid(images, path, nrow=8, normalize=False):
    """Save a grid of images"""
    from torchvision.utils import save_image, make_grid
    
    if normalize:
        images = (images + 1) / 2.0  # Denormalize from [-1, 1] to [0, 1]
    
    grid = make_grid(images, nrow=nrow, normalize=False)
    save_image(grid, path)


if __name__ == '__main__':
    # Train on CIFAR-10
    train_dcgan(dataset='CIFAR10', epochs=50, batch_size=128)


