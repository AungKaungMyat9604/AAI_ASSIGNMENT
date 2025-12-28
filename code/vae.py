"""
Variational Autoencoder (VAE) for Image Generation
Based on: Kingma & Welling "Auto-Encoding Variational Bayes" (2013)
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


class VAE(nn.Module):
    """Variational Autoencoder"""
    
    def __init__(self, img_size=32, nc=3, latent_dim=128, hidden_dim=256):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.nc = nc
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(nc, 32, 4, 2, 1),  # 32x32 -> 16x16
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),  # 8x8 -> 4x4
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Calculate flattened size
        self.flatten_size = 128 * (img_size // 8) * (img_size // 8)
        
        # Latent space
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        # Decoder
        self.fc_decode = nn.Linear(latent_dim, self.flatten_size)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(32, nc, 4, 2, 1),  # 16x16 -> 32x32
            nn.Tanh()
        )
    
    def encode(self, x):
        """Encode input to latent space"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode from latent space"""
        h = self.fc_decode(z)
        h = h.view(-1, 128, self.img_size // 8, self.img_size // 8)
        return self.decoder(h)
    
    def forward(self, x):
        """Forward pass"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """VAE loss function (reconstruction + KL divergence)"""
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    
    # KL divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


class VAETrainer:
    """VAE Trainer"""
    
    def __init__(self, device, img_size=32, nc=3, latent_dim=128, lr=0.001):
        self.device = device
        self.model = VAE(img_size=img_size, nc=nc, latent_dim=latent_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.latent_dim = latent_dim
    
    def train_step(self, data):
        """Perform one training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        recon, mu, logvar = self.model(data)
        loss, recon_loss, kl_loss = vae_loss(recon, data, mu, logvar)
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item(), recon_loss.item(), kl_loss.item()
    
    def generate_samples(self, num_samples=64, z=None):
        """Generate image samples"""
        self.model.eval()
        with torch.no_grad():
            if z is None:
                z = torch.randn(num_samples, self.latent_dim, device=self.device)
            samples = self.model.decode(z)
        self.model.train()
        return samples
    
    def reconstruct(self, x):
        """Reconstruct input images"""
        self.model.eval()
        with torch.no_grad():
            recon, _, _ = self.model(x)
        self.model.train()
        return recon
    
    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


def train_vae(dataset='CIFAR10', epochs=50, batch_size=128, latent_dim=128, save_dir='results'):
    """Train VAE model"""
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
    trainer = VAETrainer(device, img_size=img_size, nc=nc, latent_dim=latent_dim)
    
    # Training loop
    print("Starting training...")
    losses = []
    recon_losses = []
    kl_losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        epoch_recon = 0
        epoch_kl = 0
        
        for i, (data, _) in enumerate(dataloader):
            data = data.to(device)
            
            loss, recon_loss, kl_loss = trainer.train_step(data)
            
            epoch_loss += loss
            epoch_recon += recon_loss
            epoch_kl += kl_loss
            
            if i % 100 == 0:
                print(f'[{epoch}/{epochs}][{i}/{len(dataloader)}] '
                      f'Loss: {loss:.4f} Recon: {recon_loss:.4f} KL: {kl_loss:.4f}')
        
        avg_loss = epoch_loss / len(dataloader)
        avg_recon = epoch_recon / len(dataloader)
        avg_kl = epoch_kl / len(dataloader)
        
        losses.append(avg_loss)
        recon_losses.append(avg_recon)
        kl_losses.append(avg_kl)
        
        # Save generated images
        if (epoch + 1) % 5 == 0:
            fake_images = trainer.generate_samples()
            save_image_grid(fake_images, f'{save_dir}/vae_epoch_{epoch+1}.png', normalize=True)
            trainer.save_model(f'{save_dir}/vae_epoch_{epoch+1}.pth')
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(losses)
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 3, 2)
    plt.plot(recon_losses)
    plt.title('Reconstruction Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 3, 3)
    plt.plot(kl_losses)
    plt.title('KL Divergence Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/vae_training_losses.png')
    plt.close()
    
    print("Training completed!")
    return trainer


def save_image_grid(images, path, nrow=8, normalize=False):
    """Save a grid of images"""
    from torchvision.utils import save_image, make_grid
    
    if normalize:
        images = (images + 1) / 2.0  # Denormalize from [-1, 1] to [0, 1]
    
    grid = make_grid(images, nrow=nrow, normalize=False)
    save_image(grid, path)


if __name__ == '__main__':
    # Train on CIFAR-10
    train_vae(dataset='CIFAR10', epochs=50, batch_size=128, latent_dim=128)


