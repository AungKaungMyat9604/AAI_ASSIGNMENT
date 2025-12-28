"""
Simple Diffusion Model for Image Generation
Based on: Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
Simplified implementation for educational purposes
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
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timesteps"""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class SimpleUNet(nn.Module):
    """Simple U-Net architecture for diffusion model"""
    
    def __init__(self, img_size=32, nc=3, time_emb_dim=32):
        super(SimpleUNet, self).__init__()
        self.time_emb_dim = time_emb_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # Encoder
        self.enc1 = self._make_layer(nc, 64)
        self.enc2 = self._make_layer(64, 128)
        self.enc3 = self._make_layer(128, 256)
        
        # Bottleneck
        self.bottleneck = self._make_layer(256, 512)
        
        # Decoder
        self.dec3 = self._make_layer(512 + 256, 256)
        self.dec2 = self._make_layer(256 + 128, 128)
        self.dec1 = self._make_layer(128 + 64, 64)
        
        # Output
        self.final = nn.Conv2d(64, nc, kernel_size=3, padding=1)
        
        # Time embedding projection
        self.time_proj = nn.Linear(time_emb_dim, 64)
    
    def _make_layer(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, timestep):
        # Time embedding
        t = self.time_mlp(timestep)
        t = self.time_proj(t)
        t = t.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        
        # Encoder
        e1 = self.enc1(x)
        e1 = e1 + t  # Add time embedding
        p1 = nn.functional.max_pool2d(e1, 2)
        
        e2 = self.enc2(p1)
        e2 = e2 + t
        p2 = nn.functional.max_pool2d(e2, 2)
        
        e3 = self.enc3(p2)
        e3 = e3 + t
        p3 = nn.functional.max_pool2d(e3, 2)
        
        # Bottleneck
        b = self.bottleneck(p3)
        b = b + t
        
        # Decoder
        d3 = nn.functional.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = nn.functional.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = nn.functional.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Output
        out = self.final(d1)
        return out


class DiffusionModel:
    """Diffusion Model Trainer"""
    
    def __init__(self, device, img_size=32, nc=3, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.device = device
        self.timesteps = timesteps
        self.img_size = img_size
        
        # Linear noise schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Model
        self.model = SimpleUNet(img_size=img_size, nc=nc).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
    
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion process: add noise to images"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, x, t):
        """Reverse diffusion process: denoise images"""
        # Predict noise
        noise_pred = self.model(x, t)
        
        # Get alpha and beta values
        alpha_t = self.alphas[t].reshape(-1, 1, 1, 1)
        beta_t = self.betas[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        # Predict x_0
        pred_x_start = (x - sqrt_one_minus_alphas_cumprod_t * noise_pred) / self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        # Sample from posterior
        posterior_mean = (1.0 / torch.sqrt(alpha_t)) * (x - beta_t * noise_pred / sqrt_one_minus_alphas_cumprod_t)
        
        if t[0] == 0:
            return posterior_mean
        else:
            posterior_variance = beta_t
            noise = torch.randn_like(x)
            return posterior_mean + torch.sqrt(posterior_variance) * noise
    
    def p_sample_loop(self, shape):
        """Generate samples by iteratively denoising"""
        # Start from pure noise
        img = torch.randn(shape, device=self.device)
        
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            img = self.p_sample(img, t)
        
        return img
    
    def train_step(self, x_start):
        """Perform one training step"""
        batch_size = x_start.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()
        
        # Sample noise
        noise = torch.randn_like(x_start)
        
        # Add noise to images
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        noise_pred = self.model(x_noisy, t)
        
        # Compute loss
        loss = nn.functional.mse_loss(noise_pred, noise)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def generate_samples(self, num_samples=16):
        """Generate image samples"""
        self.model.eval()
        with torch.no_grad():
            shape = (num_samples, 3, self.img_size, self.img_size) if self.img_size == 32 else (num_samples, 1, self.img_size, self.img_size)
            samples = self.p_sample_loop(shape)
        self.model.train()
        return samples
    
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


def train_diffusion(dataset='CIFAR10', epochs=50, batch_size=64, timesteps=1000, save_dir='results'):
    """Train Diffusion Model"""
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
    diffusion = DiffusionModel(device, img_size=img_size, nc=nc, timesteps=timesteps)
    
    # Training loop
    print("Starting training...")
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        for i, (data, _) in enumerate(dataloader):
            data = data.to(device)
            
            loss = diffusion.train_step(data)
            epoch_loss += loss
            
            if i % 100 == 0:
                print(f'[{epoch}/{epochs}][{i}/{len(dataloader)}] Loss: {loss:.4f}')
        
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        
        # Save generated images
        if (epoch + 1) % 10 == 0:
            fake_images = diffusion.generate_samples(num_samples=16)
            save_image_grid(fake_images, f'{save_dir}/diffusion_epoch_{epoch+1}.png', normalize=True)
            diffusion.save_model(f'{save_dir}/diffusion_epoch_{epoch+1}.pth')
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Diffusion Model Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(f'{save_dir}/diffusion_training_loss.png')
    plt.close()
    
    print("Training completed!")
    return diffusion


def save_image_grid(images, path, nrow=4, normalize=False):
    """Save a grid of images"""
    from torchvision.utils import save_image, make_grid
    
    if normalize:
        images = (images + 1) / 2.0  # Denormalize from [-1, 1] to [0, 1]
    
    grid = make_grid(images, nrow=nrow, normalize=False)
    save_image(grid, path)


if __name__ == '__main__':
    # Train on CIFAR-10 (note: diffusion models require more epochs)
    train_diffusion(dataset='CIFAR10', epochs=100, batch_size=64, timesteps=1000)


