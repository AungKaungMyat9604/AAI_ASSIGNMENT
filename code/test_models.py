"""
Test script to load trained models and generate samples
Usage: python code/test_models.py --model dcgan --checkpoint results/dcgan/dcgan_epoch_50.pth
"""

import torch
import argparse
from torchvision.utils import save_image, make_grid
from dcgan import DCGAN
from vae import VAETrainer
from diffusion_model import DiffusionModel


def test_dcgan(checkpoint_path, num_samples=64, output_path='test_dcgan.png'):
    """Test DCGAN model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DCGAN from {checkpoint_path}")
    
    dcgan = DCGAN(device, nc=3, img_size=32)
    dcgan.load_model(checkpoint_path)
    
    print(f"Generating {num_samples} samples...")
    samples = dcgan.generate_samples(num_samples=num_samples)
    
    # Save grid
    grid = make_grid((samples + 1) / 2.0, nrow=8, normalize=False)
    save_image(grid, output_path)
    print(f"Saved to {output_path}")


def test_vae(checkpoint_path, num_samples=64, output_path='test_vae.png'):
    """Test VAE model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading VAE from {checkpoint_path}")
    
    vae = VAETrainer(device, img_size=32, nc=3, latent_dim=128)
    vae.load_model(checkpoint_path)
    
    print(f"Generating {num_samples} samples...")
    samples = vae.generate_samples(num_samples=num_samples)
    
    # Save grid
    grid = make_grid((samples + 1) / 2.0, nrow=8, normalize=False)
    save_image(grid, output_path)
    print(f"Saved to {output_path}")


def test_diffusion(checkpoint_path, num_samples=16, output_path='test_diffusion.png'):
    """Test Diffusion model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Diffusion Model from {checkpoint_path}")
    
    diffusion = DiffusionModel(device, img_size=32, nc=3)
    diffusion.load_model(checkpoint_path)
    
    print(f"Generating {num_samples} samples (this may take a while)...")
    samples = diffusion.generate_samples(num_samples=num_samples)
    
    # Save grid
    grid = make_grid((samples + 1) / 2.0, nrow=4, normalize=False)
    save_image(grid, output_path)
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Test trained image generation models')
    parser.add_argument('--model', type=str, choices=['dcgan', 'vae', 'diffusion'], 
                       required=True, help='Model type to test')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=64, 
                       help='Number of samples to generate')
    parser.add_argument('--output', type=str, default=None, 
                       help='Output image path')
    
    args = parser.parse_args()
    
    # Set default output path
    if args.output is None:
        args.output = f'test_{args.model}.png'
    
    # Test appropriate model
    if args.model == 'dcgan':
        test_dcgan(args.checkpoint, args.num_samples, args.output)
    elif args.model == 'vae':
        test_vae(args.checkpoint, args.num_samples, args.output)
    elif args.model == 'diffusion':
        test_diffusion(args.checkpoint, args.num_samples, args.output)


if __name__ == '__main__':
    main()

