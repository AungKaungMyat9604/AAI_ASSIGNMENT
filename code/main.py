"""
Main script to run image generation experiments
Compares DCGAN, VAE, and Diffusion Models
"""

import torch
import argparse
from dcgan import train_dcgan, DCGAN
from vae import train_vae, VAETrainer
from diffusion_model import train_diffusion, DiffusionModel
from evaluation import evaluate_model
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10, MNIST
import torchvision.transforms as transforms


def main():
    parser = argparse.ArgumentParser(description='Image Generation Models Comparison')
    parser.add_argument('--model', type=str, choices=['dcgan', 'vae', 'diffusion', 'all'], 
                       default='all', help='Model to train')
    parser.add_argument('--dataset', type=str, choices=['CIFAR10', 'MNIST'], 
                       default='CIFAR10', help='Dataset to use')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate trained models')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Dataset setup
    if args.dataset == 'CIFAR10':
        transform = transforms.Compose([
            transforms.Resize(32),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
        nc = 3
        img_size = 32
    else:
        transform = transforms.Compose([
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
        nc = 1
        img_size = 28
    
    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    
    # Train models
    if args.model == 'dcgan' or args.model == 'all':
        print("\n" + "="*50)
        print("Training DCGAN")
        print("="*50)
        dcgan = train_dcgan(dataset=args.dataset, epochs=args.epochs, 
                           batch_size=args.batch_size, save_dir='results/dcgan')
        
        if args.evaluate:
            evaluate_model(dcgan, dataloader, device, model_type='dcgan')
    
    if args.model == 'vae' or args.model == 'all':
        print("\n" + "="*50)
        print("Training VAE")
        print("="*50)
        vae = train_vae(dataset=args.dataset, epochs=args.epochs, 
                       batch_size=args.batch_size, save_dir='results/vae')
        
        if args.evaluate:
            evaluate_model(vae, dataloader, device, model_type='vae')
    
    if args.model == 'diffusion' or args.model == 'all':
        print("\n" + "="*50)
        print("Training Diffusion Model")
        print("="*50)
        diffusion = train_diffusion(dataset=args.dataset, epochs=args.epochs, 
                                   batch_size=args.batch_size, save_dir='results/diffusion')
        
        if args.evaluate:
            evaluate_model(diffusion, dataloader, device, model_type='diffusion')
    
    print("\nTraining completed!")


if __name__ == '__main__':
    main()


