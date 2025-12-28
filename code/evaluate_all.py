"""
Comprehensive evaluation script for all trained models
Calculates FID and Inception Score for comparison
"""

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10, MNIST
import torchvision.transforms as transforms
from dcgan import DCGAN
from vae import VAETrainer
from diffusion_model import DiffusionModel
from evaluation import evaluate_model
import argparse
import os


def evaluate_all_models(dataset='CIFAR10', num_samples=1000, results_dir='results'):
    """Evaluate all trained models"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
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
    else:
        transform = transforms.Compose([
            transforms.Resize(28),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
        nc = 1
        img_size = 28
    
    dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    
    results = {}
    
    # Find latest checkpoints
    def find_latest_checkpoint(model_dir, prefix):
        if not os.path.exists(model_dir):
            return None
        checkpoints = [f for f in os.listdir(model_dir) if f.startswith(prefix) and f.endswith('.pth')]
        if not checkpoints:
            return None
        # Sort by epoch number
        checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        return os.path.join(model_dir, checkpoints[-1])
    
    # Evaluate DCGAN
    dcgan_path = find_latest_checkpoint(f'{results_dir}/dcgan', 'dcgan_epoch')
    if dcgan_path and os.path.exists(dcgan_path):
        print("\n" + "="*50)
        print("Evaluating DCGAN")
        print("="*50)
        try:
            dcgan = DCGAN(device, nc=nc, img_size=img_size)
            dcgan.load_model(dcgan_path)
            results['dcgan'] = evaluate_model(dcgan, dataloader, device, 
                                             model_type='dcgan', num_samples=num_samples)
        except Exception as e:
            print(f"Error evaluating DCGAN: {e}")
    else:
        print("DCGAN checkpoint not found, skipping...")
    
    # Evaluate VAE
    vae_path = find_latest_checkpoint(f'{results_dir}/vae', 'vae_epoch')
    if vae_path and os.path.exists(vae_path):
        print("\n" + "="*50)
        print("Evaluating VAE")
        print("="*50)
        try:
            vae = VAETrainer(device, img_size=img_size, nc=nc, latent_dim=128)
            vae.load_model(vae_path)
            results['vae'] = evaluate_model(vae, dataloader, device, 
                                          model_type='vae', num_samples=num_samples)
        except Exception as e:
            print(f"Error evaluating VAE: {e}")
    else:
        print("VAE checkpoint not found, skipping...")
    
    # Evaluate Diffusion Model
    diffusion_path = find_latest_checkpoint(f'{results_dir}/diffusion', 'diffusion_epoch')
    if diffusion_path and os.path.exists(diffusion_path):
        print("\n" + "="*50)
        print("Evaluating Diffusion Model")
        print("="*50)
        try:
            diffusion = DiffusionModel(device, img_size=img_size, nc=nc)
            diffusion.load_model(diffusion_path)
            results['diffusion'] = evaluate_model(diffusion, dataloader, device, 
                                                 model_type='diffusion', num_samples=num_samples)
        except Exception as e:
            print(f"Error evaluating Diffusion Model: {e}")
    else:
        print("Diffusion Model checkpoint not found, skipping...")
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"{'Model':<15} {'Inception Score':<20} {'FID Score':<15}")
    print("-" * 50)
    
    for model_name, metrics in results.items():
        is_str = f"{metrics['is_mean']:.4f} ± {metrics['is_std']:.4f}"
        fid_str = f"{metrics['fid']:.4f}"
        print(f"{model_name:<15} {is_str:<20} {fid_str:<15}")
    
    # Save results to file
    results_file = f'{results_dir}/evaluation_results.txt'
    with open(results_file, 'w') as f:
        f.write("Evaluation Results\n")
        f.write("="*50 + "\n")
        for model_name, metrics in results.items():
            f.write(f"\n{model_name.upper()}:\n")
            f.write(f"  Inception Score: {metrics['is_mean']:.4f} ± {metrics['is_std']:.4f}\n")
            f.write(f"  FID Score: {metrics['fid']:.4f}\n")
    
    print(f"\nResults saved to {results_file}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate all trained models')
    parser.add_argument('--dataset', type=str, choices=['CIFAR10', 'MNIST'], 
                       default='CIFAR10', help='Dataset used for training')
    parser.add_argument('--num_samples', type=int, default=1000, 
                       help='Number of samples for evaluation')
    parser.add_argument('--results_dir', type=str, default='results', 
                       help='Directory containing model checkpoints')
    
    args = parser.parse_args()
    evaluate_all_models(args.dataset, args.num_samples, args.results_dir)

