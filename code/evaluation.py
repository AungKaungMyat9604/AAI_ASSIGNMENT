"""
Evaluation metrics for image generation models
Includes FID (Fréchet Inception Distance), IS (Inception Score), and visual comparisons
"""

import torch
import torch.nn as nn
import numpy as np
from torchvision.models import inception_v3
from torchvision import transforms
from scipy import linalg
import os


class InceptionScore:
    """Calculate Inception Score (IS) for generated images"""
    
    def __init__(self, device, batch_size=50):
        self.device = device
        self.batch_size = batch_size
        self.model = inception_v3(pretrained=True, transform_input=False).to(device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    def calculate(self, images, splits=10):
        """Calculate IS score"""
        # Resize and normalize images
        images = self.transform(images)
        
        preds = []
        n_batches = len(images) // self.batch_size
        
        with torch.no_grad():
            for i in range(n_batches):
                batch = images[i * self.batch_size:(i + 1) * self.batch_size].to(self.device)
                # Get softmax predictions
                pred = self.model(batch)
                pred = torch.nn.functional.softmax(pred, dim=1)
                preds.append(pred.cpu().numpy())
        
        preds = np.concatenate(preds, axis=0)
        
        # Calculate IS
        scores = []
        for i in range(splits):
            part = preds[i * (len(preds) // splits): (i + 1) * (len(preds) // splits)]
            py = np.mean(part, axis=0)
            scores.append(np.exp(np.mean([np.sum(p * np.log(p / py)) for p in part])))
        
        return np.mean(scores), np.std(scores)


class FIDScore:
    """Calculate Fréchet Inception Distance (FID) for generated images"""
    
    def __init__(self, device, batch_size=50):
        self.device = device
        self.batch_size = batch_size
        self.model = inception_v3(pretrained=True, transform_input=False).to(device)
        self.model.eval()
        # Remove final classification layer
        self.model.fc = nn.Identity()
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    def get_features(self, images):
        """Extract features from images"""
        images = self.transform(images)
        features = []
        n_batches = len(images) // self.batch_size
        
        with torch.no_grad():
            for i in range(n_batches):
                batch = images[i * self.batch_size:(i + 1) * self.batch_size].to(self.device)
                feat = self.model(batch)
                features.append(feat.cpu().numpy())
        
        if len(images) % self.batch_size != 0:
            batch = images[n_batches * self.batch_size:].to(self.device)
            feat = self.model(batch)
            features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def calculate_frechet_distance(self, mu1, sigma1, mu2, sigma2):
        """Calculate Fréchet distance between two multivariate Gaussians"""
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        
        assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
        assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"
        
        diff = mu1 - mu2
        
        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = ('fid calculation produces singular product; '
                   'adding %s to diagonal of cov estimates') % 1e-6
            print(msg)
            offset = np.eye(sigma1.shape[0]) * 1e-6
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # Numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError('Imaginary component {}'.format(m))
            covmean = covmean.real
        
        tr_covmean = np.trace(covmean)
        
        return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)
    
    def calculate(self, real_images, fake_images):
        """Calculate FID score"""
        # Get features
        real_features = self.get_features(real_images)
        fake_features = self.get_features(fake_images)
        
        # Calculate statistics
        mu1 = np.mean(real_features, axis=0)
        sigma1 = np.cov(real_features, rowvar=False)
        
        mu2 = np.mean(fake_features, axis=0)
        sigma2 = np.cov(fake_features, rowvar=False)
        
        # Calculate FID
        fid = self.calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
        
        return fid


def evaluate_model(model, dataloader, device, model_type='dcgan', num_samples=1000):
    """Evaluate a generation model"""
    print(f"Evaluating {model_type} model...")
    
    # Generate samples
    if model_type == 'dcgan':
        fake_images = model.generate_samples(num_samples=num_samples)
    elif model_type == 'vae':
        fake_images = model.generate_samples(num_samples=num_samples)
    elif model_type == 'diffusion':
        fake_images = model.generate_samples(num_samples=num_samples)
    
    # Get real images
    real_images = []
    for i, (images, _) in enumerate(dataloader):
        real_images.append(images)
        if len(real_images) * dataloader.batch_size >= num_samples:
            break
    
    real_images = torch.cat(real_images, dim=0)[:num_samples]
    
    # Denormalize images for evaluation (from [-1, 1] to [0, 1])
    fake_images = (fake_images + 1) / 2.0
    real_images = (real_images + 1) / 2.0
    
    # Convert to 3-channel if needed (for grayscale images)
    if fake_images.shape[1] == 1:
        fake_images = fake_images.repeat(1, 3, 1, 1)
    if real_images.shape[1] == 1:
        real_images = real_images.repeat(1, 3, 1, 1)
    
    # Calculate metrics
    is_score = InceptionScore(device)
    is_mean, is_std = is_score.calculate(fake_images)
    print(f"Inception Score: {is_mean:.4f} ± {is_std:.4f}")
    
    fid_score = FIDScore(device)
    fid = fid_score.calculate(real_images, fake_images)
    print(f"FID Score: {fid:.4f}")
    
    return {
        'is_mean': is_mean,
        'is_std': is_std,
        'fid': fid
    }


if __name__ == '__main__':
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Evaluation metrics module loaded successfully")


