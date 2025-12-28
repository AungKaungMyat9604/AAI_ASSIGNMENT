# Training and Testing Guide for Image Generation Models

This guide provides step-by-step instructions for training and testing the image generation models implemented in this project.

## Prerequisites

1. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Check GPU Availability (Optional but Recommended)**
   ```python
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")
   ```

## Quick Start

### Option 1: Train All Models (Recommended for Comparison)

Train DCGAN, VAE, and Diffusion models sequentially:

```bash
python code/main.py --model all --dataset CIFAR10 --epochs 50 --batch_size 128
```

**Parameters:**
- `--model`: Choose `dcgan`, `vae`, `diffusion`, or `all`
- `--dataset`: Choose `CIFAR10` or `MNIST`
- `--epochs`: Number of training epochs (50-100 recommended)
- `--batch_size`: Batch size (128 for CIFAR10, 256 for MNIST)

### Option 2: Train Individual Models

#### Train DCGAN Only
```bash
python code/main.py --model dcgan --dataset CIFAR10 --epochs 50 --batch_size 128
```

#### Train VAE Only
```bash
python code/main.py --model vae --dataset CIFAR10 --epochs 50 --batch_size 128
```

#### Train Diffusion Model Only
```bash
python code/main.py --model diffusion --dataset CIFAR10 --epochs 100 --batch_size 64
```

**Note:** Diffusion models typically require more epochs (100+) and smaller batch sizes due to computational intensity.

### Option 3: Train with Evaluation

To automatically evaluate models after training:

```bash
python code/main.py --model all --dataset CIFAR10 --epochs 50 --evaluate
```

This will calculate FID and Inception Score metrics after training completes.

## Training Details

### DCGAN Training

**Recommended Settings:**
- Epochs: 50-100
- Batch Size: 128
- Learning Rate: 0.0002 (default)
- Training Time: ~2-4 hours on GPU, ~8-12 hours on CPU

**What to Expect:**
- Generated images saved every 5 epochs in `results/dcgan/`
- Training loss curves saved as `results/dcgan/training_losses.png`
- Model checkpoints saved as `results/dcgan/dcgan_epoch_X.pth`

**Monitor Training:**
- Watch for discriminator loss (should stay around 0.5-1.0)
- Generator loss should decrease over time
- D(x) should approach 1.0 (real images classified correctly)
- D(G(z)) should approach 0.5 (generator fooling discriminator)

### VAE Training

**Recommended Settings:**
- Epochs: 50-100
- Batch Size: 128
- Learning Rate: 0.001 (default)
- Latent Dimension: 128 (default)
- Training Time: ~1-2 hours on GPU, ~4-6 hours on CPU

**What to Expect:**
- Generated images saved every 5 epochs in `results/vae/`
- Training loss curves (total, reconstruction, KL divergence) saved
- Model checkpoints saved as `results/vae/vae_epoch_X.pth`

**Monitor Training:**
- Total loss should decrease steadily
- Reconstruction loss should decrease (image quality improves)
- KL divergence should stabilize (latent space regularization)

### Diffusion Model Training

**Recommended Settings:**
- Epochs: 100-200
- Batch Size: 64 (smaller due to memory requirements)
- Timesteps: 1000 (default)
- Training Time: ~8-12 hours on GPU, ~24-48 hours on CPU

**What to Expect:**
- Generated images saved every 10 epochs in `results/diffusion/`
- Training loss curve saved
- Model checkpoints saved as `results/diffusion/diffusion_epoch_X.pth`

**Monitor Training:**
- Loss should decrease gradually (slower than GAN/VAE)
- Generated images improve quality over many epochs

## Testing and Evaluation

### 1. Generate Samples from Trained Models

#### Load and Generate with DCGAN
```python
import torch
from code.dcgan import DCGAN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dcgan = DCGAN(device, nc=3, img_size=32)
dcgan.load_model('results/dcgan/dcgan_epoch_50.pth')

# Generate 64 samples
samples = dcgan.generate_samples(num_samples=64)

# Save images
from torchvision.utils import save_image, make_grid
grid = make_grid((samples + 1) / 2.0, nrow=8, normalize=False)
save_image(grid, 'generated_dcgan.png')
```

#### Load and Generate with VAE
```python
from code.vae import VAETrainer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vae = VAETrainer(device, img_size=32, nc=3, latent_dim=128)
vae.load_model('results/vae/vae_epoch_50.pth')

# Generate samples
samples = vae.generate_samples(num_samples=64)

# Save images
from torchvision.utils import save_image, make_grid
grid = make_grid((samples + 1) / 2.0, nrow=8, normalize=False)
save_image(grid, 'generated_vae.png')
```

#### Load and Generate with Diffusion Model
```python
from code.diffusion_model import DiffusionModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
diffusion = DiffusionModel(device, img_size=32, nc=3)
diffusion.load_model('results/diffusion/diffusion_epoch_100.pth')

# Generate samples (this takes longer)
samples = diffusion.generate_samples(num_samples=16)

# Save images
from torchvision.utils import save_image, make_grid
grid = make_grid((samples + 1) / 2.0, nrow=4, normalize=False)
save_image(grid, 'generated_diffusion.png')
```

### 2. Evaluate Models with Metrics

Create an evaluation script:

```python
# evaluate_models.py
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from code.dcgan import DCGAN
from code.vae import VAETrainer
from code.diffusion_model import DiffusionModel
from code.evaluation import evaluate_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

# Evaluate DCGAN
print("Evaluating DCGAN...")
dcgan = DCGAN(device, nc=3, img_size=32)
dcgan.load_model('results/dcgan/dcgan_epoch_50.pth')
dcgan_results = evaluate_model(dcgan, dataloader, device, model_type='dcgan', num_samples=1000)

# Evaluate VAE
print("\nEvaluating VAE...")
vae = VAETrainer(device, img_size=32, nc=3, latent_dim=128)
vae.load_model('results/vae/vae_epoch_50.pth')
vae_results = evaluate_model(vae, dataloader, device, model_type='vae', num_samples=1000)

# Evaluate Diffusion Model
print("\nEvaluating Diffusion Model...")
diffusion = DiffusionModel(device, img_size=32, nc=3)
diffusion.load_model('results/diffusion/diffusion_epoch_100.pth')
diffusion_results = evaluate_model(diffusion, dataloader, device, model_type='diffusion', num_samples=1000)

# Print comparison
print("\n" + "="*50)
print("RESULTS COMPARISON")
print("="*50)
print(f"DCGAN - IS: {dcgan_results['is_mean']:.4f} ± {dcgan_results['is_std']:.4f}, FID: {dcgan_results['fid']:.4f}")
print(f"VAE - IS: {vae_results['is_mean']:.4f} ± {vae_results['is_std']:.4f}, FID: {vae_results['fid']:.4f}")
print(f"Diffusion - IS: {diffusion_results['is_mean']:.4f} ± {diffusion_results['is_std']:.4f}, FID: {diffusion_results['fid']:.4f}")
```

Run evaluation:
```bash
python evaluate_models.py
```

### 3. Visual Comparison

Compare generated images side-by-side:

```python
# compare_models.py
import torch
from torchvision.utils import save_image, make_grid
from code.dcgan import DCGAN
from code.vae import VAETrainer
from code.diffusion_model import DiffusionModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models
dcgan = DCGAN(device, nc=3, img_size=32)
dcgan.load_model('results/dcgan/dcgan_epoch_50.pth')

vae = VAETrainer(device, img_size=32, nc=3, latent_dim=128)
vae.load_model('results/vae/vae_epoch_50.pth')

diffusion = DiffusionModel(device, img_size=32, nc=3)
diffusion.load_model('results/diffusion/diffusion_epoch_100.pth')

# Generate samples from each
dcgan_samples = dcgan.generate_samples(num_samples=16)
vae_samples = vae.generate_samples(num_samples=16)
diffusion_samples = diffusion.generate_samples(num_samples=16)

# Create comparison grid
all_samples = torch.cat([dcgan_samples, vae_samples, diffusion_samples], dim=0)
grid = make_grid((all_samples + 1) / 2.0, nrow=16, normalize=False)
save_image(grid, 'model_comparison.png', nrow=16)
print("Comparison saved to model_comparison.png")
```

## Troubleshooting

### Common Issues

1. **Out of Memory (OOM) Error**
   - Reduce batch size: `--batch_size 64`
   - Use smaller image size or switch to MNIST
   - Reduce model complexity in code

2. **Training is Too Slow**
   - Use GPU if available
   - Reduce number of epochs for testing
   - Use smaller dataset (MNIST instead of CIFAR10)

3. **Poor Quality Generated Images**
   - Train for more epochs
   - Adjust learning rates
   - Check if model converged (look at loss curves)
   - Try different hyperparameters

4. **Model Checkpoint Not Found**
   - Ensure training completed successfully
   - Check correct path to checkpoint file
   - Verify epoch number matches saved checkpoint

### Training Tips

1. **Start Small**: Begin with MNIST dataset and fewer epochs to test setup
2. **Monitor Losses**: Watch training losses to ensure models are learning
3. **Save Regularly**: Checkpoints are saved every 5-10 epochs
4. **Compare Early**: Generate samples during training to see progress
5. **Use GPU**: Significantly speeds up training (10-50x faster)

## Expected Results

After training, you should see:

- **DCGAN**: Sharp, diverse images with good quality
- **VAE**: Slightly blurrier but more stable images
- **Diffusion**: High-quality images but slower generation

Typical metrics (CIFAR-10):
- **DCGAN**: IS ~6-8, FID ~40-60
- **VAE**: IS ~5-7, FID ~50-70
- **Diffusion**: IS ~7-9, FID ~30-50

*Note: Actual results vary based on training duration, hyperparameters, and hardware.*

## Next Steps

1. Experiment with hyperparameters
2. Try different datasets
3. Implement improvements from research papers
4. Compare results in your report
5. Analyze ethical implications

For questions or issues, refer to the code comments or README.md file.

