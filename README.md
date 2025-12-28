# Image Generation: A Comparative Study of GANs, VAEs, and Diffusion Models

This project implements and compares three state-of-the-art image generation models:
1. **DCGAN** (Deep Convolutional Generative Adversarial Network)
2. **VAE** (Variational Autoencoder)
3. **Diffusion Models** (Denoising Diffusion Probabilistic Models)

## Project Structure

```
Advanced_Artifical_Inteligence_Assignment/
├── code/
│   ├── dcgan.py              # DCGAN implementation
│   ├── vae.py                 # VAE implementation
│   ├── diffusion_model.py     # Diffusion model implementation
│   ├── evaluation.py          # Evaluation metrics (FID, IS)
│   └── main.py                # Main training script
├── data/                      # Dataset storage
├── results/                    # Generated images and model checkpoints
├── reports/                    # Project report
├── references/                 # Research papers
├── presentations/              # Presentation materials
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

**For first-time users, see `QUICK_START.md` for a step-by-step guide.**

### Quick Test (MNIST - Fast)
```bash
python code/main.py --model dcgan --dataset MNIST --epochs 20 --batch_size 256
```

### Full Training (CIFAR-10)
```bash
python code/main.py --model all --dataset CIFAR10 --epochs 50 --batch_size 128
```

## Usage

### Training Models

Train all models:
```bash
python code/main.py --model all --dataset CIFAR10 --epochs 50
```

Train a specific model:
```bash
# DCGAN only
python code/main.py --model dcgan --dataset CIFAR10 --epochs 50

# VAE only
python code/main.py --model vae --dataset CIFAR10 --epochs 50

# Diffusion model only
python code/main.py --model diffusion --dataset CIFAR10 --epochs 100 --batch_size 64
```

### Testing Trained Models

Generate samples from trained models:
```bash
# Test DCGAN
python code/test_models.py --model dcgan --checkpoint results/dcgan/dcgan_epoch_50.pth

# Test VAE
python code/test_models.py --model vae --checkpoint results/vae/vae_epoch_50.pth

# Test Diffusion
python code/test_models.py --model diffusion --checkpoint results/diffusion/diffusion_epoch_100.pth
```

### Evaluation

Evaluate all models with metrics:
```bash
python code/evaluate_all.py --dataset CIFAR10 --num_samples 1000
```

### Training with Evaluation

To train and evaluate models:
```bash
python code/main.py --model all --dataset CIFAR10 --epochs 50 --evaluate
```

### Individual Model Training

You can also train models individually:

```bash
# DCGAN
python code/dcgan.py

# VAE
python code/vae.py

# Diffusion Model
python code/diffusion_model.py
```

**For detailed training instructions, see `TRAINING_GUIDE.md`.**

## Models Overview

### 1. DCGAN (Deep Convolutional GAN)
- **Paper**: Radford et al. "Unsupervised Representation Learning with Deep Convolutional GANs" (2015)
- **Key Features**: 
  - Uses convolutional layers in both generator and discriminator
  - Batch normalization for stable training
  - ReLU and LeakyReLU activations

### 2. VAE (Variational Autoencoder)
- **Paper**: Kingma & Welling "Auto-Encoding Variational Bayes" (2013)
- **Key Features**:
  - Encoder-decoder architecture
  - Latent space with probabilistic encoding
  - Reconstruction + KL divergence loss

### 3. Diffusion Model
- **Paper**: Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
- **Key Features**:
  - Forward diffusion process (adding noise)
  - Reverse diffusion process (denoising)
  - U-Net architecture for noise prediction

## Evaluation Metrics

The project includes evaluation using:
- **Inception Score (IS)**: Measures quality and diversity of generated images
- **Fréchet Inception Distance (FID)**: Measures distance between real and generated image distributions

## Results

Generated images and training curves are saved in the `results/` directory:
- `results/dcgan/` - DCGAN outputs
- `results/vae/` - VAE outputs
- `results/diffusion/` - Diffusion model outputs

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- 8GB+ RAM recommended
- GPU recommended for faster training

## Notes

- Training times vary significantly between models:
  - DCGAN: ~2-4 hours on GPU for 50 epochs
  - VAE: ~1-2 hours on GPU for 50 epochs
  - Diffusion: ~8-12 hours on GPU for 100 epochs (more computationally intensive)
- For faster experimentation, consider using MNIST dataset or reducing epochs
- Model checkpoints are saved every 5-10 epochs for recovery

## References

See the report in `reports/` for detailed references and citations.

## License

This project is for educational purposes as part of an academic assignment.


