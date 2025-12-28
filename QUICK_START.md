# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Quick Test (MNIST - Fast Training)

For a quick test to verify everything works, start with MNIST (smaller, faster):

```bash
# Train DCGAN on MNIST (fastest, ~30 minutes on CPU)
python code/main.py --model dcgan --dataset MNIST --epochs 20 --batch_size 256
```

## Step 3: Full Training (CIFAR-10)

Once verified, train all models on CIFAR-10:

```bash
# Train all models (takes several hours)
python code/main.py --model all --dataset CIFAR10 --epochs 50 --batch_size 128
```

Or train individually:

```bash
# DCGAN (~2-4 hours on GPU)
python code/main.py --model dcgan --dataset CIFAR10 --epochs 50

# VAE (~1-2 hours on GPU)
python code/main.py --model vae --dataset CIFAR10 --epochs 50

# Diffusion (~8-12 hours on GPU, needs more epochs)
python code/main.py --model diffusion --dataset CIFAR10 --epochs 100 --batch_size 64
```

## Step 4: Test Trained Models

Generate samples from trained models:

```bash
# Test DCGAN
python code/test_models.py --model dcgan --checkpoint results/dcgan/dcgan_epoch_50.pth

# Test VAE
python code/test_models.py --model vae --checkpoint results/vae/vae_epoch_50.pth

# Test Diffusion
python code/test_models.py --model diffusion --checkpoint results/diffusion/diffusion_epoch_100.pth
```

## Step 5: Evaluate All Models

Compare all models with metrics:

```bash
python code/evaluate_all.py --dataset CIFAR10 --num_samples 1000
```

## Expected Output Locations

- Generated images: `results/{model_name}/epoch_X.png`
- Model checkpoints: `results/{model_name}/{model_name}_epoch_X.pth`
- Training curves: `results/{model_name}/training_losses.png`
- Evaluation results: `results/evaluation_results.txt`

## Tips

1. **Start Small**: Use MNIST and fewer epochs for initial testing
2. **Use GPU**: Much faster training (if available)
3. **Monitor Progress**: Check generated images during training
4. **Save Checkpoints**: Models auto-save every 5-10 epochs

For detailed instructions, see `TRAINING_GUIDE.md`.

