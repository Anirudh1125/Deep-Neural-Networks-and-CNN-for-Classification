'''
Variational Autoencoder (VAE) Tutorial - AI Class Lecture

Slide 1: Introduction to Variational Autoencoders
  What is a Variational Autoencoder (VAE)?
  - Probabilistic extension of autoencoders
  - Learns a distribution over latent variables
  - Can generate new data (generative model)

Slide 2: Key Concepts
  - Latent space: Instead of a point, VAE learns a distribution (mean and variance)
  - Sampling: Latent vector z is sampled from the learned distribution
  - Reparameterization trick: Ensures gradients can flow through the stochastic layer
    z = mu + std * epsilon

Slide 3: VAE Architecture Overview
  - Encoder outputs two vectors: mean (mu) and log variance (logvar)
  - Latent sampling from normal distribution using mu, logvar
  - Decoder reconstructs image from sampled latent vector z
  
Slide 4: VAE Encoder and Decoder (PyTorch Code)
  class VAE(nn.Module):
  
Slide 5: Loss Function for VAE
  - Reconstruction Loss: Measures how well decoder reconstructs input (e.g. BCE)
  - KL Divergence: Regularizes latent space to be close to normal distribution
  
  def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 28*28), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD
  
Slide 6: Training the VAE
  model = VAE()
  optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
  for epoch in range(10):
    model.train()

Slide 7: Sampling New Data

  with torch.no_grad():
    z = torch.randn(64, 20)
    sample = model.decode(z).view(-1, 1, 28, 28)

  - Generate new digits by sampling from standard normal latent space
  - Visualize with matplotlib
    
Slide 8: VAE Applications
  - Image generation
  - Semi-supervised learning
  - Data compression
  - Representation learning    
    
Slide 9: Summary
  - VAEs combine neural networks with probabilistic modeling
  - Learn interpretable latent spaces
  - Capable of generating new data from learned distribution

  Next steps:
  - Try conditional VAEs
  - Explore latent space interpolation
  - Apply to other datasets like CIFAR-10 or CelebA    
    
'''

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

import colorama
colorama.init (autoreset=True)

import numpy as np
import random

def set_seed(seed=42):
  torch.manual_seed(seed)
  np.random.seed(seed)
  random.seed(seed)
  if torch.cuda.is_available():
      torch.cuda.manual_seed(seed)

# Set seeds to ensure deterministic behavior:        
set_seed(42)

# VAE network architecture
class VAE(nn.Module):
  def __init__(self):
    super(VAE, self).__init__()
    # trained the VAE with z_dim = 20
    self.fc1 = nn.Linear(28*28, 400)
    self.fc21 = nn.Linear(400, 20)  # mu
    self.fc22 = nn.Linear(400, 20)  # log_var
    self.fc3 = nn.Linear(20, 400)
    self.fc4 = nn.Linear(400, 28*28)
  
  def encode(self, x):
    h1 = torch.relu(self.fc1(x))
    return self.fc21(h1), self.fc22(h1)  # mu, log_var

  def reparameterize(self, mu, log_var):
    std = torch.exp(0.5*log_var)
    eps = torch.randn_like(std)
    return mu + eps * std  # z sample

  def decode(self, z):
    h3 = torch.relu(self.fc3(z))
    return torch.sigmoid(self.fc4(h3))

  def forward(self, x):
    mu, log_var = self.encode(x)
    z = self.reparameterize(mu, log_var)
    return self.decode(z), mu, log_var

# Loss function: reconstruction + KL divergence
def loss_function(recon_x, x, mu, log_var):
  BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
  KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
  return BCE + KLD
  
_device = 'cuda' if torch.cuda.is_available() else 'cpu'
  
def train_VAE (train_loader):  
  # Train VAE
  model = VAE().to(_device)
  optimizer = optim.Adam(model.parameters(), lr=1e-3)

  # show z_dim (e.g. 20)
  print ('VAE z_dim=%d' % (model.fc3.in_features))  
  
  epochs = 10
  print ('Start training %d epoches.' % (epochs))
  model.train()
  for epoch in range(epochs):
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
      data = data.view(-1, 28*28).to(_device)
      optimizer.zero_grad()
      recon_batch, mu, log_var = model(data)
      loss = loss_function(recon_batch, data, mu, log_var)
      loss.backward()
      train_loss += loss.item()
      optimizer.step()
    print(f'Epoch {epoch+1}, Loss: {train_loss / len(train_loader.dataset):.4f}')
      
  return model
  
def gen_samples (model):  
  # Generate new samples from latent space
  model.eval()
  with torch.no_grad():
    z = torch.randn(64, 20).to(_device)
    samples = model.decode(z).cpu()
    samples = samples.view(64, 1, 28, 28)

  # Plot generated samples
  plt.figure(figsize=(8, 8))
  for i in range(64):
    plt.subplot(8, 8, i + 1)
    plt.imshow(samples[i].squeeze(), cmap='gray')
    plt.axis('off')
  plt.tight_layout()
  plt.show(block=False)
  
if __name__ == "__main__":
  print (colorama.Fore.YELLOW + '--> torch.cuda.is_available() = %s' % (torch.cuda.is_available()))
  print (colorama.Fore.GREEN + '--> torch.version.cuda = %s' % (torch.version.cuda))
  print (colorama.Fore.YELLOW + '--> torch.cuda.device_count() = %d' % (torch.cuda.device_count()))
  print (colorama.Fore.YELLOW + '--> torch.cuda.current_device() = %d' % (torch.cuda.current_device()))
  print (colorama.Back.GREEN + '--> torch.cuda.get_device_name(0) = %s' % (torch.cuda.get_device_name(0)))
  
  text_col = colorama.Back.GREEN if 'cuda' in _device else colorama.Back.BLUE
  print (text_col + '_device = %s' % _device)
  
  # Dataset
  transform = transforms.ToTensor()
  train_dataset = datasets.MNIST('../_DATASETS', train=True, download=True, transform=transform)
  train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
  
  model = train_VAE (train_loader)

  # Save the state dict
  torch.save(model.state_dict(), 'vae_model.pth')
  print(' VAE model weights saved to vae_model.pth')    
    
  gen_samples (model)

  plt.show()