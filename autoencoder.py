'''
Autoencoder Tutorial - AI Class Lecture

Slide 1: Introduction to Autoencoders

  - What is an Autoencoder?
  - Neural network for unsupervised learning
  - Learns to compress and reconstruct data
  - Useful for dimensionality reduction, denoising, anomaly detection

Slide 2: Autoencoder Architecture
  Two main parts:
    - Encoder: Compresses input into a smaller representation (latent space)
    - Decoder: Reconstructs the input from the compressed representation
    Input -> Encoder -> Latent Space -> Decoder -> Output

Slide 3: PyTorch Autoencoder Code (Part 1)

Slide 4: Loading MNIST Dataset

  - Simple grayscale handwritten digits
  - 28x28 images, easy for beginners

Slide 5: Training the Autoencoder

Slide 6: Visualizing Results

  with torch.no_grad():
    test_imgs = next(iter(train_loader))[0][:5]
    test_imgs_flat = test_imgs.view(test_imgs.size(0), -1)
    reconstructed = model(test_imgs_flat).view(-1, 1, 28, 28)

  Display original vs. reconstructed images using matplotlib.

Slide 7: Applications of Autoencoders
  - Noise removal from images
  - Anomaly detection in industrial systems
  - Data compression in storage or transmission
  - Feature extraction for other ML models
 
Slide 8: Summary
  - Autoencoders are powerful for learning compact data representations
  - Easy to implement in PyTorch
  - Great hands-on project for introducing deep learning concepts
  Try extensions:
    - Convolutional autoencoders
    - Variational autoencoders (VAEs)
    - Denoising autoencoders
   
Slide 9: Limitation
  - This example only shows how to encode and reconstruct a given test image.
    The autoencoder is not good for generating a sample from an encoded feature vector
    (that learned representation space can be quite large and noisy)
    For that you will need VAE, with more regularized learned representation
    with probabilisical control.

'''

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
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

# Step 1: Define the Autoencoder architecture
class Autoencoder(nn.Module):
  def __init__(self):
    super(Autoencoder, self).__init__()
    # Encoder: compress the image
    self.encoder = nn.Sequential(
        nn.Linear(28 * 28, 128),
        nn.ReLU(True),
        nn.Linear(128, 64),
        nn.ReLU(True),
        nn.Linear(64, 12),
        nn.ReLU(True),
        nn.Linear(12, 3)  # latent space (very small)
    )
    # Decoder: reconstruct the image
    self.decoder = nn.Sequential(
        nn.Linear(3, 12),
        nn.ReLU(True),
        nn.Linear(12, 64),
        nn.ReLU(True),
        nn.Linear(64, 128),
        nn.ReLU(True),
        nn.Linear(128, 28 * 28),
        nn.Sigmoid()  # keep pixel values between 0 and 1
    )

  def forward(self, x):
    x = self.encoder(x)
    x = self.decoder(x)
    return x

def train_ae(train_loader):    
  # Step 3: Initialize model, loss function, optimizer
  model = Autoencoder()
  criterion = nn.MSELoss()
  optimizer = optim.Adam(model.parameters(), lr=1e-3)

  # Step 4: Training loop
  num_epochs = 5
  print ('Start training %d epoches.' % (num_epochs))
  for epoch in range(num_epochs):
    for data in train_loader:
      img, _ = data
      img = img.view(img.size(0), -1)  # flatten the images
      output = model(img)
      loss = criterion(output, img)
      
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
        
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
  return model
  
def viz_recon_samples (model, train_loader):
  # Step 5: Visualize some reconstructed images
  test_imgs = next(iter(train_loader))[0][:5]
  with torch.no_grad():
    test_imgs_flat = test_imgs.view(test_imgs.size(0), -1)
    reconstructed = model(test_imgs_flat).view(-1, 1, 28, 28)

  # Plotting original and reconstructed images
  fig, axes = plt.subplots(2, 5, figsize=(10, 4))
  for i in range(5):
    axes[0, i].imshow(test_imgs[i].squeeze(), cmap='gray')
    axes[0, i].set_title("Original")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray')
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis('off')

  plt.tight_layout()
  plt.show(block=False)
  
if __name__ == "__main__":
  # Step 2: Prepare the MNIST dataset
  transform = transforms.Compose([transforms.ToTensor()])
  train_data = datasets.MNIST(root='../_DATASETS', train=True, download=True, transform=transform)
  train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
  
  model = train_ae(train_loader)

  # Save the state dict (recommended way)
  torch.save(model.state_dict(), 'ae_model.pth')
  print(' Autoencoder model weights saved to ae_model.pth')   
  
  viz_recon_samples (model, train_loader)

  plt.show()