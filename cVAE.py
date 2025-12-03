# a clean, beginner-friendly tutorial on implementing a Conditional Variational Autoencoder (CVAE) on the MNIST dataset using PyTorch. 

'''
A Conditional Variational Autoencoder is a generative model that learns to generate data conditioned on some auxiliary information — like labels. It's an extension of the Variational Autoencoder (VAE) that allows for more control over the generated output.

For example, a VAE learns to generate handwritten digits. A CVAE learns to generate digits given a label, like "this should be a 3".

In a regular VAE, you can generate random digits.
In a CVAE, you can generate specific digits — "give me a '7'".

Inputs for CVAE model training:
  x: the data (e.g., an MNIST image)
  y: the condition (e.g., label = 3)

Encoder: Takes the data x and the condition y, and learns a distribution over the latent space: q(z|x,y)
Outputs: Mean and log-variance of a Gaussian for z

Latent Variable z:
Sampled from the learned distribution using the reparameterization trick:
z = mu + std * epsilon

Decoder: Takes sampled z and condition y, and reconstructs the data: p(x|z,y)

Training Objective The loss has two parts:
  Reconstruction Loss: Makes sure the output matches the input:
  KL Divergence: Regularizes z to follow a normal distribution:
  L = Reconstruction+KLDivergence

Diagram:
Input x + label y
      ↓
   Encoder (q(z|x,y))
      ↓
Sample z ~ N(mu, sigma)
      ↓
Concatenate z + y
      ↓
   Decoder (p(x|z,y))
      ↓
 Reconstructed x  
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

# root='.' for putting MNIST dataset at the current folder
train_dataset = datasets.MNIST(root='../_DATASETS', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='../_DATASETS', train=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128)

class CVAE(nn.Module):
  def __init__(self, input_dim=784, label_dim=10, latent_dim=20):
    super(CVAE, self).__init__()
    self.latent_dim = latent_dim
    self.label_dim = label_dim
    
    # Encoder: input is image + label
    self.fc1 = nn.Linear(input_dim + label_dim, 400)
    self.fc_mu = nn.Linear(400, latent_dim)
    self.fc_logvar = nn.Linear(400, latent_dim)

    # Decoder: input is latent + label
    self.fc3 = nn.Linear(latent_dim + label_dim, 400)
    self.fc4 = nn.Linear(400, input_dim)

  def encode(self, x, y):
    inputs = torch.cat([x, y], dim=1)
    h1 = F.relu(self.fc1(inputs))
    mu = self.fc_mu(h1)
    logvar = self.fc_logvar(h1)
    return mu, logvar

  def reparameterize(self, mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

  def decode(self, z, y):
    inputs = torch.cat([z, y], dim=1)
    h3 = F.relu(self.fc3(inputs))
    return torch.sigmoid(self.fc4(h3))  # pixel values in [0, 1]

  def forward(self, x, y):
    mu, logvar = self.encode(x, y)
    z = self.reparameterize(mu, logvar)
    return self.decode(z, y), mu, logvar

        
def loss_function(recon_x, x, mu, logvar):
  BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
  KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
  return BCE + KLD

model = CVAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def one_hot(labels, num_classes=10):
  return F.one_hot(labels, num_classes).float()

for epoch in range(1, 11):
  model.train()
  train_loss = 0
  for x, y in train_loader:
    x = x.view(-1, 784).to(device)
    y_onehot = one_hot(y).to(device)
    
    optimizer.zero_grad()
    recon_x, mu, logvar = model(x, y_onehot)
    loss = loss_function(recon_x, x, mu, logvar)
    loss.backward()
    train_loss += loss.item()
    optimizer.step()
  
  print(f"Epoch {epoch}, Loss: {train_loss / len(train_loader.dataset):.4f}")

def sample(model, digit, num_samples=8):
  model.eval()
  with torch.no_grad():
    z = torch.randn(num_samples, model.latent_dim).to(device)
    y = torch.full((num_samples,), digit, dtype=torch.long)
    y_onehot = one_hot(y).to(device)
    samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)

  fig, axes = plt.subplots(1, num_samples, figsize=(10, 2))
  for i, ax in enumerate(axes):
    ax.imshow(samples[i], cmap='gray')
    ax.axis('off')
      
  # Add title indicating the conditioned digit
  fig.suptitle(f"Generated samples for digit {digit}", fontsize=16)
  plt.tight_layout()        
  plt.show()
  
def sample_all_digits(model, num_samples=8):
  model.eval()
  with torch.no_grad():
    digits = torch.arange(10).repeat_interleave(num_samples)
    z = torch.randn(10 * num_samples, model.latent_dim).to(device)
    y_onehot = one_hot(digits).to(device)
    samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)

  # Add 1 extra column for digit labels
  fig, axes = plt.subplots(10, num_samples + 1, figsize=((num_samples + 1) * 1.2, 12))

  for i in range(10):
    for j in range(num_samples + 1):
      ax = axes[i, j]
      ax.axis('off')
      if j == 0:
        # First column: digit label
        ax.text(0.5, 0.5, f'Digit {i}', fontsize=12,
                ha='center', va='center', transform=ax.transAxes)
      else:
        idx = i * num_samples + (j - 1)
        ax.imshow(samples[idx], cmap='gray')

  fig.suptitle("Generated Samples from Conditional VAE", fontsize=16)
  plt.tight_layout()
  plt.show()

'''
Conditional VAE Diagram (Generating the digit '3')

  Input x (Image of digit)       Condition y = 3
             └─────┬────────────┬───────┘
                   ▼            ▼
             [ Encoder Network: q(z | x, y) ]
                   │
                   ▼
         Latent z ~ N(μ(x,y), σ(x,y))
                   │
                   ▼
        Concatenate z with y = 3
                   │
                   ▼
        [ Decoder Network: p(x | z, y) ]
                   │
                   ▼
     Reconstructed image of digit "3"

Generation Process (No x, just label y = 3):
      Sample z ~ N(0, I)       Condition y = 3
             └────────────┬───────────┘
                          ▼
        [ Decoder Network: p(x | z, y = 3) ]
                          │
                          ▼
           Generated image of digit "3"
'''    
    
# Example: Generate images of digit '3'
sample(model, digit=3)

sample_all_digits(model, num_samples=8)


    
    
    
