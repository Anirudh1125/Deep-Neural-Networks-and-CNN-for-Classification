'''


t-SNE of Latent Space (if z > 2)
  - Use t-SNE to project high-dimensional z vectors down to 2D for visualization.
'''

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

import numpy as np
import random

import colorama
colorama.init (autoreset=True)

from VAE import VAE

def set_seed(seed=42):
  torch.manual_seed(seed)
  np.random.seed(seed)
  random.seed(seed)
  if torch.cuda.is_available():
      torch.cuda.manual_seed(seed)

# Set seeds to ensure deterministic behavior:        
set_seed(42)

_device = 'cuda' if torch.cuda.is_available() else 'cpu'

'''
2D Latent Space Visualization
  - Plot the first two dimensions of the latent space with color labels.
'''

def plot_latent_space_2d (model, test_loader):
  all_mu = []
  all_labels = []

  print ('Encoding the MNIST test set')
  with torch.no_grad():
    for i, (data, labels) in enumerate(test_loader):
      data = data.view(-1, 28*28).to(_device)
      mu, _ = model.encode(data)
      all_mu.append(mu.cpu())
      all_labels.append(labels)

  all_mu = torch.cat(all_mu)
  all_labels = torch.cat(all_labels)

  plt.figure(figsize=(8, 6))
  scatter = plt.scatter(all_mu[:, 0], all_mu[:, 1], c=all_labels, cmap='tab10', s=5)
  plt.colorbar(scatter, ticks=range(10))
  plt.title('2D Latent Space of MNIST Digits')
  plt.xlabel('z1')
  plt.ylabel('z2')
  plt.grid(True)
  plt.show(block=False)
  
'''
Latent Space Traversal
  - Generate a grid of sampled z values and visualize the decoded outputs.
  This plot shows how well the VAE latent space organizes the digits based on ground-truth labels from the dataset.
'''  
def viz_tsne_latent_space_digits (model, test_loader, n_samples=5000):
  all_mu = []
  all_labels = []

  print("Encoding data and collecting latent vectors...")

  with torch.no_grad():
    for i, (data, labels) in enumerate(test_loader):
      data = data.view(-1, 28*28).to(_device)
      mu, _ = model.encode(data)
      all_mu.append(mu.cpu())
      all_labels.append(labels)

      if len(all_mu) * data.size(0) >= n_samples:
        break

  all_mu = torch.cat(all_mu)[:n_samples]
  all_labels = torch.cat(all_labels)[:n_samples]

  print("Running t-SNE...")
  tsne = TSNE(n_components=2, random_state=42, perplexity=30)
  mu_2d = tsne.fit_transform(all_mu.numpy())

  plt.figure(figsize=(10, 8))
  scatter = plt.scatter(mu_2d[:, 0], mu_2d[:, 1], c=all_labels.numpy(), cmap='tab10', s=10)
  plt.colorbar(scatter, ticks=range(10))
  plt.title('t-SNE of VAE Latent Space (z_dim=20)')
  plt.xlabel('t-SNE dim 1')
  plt.ylabel('t-SNE dim 2')
  plt.grid(True)
  plt.show(block=False)

'''
K-Means Clustering on Latent Space (unsupervised)
This will show how well the VAE’s latent space clusters digits without labels.
This plot shows how K-Means (unsupervised clustering) partitions the latent space based only on its geometry.
Color represents: The cluster number assigned by K-Means (which may or may not align with true digits).
This plot shows how a completely unsupervised algorithm interprets the structure in latent space. You can evaluate how well clusters align with real digit classes using metrics like Adjusted Rand Index (ARI) or NMI.
'''    

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def kmeans_on_latent_space (model, test_loader, n_samples=5000):
  all_mu = []
  all_labels = []

  with torch.no_grad():
    for data, labels in test_loader:
      data = data.view(-1, 28*28).to(_device)
      mu, _ = model.encode(data)
      all_mu.append(mu.cpu())
      all_labels.append(labels)

      if len(all_mu) * data.size(0) >= n_samples:
        break

  all_mu = torch.cat(all_mu)[:n_samples]
  all_labels = torch.cat(all_labels)[:n_samples]

  # Run K-Means
  kmeans = KMeans(n_clusters=10, random_state=42)
  cluster_ids = kmeans.fit_predict(all_mu.numpy())

  # Evaluate clustering
  ari = adjusted_rand_score(all_labels.numpy(), cluster_ids)
  nmi = normalized_mutual_info_score(all_labels.numpy(), cluster_ids)

  print(f"  K-Means Clustering (z_dim={all_mu.shape[1]})")
  print(f"   Adjusted Rand Index (ARI): {ari:.4f}")
  print(f"   Normalized Mutual Info (NMI): {nmi:.4f}")
  
  # t-SNE to project latent vectors into 2D
  tsne = TSNE(n_components=2, random_state=42, perplexity=30)
  z_tsne = tsne.fit_transform(all_mu.numpy())

  # Plot
  plt.figure(figsize=(10, 8))
  scatter = plt.scatter(z_tsne[:, 0], z_tsne[:, 1], c=cluster_ids, cmap='tab10', s=10)
  plt.colorbar(scatter, ticks=range(10))
  plt.title('t-SNE of Latent Space (colored by K-Means clusters)')
  plt.xlabel('t-SNE dim 1')
  plt.ylabel('t-SNE dim 2')
  plt.grid(True)
  plt.show(block=False)
  
  

'''
K-Nearest Neighbors (K-NN Classifier on z)
This will test how predictive the latent space is by training a KNN classifier on it.
'''  
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
import matplotlib.pyplot as plt

def knn_classifier_with_roc_pr (model, test_loader, n_samples=5000, k=5):
  all_mu = []
  all_labels = []

  with torch.no_grad():
    for data, labels in test_loader:
      data = data.view(-1, 28*28).to(_device)
      mu, _ = model.encode(data)
      all_mu.append(mu.cpu())
      all_labels.append(labels)

      if len(all_mu) * data.size(0) >= n_samples:
        break

  X = torch.cat(all_mu)[:n_samples].numpy()
  y = torch.cat(all_labels)[:n_samples].numpy()

  # Binarize the output for ROC/PR
  y_bin = label_binarize(y, classes=np.arange(10))
  n_classes = y_bin.shape[1]

  X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.2, random_state=42)

  # Train One-vs-Rest KNN classifier
  knn = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=k))
  knn.fit(X_train, y_train)
  y_score = knn.predict_proba(X_test)

  # Plot ROC curves
  fpr = dict()
  tpr = dict()
  roc_auc = dict()
  for i in range(n_classes):
      fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
      roc_auc[i] = auc(fpr[i], tpr[i])

  plt.figure(figsize=(10, 6))
  for i in range(n_classes):
      plt.plot(fpr[i], tpr[i], label=f'Digit {i} (AUC = {roc_auc[i]:.2f})')
  plt.plot([0, 1], [0, 1], 'k--')
  plt.xlabel('False Positive Rate')
  plt.ylabel('True Positive Rate')
  plt.title('ROC Curves (KNN Classifier on VAE Latent Space)')
  plt.legend(loc='lower right')
  plt.grid(True)
  plt.show(block=False)

  # Plot Precision-Recall curves
  precision = dict()
  recall = dict()
  pr_auc = dict()
  for i in range(n_classes):
      precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
      pr_auc[i] = auc(recall[i], precision[i])

  plt.figure(figsize=(10, 6))
  for i in range(n_classes):
      plt.plot(recall[i], precision[i], label=f'Digit {i} (AUC = {pr_auc[i]:.2f})')
  plt.xlabel('Recall')
  plt.ylabel('Precision')
  plt.title('Precision-Recall Curves (KNN Classifier on VAE Latent Space)')
  plt.legend(loc='lower left')
  plt.grid(True)
  plt.show(block=False)

    
if __name__ == "__main__":
  #print (colorama.Fore.YELLOW + '--> torch.cuda.is_available() = %s' % (torch.cuda.is_available()))
  #print (colorama.Fore.GREEN + '--> torch.version.cuda = %s' % (torch.version.cuda))
  #print (colorama.Fore.YELLOW + '--> torch.cuda.device_count() = %d' % (torch.cuda.device_count()))
  #print (colorama.Fore.YELLOW + '--> torch.cuda.current_device() = %d' % (torch.cuda.current_device()))
  #print (colorama.Back.GREEN + '--> torch.cuda.get_device_name(0) = %s' % (torch.cuda.get_device_name(0)))

  text_col = colorama.Back.GREEN if 'cuda' in _device else colorama.Back.BLUE
  print (text_col + '_device = %s' % _device)
  
  # Define model again
  model = VAE()

  # show z_dim (e.g. 20)
  print ('VAE z_dim=%d' % (model.fc3.in_features)) 
  
  # Load the saved weights
  model.load_state_dict(torch.load('vae_model.pth'))
  model.to(_device)  # 👈 This moves model to GPU (or CPU)
  model.eval()
  print("  VAE model loaded successfully")

  # Dataset
  transform = transforms.ToTensor()
  #train_dataset = datasets.MNIST('../_DATASETS', train=True, download=True, transform=transform)
  #train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
  test_dataset = datasets.MNIST('../_DATASETS', train=False, download=True, transform=transform)
  test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True)
  
  if 0:
    plot_latent_space_2d (model, test_loader)
  if 1:
    viz_tsne_latent_space_digits (model, test_loader)    
  if 1:
    kmeans_on_latent_space (model, test_loader)    
  if 1:
    knn_classifier_with_roc_pr (model, test_loader)
    
  plt.show()  