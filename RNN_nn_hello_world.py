import torch
import torch.nn as nn
import torch.optim as optim

# Sample text
text = "hello world"
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Character-to-index mappings
char_to_ix = {ch: i for i, ch in enumerate(chars)}
ix_to_char = {i: ch for i, ch in enumerate(chars)}

# Encode text
data = [char_to_ix[ch] for ch in text]

# Hyperparameters
input_size = vocab_size
hidden_size = 16
output_size = vocab_size
learning_rate = 0.01
num_epochs = 200

# One-hot encoding function
def one_hot(index, size):
  vec = torch.zeros(1, size)
  vec[0][index] = 1
  return vec

# RNN model using PyTorch nn.RNN
class RNNModel(nn.Module):
  def __init__(self, input_size, hidden_size, output_size):
    super(RNNModel, self).__init__()
    self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
    self.fc = nn.Linear(hidden_size, output_size)

  def forward(self, x, hidden):
    out, hidden = self.rnn(x, hidden)
    out = self.fc(out)
    return out, hidden

  def init_hidden(self):
    return torch.zeros(1, 1, hidden_size)

# Instantiate model, loss, optimizer
model = RNNModel(input_size, hidden_size, output_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
  hidden = model.init_hidden()
  total_loss = 0

  for i in range(len(data) - 1):
    input_tensor = one_hot(data[i], vocab_size).unsqueeze(0)  # shape (1, 1, vocab_size)
    target_tensor = torch.tensor([data[i + 1]])

    output, hidden = model(input_tensor, hidden.detach())
    loss = criterion(output.squeeze(0), target_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

  if (epoch + 1) % 20 == 0:
    print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")

# Generation function
def generate(start_char, length=10):
  model.eval()
  input_tensor = one_hot(char_to_ix[start_char], vocab_size).unsqueeze(0)
  hidden = model.init_hidden()
  result = start_char

  for _ in range(length):
    output, hidden = model(input_tensor, hidden)
    char_index = output[0, 0].argmax().item()
    char = ix_to_char[char_index]
    result += char
    input_tensor = one_hot(char_index, vocab_size).unsqueeze(0)

  return result

  #===========================================

import numpy as np
import matplotlib.pyplot as plt

def generate_with_visualization(start_char, length=10):
  model.eval()
  input_tensor = one_hot(char_to_ix[start_char], vocab_size).unsqueeze(0)
  hidden = model.init_hidden()
  result = start_char

  hidden_states = []

  for _ in range(length):
    output, hidden = model(input_tensor, hidden)

    h_state = hidden.squeeze(0).squeeze(0).detach().numpy()
    hidden_states.append(h_state)

    char_index = output[0, 0].argmax().item()
    char = ix_to_char[char_index]
    result += char
    input_tensor = one_hot(char_index, vocab_size).unsqueeze(0)

  print("Generated text:", result)

  # Plot hidden state activations
  hidden_states = np.array(hidden_states)
  plt.figure(figsize=(12, 6))
  plt.imshow(hidden_states.T, aspect='auto', cmap='inferno')
  plt.colorbar(label="Activation")
  plt.xlabel("Time Step")
  plt.ylabel("Hidden Unit")
  plt.title("Vanilla RNN Hidden State Activations Over Time")
  plt.xticks(range(length), list(result[1:]))
  plt.show()
  
if __name__ == "__main__":
  if 0:
    print("Generated text:", generate('h', 20))
  elif 1:
    # Run GRU with visualization
    generate_with_visualization('h', 20)

