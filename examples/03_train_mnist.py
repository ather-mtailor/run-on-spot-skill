# Example 3: Train a simple model (MNIST)
# Trains a CNN on MNIST for a few epochs, saves the model + training log.
# Shows a realistic training workflow with checkpoints and sync-back.
#
# Try: /run-on-spot examples/03_train_mnist.py --gpu T4 --sync-back ~/outputs --after-run delete
# Or:  "Train MNIST on a T4, bring back the model, delete the VM after"

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import json
import os
import time

output_dir = os.path.expanduser("~/outputs")
os.makedirs(output_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device}")


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# Data
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST("/tmp/data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("/tmp/data", train=False, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

# Model
model = SimpleCNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# Train
epochs = 3
log = {"epochs": [], "device": device}
start = time.time()

for epoch in range(1, epochs + 1):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Test
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            pred = model(data).argmax(dim=1)
            correct += pred.eq(target).sum().item()

    accuracy = correct / len(test_data) * 100
    avg_loss = total_loss / len(train_loader)
    elapsed = time.time() - start

    entry = {"epoch": epoch, "loss": round(avg_loss, 4), "accuracy": round(accuracy, 2), "elapsed_sec": round(elapsed, 1)}
    log["epochs"].append(entry)
    print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}% | {elapsed:.1f}s")

# Save
torch.save(model.state_dict(), os.path.join(output_dir, "mnist_model.pth"))
with open(os.path.join(output_dir, "training_log.json"), "w") as f:
    json.dump(log, f, indent=2)

print(f"\nModel saved to {output_dir}/mnist_model.pth")
print(f"Log saved to {output_dir}/training_log.json")
print(f"Total time: {time.time() - start:.1f}s")
