import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# Set random seed for reproducibility
torch.manual_seed(42)

# Hyperparameters
TRAINING_STEPS = 20000
batch_size = 64
nfilt = 256
learning_rate = 0.0001
lambda_cycle = 1
#lambda_correspondence = 1
add_noise = False
use_bn = True
losses=np.array([])

#Load data
path = '/run/user/1000/gvfs/smb-share:server=10.238.78.59,share=math-nas-folder1/HiraokaGr/Tokuta/olympio/2025-06-04/'
x1 = np.loadtxt(path+'single_cell_sorted/monkey_sc_g200_c20.txt')
x2 = np.loadtxt(path+'single_cell_sorted/mouse_sc_g200_c20.txt')
x1=torch.tensor(x1, dtype=torch.float32)
x2=torch.tensor(x2, dtype=torch.float32)
#%%


# DataLoader
class Loader:
    def __init__(self, data, shuffle=False):
        self.data = data
        self.shuffle = shuffle
        self.start = 0
        self.epoch = 0

    def next_batch(self, batch_size):
        if self.start + batch_size < len(self.data):
            batch = self.data[self.start:self.start + batch_size]
            self.start += batch_size
        else:
            self.epoch += 1
            if self.shuffle:
                self.data = self.data[torch.randperm(len(self.data))]      
            self.start = 0
            batch = self.data[self.start:batch_size]
            #self.start = (self.start + batch_size) % len(self.data)

        return batch

load1 = Loader(x1, shuffle=True)
load2 = Loader(x2, shuffle=True)

# Generator and Discriminator Networks
class Generator(nn.Module):
    def __init__(self, input_dim, nfilt, output_dim):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(input_dim, nfilt)
        self.fc2 = nn.Linear(nfilt, nfilt * 2)
        self.fc3 = nn.Linear(nfilt * 2, nfilt * 4)
        self.fc4 = nn.Linear(nfilt * 4, output_dim)
        self.bn1 = nn.BatchNorm1d(nfilt)
        self.bn2 = nn.BatchNorm1d(nfilt * 2)
        self.bn3 = nn.BatchNorm1d(nfilt * 4)

    def forward(self, x):
        h1 = F.leaky_relu(self.bn1(self.fc1(x)))
        h2 = F.leaky_relu(self.bn2(self.fc2(h1)))
        h3 = F.leaky_relu(self.bn3(self.fc3(h2)))
        out = self.fc4(h3)
        return out

class Discriminator(nn.Module):
    def __init__(self, input_dim, nfilt):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(input_dim, nfilt * 4)
        self.fc2 = nn.Linear(nfilt * 4, nfilt * 2)
        self.fc3 = nn.Linear(nfilt * 2, nfilt)
        self.fc4 = nn.Linear(nfilt, 1)
        self.bn2 = nn.BatchNorm1d(nfilt * 2)
        self.bn3 = nn.BatchNorm1d(nfilt)

    def forward(self, x):
        h1 = F.leaky_relu(self.fc1(x))
        h2 = F.leaky_relu(self.bn2(self.fc2(h1)))
        h3 = F.leaky_relu(self.bn3(self.fc3(h2)))
        out = self.fc4(h3)
        return out

# Initialize networks
generator12 = Generator(x1.shape[1], nfilt, x2.shape[1])
generator21 = Generator(x2.shape[1], nfilt, x1.shape[1])
discriminator1 = Discriminator(x1.shape[1], nfilt * 2)
discriminator2 = Discriminator(x2.shape[1], nfilt * 2)

# Loss and optimizers
adversarial_loss = nn.BCEWithLogitsLoss()
cycle_loss = nn.MSELoss()

optimizer_G = optim.Adam(list(generator12.parameters()) + list(generator21.parameters()), lr=learning_rate)
optimizer_D = optim.Adam(list(discriminator1.parameters()) + list(discriminator2.parameters()), lr=learning_rate)

# Training loop
for step in range(TRAINING_STEPS):
    # Fetch data
    batch_x1 = load1.next_batch(batch_size)
    batch_x2 = load2.next_batch(batch_size)

    # Generate fake samples
    fake2 = generator12(batch_x1)
    fake1 = generator21(batch_x2)

    # Train discriminators
    optimizer_D.zero_grad()

    real_labels = torch.ones(batch_size, 1)
    fake_labels = torch.zeros(batch_size, 1)

    # Discriminator losses
    d_real_loss1 = adversarial_loss(discriminator1(batch_x1), real_labels)
    d_fake_loss1 = adversarial_loss(discriminator1(fake1.detach()), fake_labels)
    d_real_loss2 = adversarial_loss(discriminator2(batch_x2), real_labels)
    d_fake_loss2 = adversarial_loss(discriminator2(fake2.detach()), fake_labels)

    d_loss = (d_real_loss1 + d_fake_loss1 + d_real_loss2 + d_fake_loss2) / 4
    d_loss.backward()
    optimizer_D.step()

    # Train generators
    optimizer_G.zero_grad()

    # Generator adversarial loss
    g_fake_loss1 = adversarial_loss(discriminator1(fake1), real_labels)
    g_fake_loss2 = adversarial_loss(discriminator2(fake2), real_labels)

    # Cycle loss
    cycle1 = generator21(fake2)
    cycle2 = generator12(fake1)
    cycle_loss_val = cycle_loss(cycle1, batch_x1) + cycle_loss(cycle2, batch_x2)

    # Total generator loss
    g_loss = g_fake_loss1 + g_fake_loss2 + lambda_cycle * cycle_loss_val
    g_loss.backward()
    optimizer_G.step()
    for p in discriminator1.parameters():
            p.data.clamp_(-0.01, 0.01)
    for p in discriminator2.parameters():
            p.data.clamp_(-0.01, 0.01)
    losses = np.append(losses, g_loss.detach().numpy())
    if step % 10 == 0:
        print(f"Step {step}, Discriminator Loss: {d_loss.item()}, Generator Loss: {g_loss.item()}")

# Generate output
with torch.no_grad():
    output_fake2 = generator12(x1)
    output_fake1 = generator21(x2)


#%%