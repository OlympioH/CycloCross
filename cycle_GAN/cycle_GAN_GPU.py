import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os
from evaluation import evaluate

# Set random seed for reproducibility

# Check if a GPU is available and set the device accordingly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
TRAINING_STEPS = 20001
batch_size = 128
nfilt = 256
learning_rate = 1e-05 #Try much higher LR?
lambda_cycle = 1
lambda_gp = 1
add_noise = False
use_bn = True
losses = np.array([])

# Load data
x1 = np.loadtxt('../data/Macaque_total_TF.h5ad').X
x2 = np.loadtxt('../data/Mouse_total_TF.h5ad').X

def compute_gradient_penalty(D, real_samples, fake_samples):
    alpha = torch.rand((real_samples.size(0), 1)).to(device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.ones(real_samples.size(0), 1, requires_grad=False).to(device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

# %%
# x1_embedding = TSNE(perplexity = 10).fit_transform(x1)

# labels_human_2 = np.loadtxt(path+'single_cell_sorted/cell_type_human_2_g100_c5.txt', dtype=str)
# labels_human_1 = np.loadtxt(path+'single_cell_sorted/cell_type_human_1_g100_c5.txt', dtype=str)

# #Convert text labels to numeric
# unique_labels_human = set(labels_human_2)
# label_to_num_human_2 = {'ESC':0, 'iMeLC':1, 'd10':2, 'd20':3, 'd30':4, 'd40':5}
# label_to_num_human_1 = {'iPSC':0, 'iMeLC':1, 'd05':2, 'd10':3, 'd15':4, 'd20':5, 'd40':6}
# numeric_labels_human_2 = [label_to_num_human_2[label] for label in labels_human_2]
# numeric_labels_human_1 = [label_to_num_human_1[label] for label in labels_human_1]

# labels_monkey = np.loadtxt('cell_type_monkey_g200_c20.txt', dtype=str)
# labels_mouse = np.loadtxt('cell_type_mouse_g200_c20.txt', dtype=str)[:1739]

# #Convert text labels to numeric
# unique_labels_mouse = set(labels_mouse)
# label_to_num_mouse = {'EpiLC':0, 'd20':1, 'd40':2}
# numeric_labels_mouse = [label_to_num_mouse[label] for label in labels_mouse]

# unique_labels_monkey = set(labels_monkey)
# label_to_num_monkey = {'ESC':0, 'd10':1, 'd20':2, 'd40':3, 'd60':4, 'd80': 5}
# numeric_labels_monkey = [label_to_num_monkey[label] for label in labels_monkey]

# plt.scatter(
#     x1_embedding[:, 0],
#     x1_embedding[:, 1],
#     c=numeric_labels_monkey,
#     cmap='coolwarm',
#     alpha=0.5,
# )

# # # plt.scatter(
# # #     x2_embedding[:, 0],
# # #     x2_embedding[:, 1],
# # #     c=numeric_labels,
# # #     cmap="magma_r",
# # #     label="mouse",
# # #     alpha=0.5,
# # # )
# #handles_human_1 = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='iPSC'), plt.scatter([], [], color=plt.cm.coolwarm(1/6), label='iMeLC'), plt.scatter([], [], color=plt.cm.coolwarm(2/6), label='d05'), plt.scatter([], [], color=plt.cm.coolwarm(3/6), label='d10'),
#   #           plt.scatter([], [], color=plt.cm.coolwarm(4/6), label='d15'), plt.scatter([], [], color=plt.cm.coolwarm(5/6), label='d20'),  plt.scatter([], [], color=plt.cm.coolwarm(6/6), label='d40')]
# #handles_human_2 = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='ESC'), plt.scatter([], [], color=plt.cm.coolwarm(1/5), label='iMeLC'), plt.scatter([], [], color=plt.cm.coolwarm(2/5), label='d10'), plt.scatter([], [], color=plt.cm.coolwarm(3/5), label='d20'),
#           #   plt.scatter([], [], color=plt.cm.coolwarm(4/5), label='d30'), plt.scatter([], [], color=plt.cm.coolwarm(5/5), label='d40')]

# #handles_mouse = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='EpiLC'), plt.scatter([], [], color=plt.cm.coolwarm(1/2), label='d20'), plt.scatter([], [], color=plt.cm.coolwarm(2/2), label='d40'), plt.scatter([], [],)] # color=plt.cm.coolwarm(3/3), label='d60')]
# handles_macaque = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='ESC'), plt.scatter([], [], color=plt.cm.coolwarm(1/5), label='d10'), plt.scatter([], [], color=plt.cm.coolwarm(2/5), label='d20'), plt.scatter([], [], color=plt.cm.coolwarm(3/5), label='d40'),
#             plt.scatter([], [], color=plt.cm.coolwarm(4/5), label='d60'), plt.scatter([], [], color=plt.cm.coolwarm(5/5), label='d80')]

# plt.legend(handles=handles_macaque, title='Macaque cells')
#%%

x1 = torch.tensor(x1, dtype=torch.float32).to(device)
x2 = torch.tensor(x2, dtype=torch.float32).to(device)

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

# Initialize networks and move them to the GPU
generator12 = Generator(x1.shape[1], nfilt, x2.shape[1]).to(device)
generator21 = Generator(x2.shape[1], nfilt, x1.shape[1]).to(device)
discriminator1 = Discriminator(x1.shape[1], nfilt * 2).to(device)
discriminator2 = Discriminator(x2.shape[1], nfilt * 2).to(device)

# generator12.load_state_dict(torch.load('/home/olympio/Documents/Boulot/Bio_NN/Experiments/Expe_2406_Humans_TF_batch_correct/generator12_weights_step_23791'))
# generator21.load_state_dict(torch.load('/home/olympio/Documents/Boulot/Bio_NN/Experiments/Expe_2406_Humans_TF_batch_correct/generator21_weights_step_23791'))
# discriminator1.load_state_dict(torch.load('/home/olympio/Documents/Boulot/Bio_NN/Experiments/Expe_2406_Humans_TF_batch_correct/discriminator1_weights_step_23791'))
# discriminator2.load_state_dict(torch.load('/home/olympio/Documents/Boulot/Bio_NN/Experiments/Expe_2406_Humans_TF_batch_correct/discriminator2_weights_step_23791'))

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

    real_labels = torch.ones(batch_size, 1, device=device)
    fake_labels = torch.zeros(batch_size, 1, device=device)

    # Discriminator losses
    d_real_loss1 = adversarial_loss(discriminator1(batch_x1), real_labels)
    d_fake_loss1 = adversarial_loss(discriminator1(fake1.detach()), fake_labels)
    d_real_loss2 = adversarial_loss(discriminator2(batch_x2), real_labels)
    d_fake_loss2 = adversarial_loss(discriminator2(fake2.detach()), fake_labels)
    
    gp1 = compute_gradient_penalty(discriminator1, batch_x1.data, fake1.data)
    gp2 = compute_gradient_penalty(discriminator2, batch_x2.data, fake2.data)

    d_loss = (d_real_loss1 + d_fake_loss1 + d_real_loss2 + d_fake_loss2) / 4 + lambda_gp * gp1 + lambda_gp*gp2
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

    #Both GP and weight clipping?
    for p in discriminator1.parameters():
        p.data.clamp_(-0.05, 0.05)
    for p in discriminator2.parameters():
        p.data.clamp_(-0.05, 0.05)

    losses = np.append(losses, g_loss.detach().cpu().numpy())
    
    # if step % 5000 ==0 and step!= 0:
        # torch.save(generator12.state_dict(), f'generator12_weights_step_{step}')
        # torch.save(generator21.state_dict(), f'generator21_weights_step_{step}')
        # torch.save(discriminator1.state_dict(), f'discriminator1_weights_step_{step}')
        # torch.save(discriminator2.state_dict(), f'discriminator2_weights_step_{step}')
    
    if step % 250 == 0:
        print(f"Step {step}, Discriminator (including GP) Loss: {d_loss.item()}, Generator Loss: {g_loss.item()}, Cycle Loss: {cycle_loss_val.item()}, GP Loss:{(gp1+gp2).item()} ")
        with torch.no_grad():
            subsample_id_1 = np.random.choice(x1.shape[0], x1.shape[0]//4, replace = False)
            #subsample_id_2 = np.random.choice(x2.shape[0], x2.shape[0]//4, replace = False)
            output_fake1 = generator21(x2)
            #output_fake2 = generator12(x1)
            euclidean, cosine, rf_auroc = evaluate(x1.detach().cpu().numpy(), output_fake1.detach().cpu().numpy())
            
            embedded_cells = TSNE().fit_transform(np.concatenate((x1[subsample_id_1].detach().cpu().numpy(), output_fake1.detach().cpu().numpy()), axis=0))
            real_embedding = embedded_cells[0 : x1.shape[0]//4, :]
            fake_embedding = embedded_cells[x1.shape[0]//4 :, :]
            plt.figure()
            plt.scatter(
                real_embedding[:, 0],
                real_embedding[:, 1],
                c="blue",
                label="real",
                alpha=0.8,
            )
    
            plt.scatter(
                fake_embedding[:, 0],
                fake_embedding[:, 1],
                marker = 's',
                c="red",
                label="fake",
                alpha=0.3,
            )
            plt.legend()
            plt.title(f'TSNE, Monkey from mouse, step {step}, ED {np.round(euclidean, decimals = 2)}, AUR = {np.round(rf_auroc, decimals = 4)}')
            plt.savefig(f'results/TSNE_step_{step}')
            
            plt.figure()
            plt.plot(losses)
            plt.savefig(f'results/losses_step_{step}')
    
        
        
# Generate output
with torch.no_grad():
    output_fake2 = generator12(x1)
    output_fake1 = generator21(x2)
    
#%% Plot with time stamps

# output_fake1 = generator21(x2)
# output_fake2 = generator12(x1)
# embedded_cells = TSNE().fit_transform(np.concatenate((x1.cpu().detach().numpy(), output_fake1.cpu().detach().numpy()), axis=0))
# real_embedding = embedded_cells[0 : x1.shape[0], :]
# fake_embedding = embedded_cells[x1.shape[0] :, :]
# labels_monkey = np.loadtxt('cell_type_monkey_g200_c20.txt', dtype=str)
# labels_mouse = np.loadtxt('cell_type_mouse_g200_c20.txt', dtype=str)

# #Convert text labels to numeric
# unique_labels_mouse = set(labels_mouse)
# label_to_num_mouse = {'EpiLC':0, 'd20':1, 'd40':2, 'd60':3}
# numeric_labels_mouse = [label_to_num_mouse[label] for label in labels_mouse]

# unique_labels_monkey = set(labels_monkey)
# label_to_num_monkey = {'ESC':0, 'd10':1, 'd20':2, 'd40':3, 'd60':4, 'd80': 5}
# numeric_labels_monkey = [label_to_num_monkey[label] for label in labels_monkey]

# plt.scatter(
#     real_embedding[:, 0],
#     real_embedding[:, 1],
#     #c=numeric_labels_mouse,
#     #cmap='coolwarm',
#     c='k',
#     #label="mouse",
#     alpha=0.1,
# )

# plt.scatter(
#     fake_embedding[:, 0],
#     fake_embedding[:, 1],
#     c=np.array(numeric_labels_mouse),
#     cmap="coolwarm",
#     #c='k',
#     marker='s',
#     #label="mouse",
#     alpha=0.5,
# )


# handles = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='EpiLC'), plt.scatter([], [], color=plt.cm.coolwarm(1/3), label='d20'), plt.scatter([], [], color=plt.cm.coolwarm(2/3), label='d40'), plt.scatter([], [], color=plt.cm.coolwarm(3/3), label='d60')]
# #handles = [plt.scatter([], [], color=plt.cm.coolwarm(0), label='ESC'), plt.scatter([], [], color=plt.cm.coolwarm(1/5), label='d10'), plt.scatter([], [], color=plt.cm.coolwarm(2/5), label='d20'), plt.scatter([], [], color=plt.cm.coolwarm(3/5), label='d40'),
#           #plt.scatter([], [], color=plt.cm.coolwarm(4/5), label='d60'), plt.scatter([], [], color=plt.cm.coolwarm(5/5), label='d80')]
# plt.legend(handles=handles, title='Fake monkey cells')

#%%
from evaluation import plot_gene_TS_mouse, plot_gene_TS_monkey, plot_gene_TS_bulk
import pandas as pd

gene_list_mouse = np.loadtxt(path+'single_cell_sorted/mutual_genes_g100_c5_TF_bknn_correct.txt', dtype=str)
gene_list_monkey = np.loadtxt(path+'single_cell_sorted/mutual_genes_g100_c5_TF_bknn_correct.txt', dtype=str)
labels_monkey = np.loadtxt('cell_type_monkey_g200_c20.txt', dtype=str)
labels_mouse = np.loadtxt('cell_type_mouse_g200_c20.txt', dtype=str)[:1739]

big_table = pd.read_csv(path+'bulk/Shared_table_before_log_include0.tsv', sep='\t')
table_mouse = pd.read_csv(path+'bulk/polished_GSE67259_expression_mouse_before_log.txt', delimiter = '\t')

important_gene_list = ["TFAP2C", "POU5F1", "MIXL1", "EOMES", "SOX17", "KLF4", "PRDM14"] 

for gene in important_gene_list:
    X_mouse, GE_monkey_fake, GE_monkey_fake_std = plot_gene_TS_mouse(output_fake1.cpu().detach().numpy(), labels_mouse, gene_list_monkey, gene)
    X_monkey, GE_monkey_real, GE_monkey_real_std = plot_gene_TS_monkey(x1.cpu().detach().numpy(), labels_monkey, gene_list_monkey, gene)
    X_monkey, GE_mouse_fake, GE_mouse_fake_std = plot_gene_TS_monkey(output_fake2.cpu().detach().numpy(), labels_monkey, gene_list_mouse, gene)
    X_mouse, GE_mouse_real, GE_mouse_real_std = plot_gene_TS_mouse(x2.cpu().detach().numpy(), labels_mouse, gene_list_mouse, gene)
    
    X_bulk_monkey, GE_bulk_monkey = plot_gene_TS_bulk(gene, "macaque", big_table)
    X_bulk_mouse, GE_bulk_mouse = plot_gene_TS_bulk(gene, "mouse", table_mouse)
    
    plt.figure()
    plt.errorbar(X_mouse, GE_monkey_fake, GE_monkey_fake_std/3, label='Fake monkey')
    plt.errorbar(X_monkey, GE_monkey_real, GE_monkey_real_std/3, label='Real monkey')
    #plt.errorbar(X_monkey, GE_mouse_fake, GE_mouse_fake_std/3, label='Fake mouse')
    #plt.errorbar(X_mouse, GE_mouse_real, GE_mouse_real_std/3, label='Real mouse')
    plt.plot(X_bulk_monkey, GE_bulk_monkey, linestyle='dashed', linewidth = 3, label='Bulk monkey')
   # plt.plot(X_bulk_mouse, GE_bulk_mouse/3, linestyle='dashed', linewidth = 3, label='Bulk mouse')
    plt.xlabel('Time (days)')
    plt.ylabel('log-normalized expression level')
    plt.legend()
    plt.title(f'Evolution of expression of gene {gene} across differentiation')
    plt.savefig(f'expression_gene_{gene}_mouse')

