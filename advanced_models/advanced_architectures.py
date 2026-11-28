"""
Advanced Neural Architectures Module for Project 35:
1. LSTM Event Model: Predicts package handling sequences (e.g. Infeed -> Scan -> Chute Impact -> Damage Divert)
   and models step vs sigmoid vs tanh gate behaviors.
2. VAE (Variational Autoencoder) / GAN Cardboard Damage Defect Augmenter with 2D Latent Space Visualization.
3. 2D and 3D Convolution Visualizer showing kernel slide, feature map compression, and temporal depth channels.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. 2D and 3D Convolution Demonstrator & Feature Map Visualizer
# -----------------------------------------------------------------------------
class ConvOperationsVisualizer:
    @staticmethod
    def demonstrate_convolutions(save_dir="runs/visualizations"):
        os.makedirs(save_dir, exist_ok=True)
        print("[*] Generating 2D & 3D Convolution Visualizations...")

        # 2D Conv: Input (Batch=1, Channels=3, H=64, W=64), Conv2d 3x3
        conv2d = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1)
        x_2d = torch.randn(1, 3, 64, 64)
        out_2d = conv2d(x_2d)

        # 3D Conv: Spatio-temporal conveyor motion (Batch=1, Channels=3, Frames=8, H=32, W=32)
        conv3d = nn.Conv3d(in_channels=3, out_channels=4, kernel_size=(3, 3, 3), stride=1, padding=1)
        x_3d = torch.randn(1, 3, 8, 32, 32)
        out_3d = conv3d(x_3d)

        # Plot 2D feature maps
        fig, axes = plt.subplots(2, 4, figsize=(10, 5))
        fig.suptitle("2D Convolution: 8 Warehouse Cardboard Surface Feature Maps", fontsize=12)
        for i in range(8):
            r, c = divmod(i, 4)
            fmap = out_2d[0, i].detach().numpy()
            axes[r, c].imshow(fmap, cmap='viridis')
            axes[r, c].set_title(f"Kernel #{i+1}")
            axes[r, c].axis('off')
        plt.tight_layout()
        f2d_path = os.path.join(save_dir, "conv2d_feature_maps.png")
        plt.savefig(f2d_path, dpi=150)
        plt.close()

        # Plot 3D convolution temporal slices
        fig, axes = plt.subplots(1, 8, figsize=(16, 2.5))
        fig.suptitle("3D Spatio-Temporal Convolution: 8 Conveyor Motion Slices", fontsize=12)
        for t in range(8):
            slice_map = out_3d[0, 0, t].detach().numpy()
            axes[t].imshow(slice_map, cmap='plasma')
            axes[t].set_title(f"Time T={t}")
            axes[t].axis('off')
        plt.tight_layout()
        f3d_path = os.path.join(save_dir, "conv3d_temporal_slices.png")
        plt.savefig(f3d_path, dpi=150)
        plt.close()
        print(f"  [+] Saved 2D Conv Maps -> {f2d_path}")
        print(f"  [+] Saved 3D Conv Slices -> {f3d_path}")


# -----------------------------------------------------------------------------
# 2. LSTM Conveyor Handling Event Sequence Model
# -----------------------------------------------------------------------------
class HandlingEventLSTM(nn.Module):
    """
    Predicts downstream logistics anomalies from sequential telemetry:
    Input: [Belt_Speed, Laser_Height, Impact_Sensor, Vibration] over 10 timestamps.
    Output: Handling Event State (0: Smooth Transport, 1: Chute Jam, 2: Impact Crush)
    """
    def __init__(self, input_dim=4, hidden_dim=16, num_classes=3, num_layers=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        # Take final sequence state
        logits = self.fc(out[:, -1, :])
        return logits


def train_and_visualize_lstm(save_dir="runs/visualizations"):
    os.makedirs(save_dir, exist_ok=True)
    print("\n[*] Training LSTM Handling Event Sequence Model...")
    torch.manual_seed(42)
    np.random.seed(42)

    # Generate synthetic telemetry sequence: 120 samples, 10 time steps, 4 features
    X = np.random.randn(120, 10, 4).astype(np.float32)
    # Target class logic: If feature 2 (impact sensor) has high spike -> Class 2 (Impact Crush)
    Y = np.zeros(120, dtype=np.int64)
    for i in range(120):
        if np.max(X[i, :, 2]) > 1.2:
            Y[i] = 2 # Impact crush
        elif np.mean(X[i, :, 0]) < -0.5:
            Y[i] = 1 # Belt Chute Jam
        else:
            Y[i] = 0 # Smooth

    X_t = torch.tensor(X)
    Y_t = torch.tensor(Y)

    model = HandlingEventLSTM(input_dim=4, hidden_dim=16, num_classes=3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.02)

    losses = []
    for epoch in range(60):
        optimizer.zero_grad()
        out = model(X_t)
        loss = criterion(out, Y_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Plot LSTM Training & Gate Activation Comparison (Step, Sigmoid, Tanh)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(losses, color='royalblue', lw=2)
    ax1.set_title("LSTM Event Sequence Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross Entropy Loss")
    ax1.grid(True, alpha=0.3)

    # Gate activation comparison
    z = np.linspace(-5, 5, 200)
    step = np.heaviside(z, 0.5)
    sig = 1.0 / (1.0 + np.exp(-z))
    tnh = np.tanh(z)

    ax2.plot(z, step, '--', label='Binary Step', color='gray')
    ax2.plot(z, sig, label='Sigmoid (Gates: i, f, o)', color='crimson', lw=2)
    ax2.plot(z, tnh, label='Tanh (State Candidate g)', color='green', lw=2)
    ax2.set_title("Activation Functions in LSTM Gates")
    ax2.set_xlabel("Input Activation z")
    ax2.set_ylabel("f(z)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    lstm_plot_path = os.path.join(save_dir, "lstm_event_activation_analysis.png")
    plt.savefig(lstm_plot_path, dpi=150)
    plt.close()
    print(f"  [+] Saved LSTM Analysis & Gate Curves -> {lstm_plot_path}")


# -----------------------------------------------------------------------------
# 3. Variational Autoencoder (VAE) Cardboard Damage Defect Augmenter
# -----------------------------------------------------------------------------
class DamageDefectVAE(nn.Module):
    """
    VAE to learn the continuous latent manifold of package defects (tears, punctures, crushed corners)
    and synthesize novel augmented defect patterns.
    """
    def __init__(self, input_dim=64*64, latent_dim=2):
        super().__init__()
        # Encoder
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        # Decoder
        self.fc3 = nn.Linear(latent_dim, 128)
        self.fc4 = nn.Linear(128, input_dim)

    def encode(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


def vae_loss_function(recon_x, x, mu, logvar):
    # Reconstruction loss (BCE) + KL Divergence
    BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


def train_and_visualize_vae(save_dir="runs/visualizations"):
    os.makedirs(save_dir, exist_ok=True)
    print("\n[*] Training VAE Damage Defect Synthesizer & Latent Space Explorer...")
    torch.manual_seed(42)
    np.random.seed(42)

    # Synthetic 64x64 defect mask dataset (Punctures, Corner Dents, Tears)
    N = 200
    X = np.zeros((N, 64*64), dtype=np.float32)
    labels = []
    for i in range(N):
        img = np.zeros((64, 64), dtype=np.float32)
        defect_type = i % 3
        labels.append(defect_type)
        if defect_type == 0: # Circular puncture
            cx, cy = np.random.randint(20, 44, size=2)
            r = np.random.randint(6, 14)
            for y in range(64):
                for x in range(64):
                    if (x - cx)**2 + (y - cy)**2 <= r**2:
                        img[y, x] = 1.0
        elif defect_type == 1: # Corner crush (triangle)
            size = np.random.randint(15, 30)
            for y in range(size):
                for x in range(size - y):
                    img[y, x] = 1.0
        else: # Linear tear
            y0 = np.random.randint(10, 50)
            length = np.random.randint(15, 35)
            img[y0:y0+4, 10:10+length] = 1.0
        X[i] = img.flatten()

    X_t = torch.tensor(X)
    vae = DamageDefectVAE(input_dim=64*64, latent_dim=2)
    optimizer = optim.Adam(vae.parameters(), lr=0.003)

    for epoch in range(120):
        optimizer.zero_grad()
        recon, mu, logvar = vae(X_t)
        loss = vae_loss_function(recon, X_t, mu, logvar)
        loss.backward()
        optimizer.step()

    # Encode all samples and plot 2D Latent Space Manifold
    with torch.no_grad():
        mu, _ = vae.encode(X_t)
        mu_np = mu.numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    class_names = ["Puncture / Hole", "Crushed Corner", "Linear Tear"]
    colors = ['crimson', 'royalblue', 'forestgreen']

    for c in range(3):
        idx = [i for i, lbl in enumerate(labels) if lbl == c]
        ax1.scatter(mu_np[idx, 0], mu_np[idx, 1], label=class_names[c], color=colors[c], alpha=0.8, s=40)
    ax1.set_title("VAE 2D Latent Space Organization (Clustering of Defect Types)")
    ax1.set_xlabel("Latent Z_1")
    ax1.set_ylabel("Latent Z_2")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Synthesize novel augmented defects by sampling from latent space
    z_samples = torch.tensor([[-1.5, -1.0], [0.0, 0.0], [1.5, 1.0]], dtype=torch.float32)
    with torch.no_grad():
        synthetic_defects = vae.decode(z_samples).view(-1, 64, 64).numpy()

    grid = np.hstack([synthetic_defects[0], synthetic_defects[1], synthetic_defects[2]])
    ax2.imshow(grid, cmap='gray')
    ax2.set_title("VAE Synthetic Defect Augmentations (Z: -1.5, 0.0, +1.5)")
    ax2.axis('off')

    plt.tight_layout()
    vae_plot_path = os.path.join(save_dir, "vae_latent_defect_augmentation.png")
    plt.savefig(vae_plot_path, dpi=150)
    plt.close()
    print(f"  [+] Saved VAE Latent Visualization & Synthetic Augmentation -> {vae_plot_path}")


if __name__ == "__main__":
    out_dir = "runs/visualizations"
    ConvOperationsVisualizer.demonstrate_convolutions(out_dir)
    train_and_visualize_lstm(out_dir)
    train_and_visualize_vae(out_dir)
    print("\n[SUCCESS] All Advanced Model Architectures (LSTM, VAE, 2D/3D Conv) Generated Successfully.")
