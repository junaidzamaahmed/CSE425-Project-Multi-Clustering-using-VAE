"""
Variational Autoencoder (VAE) Model
Implements a VAE for learning latent representations of song lyrics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple


class VAE(nn.Module):
    """
    Variational Autoencoder for lyrics representation learning.
    
    Architecture:
        - Encoder: Maps input to latent distribution (mu, logvar)
        - Reparameterization: Samples from latent distribution
        - Decoder: Reconstructs input from latent sample
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = None, latent_dim: int = 64):
        """
        Initialize the VAE model.
        
        Args:
            input_dim (int): Dimension of input features (TF-IDF vector size)
            hidden_dims (list, optional): List of hidden layer dimensions for encoder/decoder
            latent_dim (int): Dimension of latent space
        """
        super(VAE, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Default hidden dimensions if not specified
        if hidden_dims is None:
            hidden_dims = [2048, 1024, 512, 256]
        
        self.hidden_dims = hidden_dims
        
        # Build Encoder
        encoder_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Build Decoder
        decoder_layers = []
        
        # First layer from latent to first hidden dimension
        decoder_layers.extend([
            nn.Linear(latent_dim, hidden_dims[-1]),
            nn.BatchNorm1d(hidden_dims[-1]),
            nn.ReLU(),
            nn.Dropout(0.2)
        ])
        
        # Reverse the hidden dimensions for decoder
        reversed_hidden = list(reversed(hidden_dims[:-1]))
        prev_dim = hidden_dims[-1]
        
        for hidden_dim in reversed_hidden:
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Final layer to reconstruct input
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
        
    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Encode input to latent distribution parameters.
        
        Args:
            x (Tensor): Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Tuple[Tensor, Tensor]: Mean (mu) and log variance (logvar) of latent distribution
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick: sample from N(mu, var) using N(0, 1).
        
        z = mu + sigma * epsilon
        where sigma = exp(0.5 * logvar) and epsilon ~ N(0, 1)
        
        Args:
            mu (Tensor): Mean of latent distribution
            logvar (Tensor): Log variance of latent distribution
            
        Returns:
            Tensor: Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z: Tensor) -> Tensor:
        """
        Decode latent vector to reconstruct input.
        
        Args:
            z (Tensor): Latent vector of shape (batch_size, latent_dim)
            
        Returns:
            Tensor: Reconstructed input
        """
        return self.decoder(z)
    
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Forward pass through VAE.
        
        Args:
            x (Tensor): Input tensor
            
        Returns:
            Tuple[Tensor, Tensor, Tensor]: (reconstructed_x, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed_x = self.decode(z)
        return reconstructed_x, mu, logvar
    
    def get_latent(self, x: Tensor) -> Tensor:
        """
        Get latent representation (mean of latent distribution).
        
        Args:
            x (Tensor): Input tensor
            
        Returns:
            Tensor: Latent representation
        """
        mu, _ = self.encode(x)
        return mu


def vae_loss_function(reconstructed_x: Tensor, x: Tensor, mu: Tensor, logvar: Tensor, 
                      beta: float = 1.0) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Calculate VAE loss: Reconstruction Loss + KL Divergence.
    
    Loss = MSE(x, reconstructed_x) + beta * KL(N(mu, var) || N(0, 1))
    
    KL Divergence for diagonal Gaussian:
    KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    
    Args:
        reconstructed_x (Tensor): Reconstructed input
        x (Tensor): Original input
        mu (Tensor): Mean of latent distribution
        logvar (Tensor): Log variance of latent distribution
        beta (float): Weight for KL divergence term (beta-VAE)
        
    Returns:
        Tuple[Tensor, Tensor, Tensor]: (total_loss, reconstruction_loss, kl_divergence)
    """
    # Reconstruction loss (MSE)
    reconstruction_loss = F.mse_loss(reconstructed_x, x, reduction='sum')
    
    # KL divergence
    # -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss
    total_loss = reconstruction_loss + beta * kl_divergence
    
    return total_loss, reconstruction_loss, kl_divergence


def vae_loss_function_bce(reconstructed_x: Tensor, x: Tensor, mu: Tensor, logvar: Tensor,
                          beta: float = 1.0) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Alternative VAE loss using Binary Cross-Entropy for reconstruction.
    
    Useful when input is normalized to [0, 1] range.
    
    Args:
        reconstructed_x (Tensor): Reconstructed input
        x (Tensor): Original input
        mu (Tensor): Mean of latent distribution
        logvar (Tensor): Log variance of latent distribution
        beta (float): Weight for KL divergence term
        
    Returns:
        Tuple[Tensor, Tensor, Tensor]: (total_loss, reconstruction_loss, kl_divergence)
    """
    # Reconstruction loss (BCE)
    reconstruction_loss = F.binary_cross_entropy_with_logits(
        reconstructed_x, x, reduction='sum'
    )
    
    # KL divergence
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss
    total_loss = reconstruction_loss + beta * kl_divergence
    
    return total_loss, reconstruction_loss, kl_divergence


class BetaScheduler:
    """
    Beta annealing scheduler for beta-VAE.
    Gradually increases beta from 0 to target value during training.
    """
    
    def __init__(self, n_epochs: int, target_beta: float = 1.0, mode: str = 'linear'):
        """
        Initialize beta scheduler.
        
        Args:
            n_epochs (int): Total number of training epochs
            target_beta (float): Target beta value
            mode (str): Annealing mode ('linear', 'constant', 'cyclical')
        """
        self.n_epochs = n_epochs
        self.target_beta = target_beta
        self.mode = mode
        
    def get_beta(self, epoch: int) -> float:
        """
        Get beta value for current epoch.
        
        Args:
            epoch (int): Current epoch
            
        Returns:
            float: Beta value
        """
        if self.mode == 'constant':
            return self.target_beta
        elif self.mode == 'linear':
            return min(self.target_beta, (epoch / (self.n_epochs * 0.5)) * self.target_beta)
        elif self.mode == 'cyclical':
            cycle = 4
            period = self.n_epochs // cycle
            return min(self.target_beta, ((epoch % period) / period) * self.target_beta)
        else:
            return self.target_beta


if __name__ == "__main__":
    # Test the VAE model
    input_dim = 5000  # TF-IDF features
    latent_dim = 64
    batch_size = 32
    
    # Create model
    model = VAE(input_dim=input_dim, latent_dim=latent_dim)
    
    print("VAE Model Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(batch_size, input_dim)
    reconstructed_x, mu, logvar = model(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Reconstructed shape: {reconstructed_x.shape}")
    print(f"Latent mu shape: {mu.shape}")
    print(f"Latent logvar shape: {logvar.shape}")
    
    # Test loss calculation
    total_loss, recon_loss, kl_div = vae_loss_function(reconstructed_x, x, mu, logvar)
    
    print(f"\nTotal loss: {total_loss.item():.4f}")
    print(f"Reconstruction loss: {recon_loss.item():.4f}")
    print(f"KL divergence: {kl_div.item():.4f}")
    
    # Test latent extraction
    latent = model.get_latent(x)
    print(f"\nLatent representation shape: {latent.shape}")
