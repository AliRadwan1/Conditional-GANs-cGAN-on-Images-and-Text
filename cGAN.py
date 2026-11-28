"""
Conditional Generative Adversarial Network (cGAN) Module.

Implements a multilayer perceptron (MLP) Generator and Discriminator in PyTorch
for 784-dimensional flattened inputs (28x28 grayscale images or 784-word bag-of-words
vectors). Supports class conditioning on both networks as well as an unconditional
Discriminator mode for ablation studies.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """Conditional Generator MLP that maps latent noise and class labels to 784-D samples.

    Architecture:
        Input (z_dim + num_classes) -> Linear(256) -> LeakyReLU(0.2)
        -> Linear(512) -> LeakyReLU(0.2)
        -> Linear(784) -> Sigmoid
    """

    def __init__(self, num_classes: int, z_dim: int = 100) -> None:
        """Initializes the Generator network.

        Args:
            num_classes: Total number of target classes (K), e.g., 10 for Fashion-MNIST
                or 6 for Emotion.
            z_dim: Dimensionality of the input latent noise vector. Defaults to 100.
        """
        super().__init__()

        self.z_dim = z_dim
        self.num_classes = num_classes
        self.input_size = z_dim + num_classes

        self.mlp = nn.Sequential(
            nn.Linear(self.input_size, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 784),
            nn.Sigmoid(),  # Squashes output features into [0, 1]
        )

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Generates synthetic 784-dimensional samples conditioned on class labels.

        Args:
            z: Latent noise tensor of shape (batch_size, z_dim).
            y: Integer class index tensor of shape (batch_size,).

        Returns:
            Generated sample tensor of shape (batch_size, 784) with values in [0, 1].
        """
        # Convert integer labels into float one-hot vectors on the same device as y
        y_hot = F.one_hot(y.long(), num_classes=self.num_classes).float()

        # Concatenate noise and class conditioning along the feature dimension
        combined_input = torch.cat((z, y_hot), dim=1)
        return self.mlp(combined_input)


class Discriminator(nn.Module):
    """Discriminator MLP that predicts real/fake logits for 784-D samples.

    Supports both conditional mode (judging (x, y) pairs) and unconditional mode
    (judging x alone) for ablation experiments.

    Architecture:
        Input (784 + num_classes if conditional else 784)
        -> Linear(512) -> LeakyReLU(0.2) -> Dropout(0.3)
        -> Linear(256) -> LeakyReLU(0.2) -> Dropout(0.3)
        -> Linear(1) (raw logit)
    """

    def __init__(self, num_classes: int, conditional: bool = True) -> None:
        """Initializes the Discriminator network.

        Args:
            num_classes: Total number of target classes (K).
            conditional: If True, concatenates one-hot class labels to the input x.
                If False, evaluates x without label conditioning. Defaults to True.
        """
        super().__init__()

        self.num_classes = num_classes
        self.conditional = conditional
        self.input_size = (784 + self.num_classes) if self.conditional else 784

        self.mlp = nn.Sequential(
            nn.Linear(self.input_size, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),  # Raw logit output for BCEWithLogitsLoss
        )

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes real/fake logits for a batch of samples.

        Args:
            x: Flattened input data tensor of shape (batch_size, 784).
            y: Integer class index tensor of shape (batch_size,). Required when
                conditional=True; ignored when conditional=False.

        Returns:
            Unnormalized logit tensor of shape (batch_size, 1).

        Raises:
            ValueError: If conditional=True and y is None.
        """
        if self.conditional:
            if y is None:
                raise ValueError("Class labels 'y' must be provided when conditional=True.")

            # One-hot encode labels and concatenate with input features
            y_hot = F.one_hot(y.long(), num_classes=self.num_classes).float()
            model_input = torch.cat((x, y_hot), dim=1)
        else:
            model_input = x

        return self.mlp(model_input)


if __name__ == "__main__":
    # Sanity checks for shapes, output ranges, and conditional/unconditional modes
    torch.manual_seed(42)
    batch_size = 16
    z_dim = 100

    for num_classes in [10, 6]:
        z = torch.randn(batch_size, z_dim)
        y = torch.randint(0, num_classes, (batch_size,))

        # 1. Verify Generator output shape and [0, 1] value range
        G = Generator(num_classes=num_classes, z_dim=z_dim)
        fake_x = G(z, y)
        assert fake_x.shape == (batch_size, 784), f"Expected (16, 784), got {fake_x.shape}"
        assert 0.0 <= fake_x.min() and fake_x.max() <= 1.0, "Generator output out of [0, 1]"

        # 2. Verify Conditional Discriminator
        D_cond = Discriminator(num_classes=num_classes, conditional=True)
        out_cond = D_cond(fake_x, y)
        assert out_cond.shape == (batch_size, 1), f"Expected (16, 1), got {out_cond.shape}"

        # 3. Verify Unconditional Discriminator (ablation mode)
        D_uncond = Discriminator(num_classes=num_classes, conditional=False)
        out_uncond = D_uncond(fake_x)
        assert out_uncond.shape == (batch_size, 1), f"Expected (16, 1), got {out_uncond.shape}"

    print("All cGAN architecture checks passed!")