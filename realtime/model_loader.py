import torch
import torch.nn as nn
from pathlib import Path


class BaselineCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 128),
            nn.ReLU(),
            nn.Linear(128, 7)
        )

    def forward(self, x):
        return self.network(x)


def load_model():

    model_path = (
        Path(__file__).resolve().parents[1]
        / "baseline"
        / "results"
        / "best_model.pth"
    )

    model = BaselineCNN()

    weights = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


if __name__ == "__main__":

    model = load_model()

    print("Model loaded successfully")

    sample = torch.randn(1, 1, 48, 48)

    with torch.no_grad():
        output = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_params)