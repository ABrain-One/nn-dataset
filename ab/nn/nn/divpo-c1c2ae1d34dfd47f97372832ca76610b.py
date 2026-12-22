import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # In the following blocks, follow the pattern of:
            # nn.Conv2d + (optional) nn.BatchNorm2d + nn.ReLU
            # Do NOT use nn.MaxPool2d, F.adaptive_avg_pool2d(H x W -> 1 x 1), or any other spatial reduction
            # Target params <= 500000, with a focus on creating a fast, edge-friendly design
            # Use prm['momentum'] as the momentum in nn.SGD for the first training block
            # If possible, make the model pass internal activations under clip_value=2.0
            # Example block (to be copied/adapted):
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            ),
            # Repeat and vary group sizes (e.g., 1, 2, 4, 8) and block sizes (e.g., 3, 5, 7)
            # Also consider layer types beyond just Conv2d:
            # GroupedConv2d (e.g., (32, 16), 3, 1, 1)
            # Bottleneck (e.g., 32, 16, 32, 1, 1)
            # ResBlock (e.g., 32, 16, 1, 1, 0.1)
            # AttentionBlock (e.g., 32, 16, 3)
        )
        # Adaptive average pooling and classifier
        self.gap = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()