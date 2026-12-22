import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     # 32 -> 128
            #     nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 128
            #     nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 32
            #     nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True)
            # )
            # ... repeat blocks as needed ...
            # No extra layer beyond the last one below
        )
        # Final adaptive average pooling and fully connected layer
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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

# Edge-friendly max parameter count: 500000
# Design goal: achieve params <= 500000 and keep latency low.
# Suggested layer combinations:
# - Inverted Residual (depth-wise separable convs, skip connections)
# - Bottleneck Residual (1x1, 3x3, 1x1)
# - Pyramid Pooling (Various pool sizes: 2, 3, 6)

# Analyze the given resource bounds and dataset characteristics.
# Design a 500000-param or fewer CNN with the minimum number of layers.
# Each layer should have the following types of blocks (pick one):
# - Inverted Residual (d, n, out_channels)
# - Bottleneck Residual (in_channels, mid_channels, out_channels)
# - Pyramid Pooling (out_channels, pool_sizes)
# - Use skip connections where applicable.
# No pretrained weights. Derive the first conv's input channels from in_shape.

# Design principles:
# - Optimize for parameters and latency.
# - Explore channel counts and block combinations.
# - Choose block types with small to medium operations per cell.
# - Ensure the resulting model fits within the param and latency bounds.