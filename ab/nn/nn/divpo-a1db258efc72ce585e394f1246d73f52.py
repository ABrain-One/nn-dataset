import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat blocks to total 50-150 (params <= 500000) ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            # Dropout is optional (use prm.get('dropout', 0.0) for probability)
            nn.Linear(4096, num_classes)
        )
        # Optimize for size and latency
        self.compact_model()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        params = list(self.named_parameters())
        # Inverted residual blocks are small and cheap to compute,
        # but there's a tradeoff between batch size and latency.
        # Aim for a reasonable batch size (e.g., 64) that's not too large.
        # Use edge-friendly learning rates (e.g., 0.01, 0.001) and/or
        # aggressive L2 weight decay (e.g., 0.001, 0.0005).
        self.optimizer = torch.optim.SGD(
            params,
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def compact_model(self):
        # Keep MACs below 100 billion to fit on edge devices.
        # Iterate over blocks and ensure total params <= 500000.
        # You may need to experiment with block sizes and skip connections.
        # Example structure (define a single inverted residual block):
        class Block(nn.Module):
            def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expansion):
                super().__init__()
                self.conv1 = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False)
                self.bn1 = nn.BatchNorm2d(in_channels * expansion)
                self.conv2 = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.relu = nn.ReLU(inplace=True)
                if stride == 1 and in_channels == out_channels:
                    self.shortcut = nn.Sequential()
                else:
                    self.shortcut = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                        nn.BatchNorm2d(out_channels)
                    )

            def forward(self, x):
                residual = x
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.conv2(out)
                out = self.bn2(out)
                out += self.shortcut(residual)
                out = self.relu(out)
                return out

        # Example usage in Net.__init__():
        # self.layers = nn.Sequential(
        #     Block(32, 32, 3, 1, 1, 1),
        #     Block(32, 32, 3, 1, 1, 1),
        #     ... repeat blocks to total 50-150 (params <= 500000) ...
        #     nn.AdaptiveAvgPool2d((6, 6)),
        #     nn.Flatten(),
        #     nn.Linear(32 * 6 * 6, 4096),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(4096, num_classes)
        # )