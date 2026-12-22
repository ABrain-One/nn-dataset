import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.block(x)
        out += self.shortcut(x)
        out = nn.ReLU(inplace=True)(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(64,  64,  3, 1)
        self.layer2 = self.make_layer(64, 128,  4, 2)
        self.layer3 = self.make_layer(128, 256, 8, 2)
        self.layer4 = self.make_layer(256, 512, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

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

# Edge-friendly model design guidelines:
# 1. Use pointwise convolutions heavily to keep complexity down.
# 2. BatchNorm2d instead of GroupNorm/SyncBN.
# 3. Avoid layer NFs (e.g., F.relu).
# 4. Directly export to .pt (no TorchScript).
# 5. Prefer shapes [64, 128, 256, 512] to [128, 256, 512, 1024].
# 6. Test with input_size [x, 32, 32] for edge-friendly shapes.
# 7. Keep weights integers for fast inference.

# Design suggestions:
# - Experiment with block sizes (3x3, 5x5).
# - Use pre-activation (ReLU -> Conv2d) blocks.
# - Optimize for edge latency.
# - Use pointwise convolutions (1x1 Conv2d).
# - Consider interleaving pointwise and depthwise convolutions.
# - Use efficient depth-wise and group convolutions.

# Analysis:
# - Avg. op channels: 64, 128, 256, 512, 512.
# - Avg. receptive field: 4, 8, 14, 24, 24.
# - Avg. downsampling: 2, 2, 2, 2, 2.
# - Use 1x1 Conv2d to maintain resolution.
# - Max and average block sizes: 3, 5.
# - Use residual connections (F.relu(x + block(x))).
# - No layers > 64 channels.
# - No groups larger than 64.
# - Use depthwise convolutions (3x3, 5x5).

# Target: max_params <= 500000, latency <= 1ms (edge-friendly)
# Hyperparameters (if not default): lr, momentum

# Generate and train a single-stage, edge-friendly CNN.
# Design principles:
# - High accuracy (top-1 <= 0.68)
# - Keep parameters below 500000
# - Target latency <= 1ms (edge-friendly)
# - Use standard modules only
# - Prefer shapes [64, 128, 256, 512] over [64, 128, 192, 320]
# - Use in_shape[1] to provide channels (e.g., 3 for RGB)
# - Derive input size from in_shape[2] and prm['image_size']
# - Use standard layer modules only (no NFs, no F.relu)
# - Use prm['lr'] and prm['momentum'] if not default

# This is the only code that will be used to generate the model.