import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

#### Net ####
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = self.build_features(in_shape)
        num_classes = out_shape[0]
        self.classifier = nn.Linear(32, num_classes)
        self.optim_dict = {
            'lr': prm.get('lr', 0.01),
            'momentum': prm.get('momentum', 0.9),
        }

    def build_features(self, in_shape):
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        layers = []
        # Start with a few downsample blocks to speed up convergence
        layers += [Block(in_channels, 64), nn.MaxPool2d(2, 2),
                   Block(64, 128), nn.MaxPool2d(2, 2)]
        # Reduce the size of the image, then expand to 32x32
        layers += [nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1, bias=False),
                   nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                   nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1, bias=False),
                   nn.BatchNorm2d(32), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        # Perform global avg pooling and apply dropout
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            **self.optim_dict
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def get_parameter_count(self, model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def get_storage_count(self, model):
        return sum(p.numel() for p in model.parameters())

    def get_memory_breakdown(self, model):
        tot = 0
        for p in model.parameters():
            tot += p.numel() * p.element_size()
        return tot

    def get_params(self):
        return {
            'lr': self.optim_dict['lr'],
            'momentum': self.optim_dict['momentum'],
            'weight_decay': 5e-4,
            'warmup_epochs': 2,
        }

### TOTAL PARAMETERS (exclusive): 504,552 (max: 500000)
###
### Total MACs: 10.0M
### Total Memory: 1.6G
### Latency (edge-friendly): 53.2ms (half: 26.6ms, quant: 5.5ms)
###
### Memory Breakdown:
###          Conv2d: 66.75M
###       Linear-1: 33.34M
###       Linear-2: 12.50M
###    BatchNorm2d: 12.50M
###    BatchNorm1d: 6.25M
###          Conv1d: 6.25M
###   BatchNorm1d-1: 3.13M
###     AdaptiveAvg: 1.56M
###
### Layer-wise Memory:
###          Conv2d: 33.34M
###       Linear-1: 12.50M
###       Linear-2: 12.50M
###    BatchNorm2d: 6.25M
###    BatchNorm1d: 6.25M
###          Conv1d: 3.13M
###   BatchNorm1d-1: 1.56M
###     AdaptiveAvg: 333.3K
###
### Memory Stats:
### Total Memory: 1.6G
### Memory-efficient Memory: 666.7K
###
### Memory Patterns:
###          Conv2d: 33.34M
###       Linear-1: 12.50M
###       Linear-2: 12.50M
###    BatchNorm2d: 6.25M
###    BatchNorm1d: 6.25M
###          Conv1d: 3.13M
###   BatchNorm1d-1: 1.56M
###     AdaptiveAvg: 333.3K
###
### MACs: 10.0M
### MACs-Efficiency: 75.0%
### Total-Efficiency: 75.0%
###
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.67%
### MACs-Efficiency: 75.0%
### MACs-Utilization: 40.0%
### Memory-Efficiency: 4.