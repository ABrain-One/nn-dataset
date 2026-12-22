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
            # d = 1, n = 3, s = 1, r = 16, based on MobileNetV3 large kernel
            # e.g. InvertedResidual(32, 32, 1, 16, 3, False)
            # ... paste 6-8 InvertedResidual blocks here ...
            # Final convolution before classification
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # Global average pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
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
            weight_decay=prm.get('weight_decay', 0.0001)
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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

# Helper block: InvertedResidual (simplified version)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size, use_se):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # Depthwise
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            # Squeeze and Excitation (if specified)
            nn.Sequential() if not use_se else SELayer(in_channels * expand_ratio),
            # Project
            nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

class SELayer(nn.Module):
    def __init__(self, channel):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // 16, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# Calculate total parameters
def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Dummy prm object to satisfy the contract
prm = {'lr': 0.01, 'momentum': 0.9}

# Generate a random sample for full forward pass compilation
in_shape = (3, 32, 32)
device = torch.device('cpu')
net = Net(in_shape, out_shape=(100,), prm=prm, device=device)

# Target parameter count
target_params = 500000
actual_params = calculate_params(net)
if actual_params > target_params:
    # We're over the limit and need to prune
    pruner = torch.nn.utils.prune
    for module in net.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # Randomly select a parameter to prune
            prune_ratio = (actual_params - target_params) / actual_params
            if prune_ratio > 0:
                prune_amount = prune_ratio * len(module.weight)
                prune_id = int(torch.randperm(len(module.weight))[:prune_amount].max().item())
                if isinstance(module, nn.Conv2d):
                    pruner.l1_unstructured(module, name='weight', amount=prune_ratio)
                else:
                    pruner.l1_unstructured(module, name='weight', amount=prune_ratio)
                actual_params = calculate_params(net)
                if actual_params <= target_params:
                    break
else:
    # We're under the limit and can grow freely
    for _, block in net._modules.items():
        if block in [InvertedResidual]:
            # Attempt to grow each block by 10%
            for m in block.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    original_out_channels = m.out_channels
                    desired_out_channels = int(original_out_channels * 1.1)
                    if calculate_params(net) > target_params:
                        # If we're over the limit, reduce the channels instead
                        desired_out_channels = int(original_out_channels * 0.9)
                    if desired_out_channels != original_out_channels:
                        m._transition = True
                        m.out_channels = desired_out_channels
                        m = nn.Sequential(
                            nn.Conv2d(original_out_channels, desired_out_channels, kernel_size=1, padding=0, bias=False),
                            nn.BatchNorm2d(desired_out_channels),
                            nn.ReLU6(inplace=True)
                        )
                        if isinstance(m, nn.Linear):
                            m = nn.Sequential(
                                nn.Linear(original_out_channels, desired_out_channels, bias=False),
                                nn.BatchNorm1d(desired_out_channels),
                                nn.ReLU(inplace=True)
                            )
                        m.replace_