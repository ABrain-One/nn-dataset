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
            # e.g. InvertedResidual(32, 32, 3, 1, 1, 1),
            # ... repeat 3-5 times with channel_out, channel_in, kernel, stride, exp_size, out_stage ...
            nn.Dropout(p=prm.get('dropout', 0.3)),
        )
        # Final adaptive average pool and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self._classifier = nn.Linear(32 * 6 * 6, num_classes)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self._classifier(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# InvertedResidual block for reference (simplified with fixed parameters):
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, exp_size, out_stage):
        super(InvertedResidual, self).__init__()
        self.out_stage = out_stage
        self.conv = nn.Sequential(
            # Expand
            nn.Conv2d(in_channels, in_channels * exp_size, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * exp_size),
            nn.ReLU(inplace=True),
            # Depthwise conv
            nn.Conv2d(in_channels * exp_size, in_channels * exp_size, kernel_size=kernel, stride=stride, padding=(kernel-1)//2, groups=in_channels * exp_size, bias=False),
            nn.BatchNorm2d(in_channels * exp_size),
            nn.ReLU(inplace=True),
            # Project
            nn.Conv2d(in_channels * exp_size, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        if not self.out_stage:
            out += self.shortcut(x)
        return out