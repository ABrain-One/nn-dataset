import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, stride=2, expansion=4),
            Block(64, 128, stride=2, expansion=4),
            Block(128, 256, stride=2, expansion=4),
            Block(256, 512, stride=2, expansion=4),
            Block(512, 256, stride=2, expansion=4),
            Block(256, 128, stride=2, expansion=4),
            Block(128, 64, stride=2, expansion=4),
            Block(64, 32, stride=2, expansion=4)
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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

    def __repr__(self):
        return f'EdgeFriendlyModel(edge_kernel_size={self.edge_kernel_size})'

class EdgeFriendlyBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(EdgeFriendlyBlock, self).__init__()
        self.edge_kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        edge_kernels = self._create_edge_kernels(x.size(2), x.size(3), self.edge_kernel_size)
        x = self.conv(x, edge_kernels)
        x = self.batch_norm(x)
        return self.relu(x)

    def _create_edge_kernels(self, height, width, kernel_size):
        center = kernel_size // 2
        edge_kernels = torch.zeros(1, 1, kernel_size, kernel_size)
        edge_kernels[:, :, center, :] = 1  # top and bottom edges
        edge_kernels[:, :, :, center] = 1  # left and right edges
        edge_kernels = edge_kernels.to(x.device)
        return edge_kernels

# Verify the edge_kernel_size:
assert EdgeFriendlyBlock(32, 32, 3).edge_kernel_size == 3