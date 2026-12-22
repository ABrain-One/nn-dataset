import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise=False):
        super().__init__()
        self.depthwise = depthwise
        self.block = nn.Sequential(
            (nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, groups=1) if not depthwise
             else nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = out_shape[0]
        self.stem_depthwise = prm.get('depthwise', False)
        self.blocks = nn.Sequential(
            Block(in_shape[1], 16, self.stem_depthwise),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(16, 32, self.stem_depthwise),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, self.stem_depthwise),
            Block(64, 64, self.stem_depthwise),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.head = nn.Linear(64, self.num_classes)

    def build_stem(self, in_channels):
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, self.stem_depthwise),
            Block(32, 32, self.stem_depthwise),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))  # global avgpool
        return self.head(x)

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