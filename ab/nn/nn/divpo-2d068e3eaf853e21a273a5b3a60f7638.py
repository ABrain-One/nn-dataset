import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4, shortcut=None):
        super().__init__()
        mid_channels = out_channels // expansion
        self.expansion_block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = shortcut
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        if self.shortcut is not None:
            identity = self.shortcut(x)

        out = self.expansion_block(x)
        out += identity
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.out_channels = int(out_shape[0])
        self.num_blocks = [3, 4, 6, 3]
        self.expansion = 4
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layers = nn.Sequential()
        self.layers.add_module("conv1", self.conv1)
        self.layers.add_module("bn1", self.bn1)
        self.layers.add_module("relu", self.relu)
        self.layers.add_module("maxpool", self.maxpool)
        
        in_c = 64
        for idx, (nb, oc, s) in enumerate(zip(self.num_blocks, [64, 128, 256, 512], [1, 2, 2, 2])):
            for i in range(nb):
                if i == 0:
                    self.layers.add_module(f"bottleneck{idx * 6 + i}", 
                                           Bottleneck(in_c, oc, stride=s, expansion=self.expansion, 
                                                     shortcut=nn.Sequential(
                                                         nn.Conv2d(in_c, oc, kernel_size=1, stride=s),
                                                         nn.BatchNorm2d(oc)
                                                     )))
                else:
                    self.layers.add_module(f"bottleneck{idx * 6 + i}", 
                                           Bottleneck(oc, oc, expansion=self.expansion))
                in_c = oc
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(oc, self.out_channels)
        self.train_setup(prm)

    def forward(self, x):
        return self.fc(self.avgpool(self.layers(x)).squeeze(-1).squeeze(-1))

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9)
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