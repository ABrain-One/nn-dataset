import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.num_classes = out_shape[0]
        self.build_net()
        
    def build_net(self):
        in_channels = self.in_shape[1]
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        in_channels = 64
        # Sixteen 33x33 blocks, keeping feature map size and dimension
        self.features = nn.Sequential(
            Block(in_channels, 64),
            Block(64, 64),
            Block(64, 64)
        )
        # Eight 16x16 blocks, halving feature map size and doubling dimension
        self.features += nn.Sequential(
            Block(64, 128),
            Block(128, 128)
        )
        in_channels = 128
        # Four 8x8 blocks, halving feature map size and doubling dimension
        self.features += nn.Sequential(
            Block(128, 256),
            Block(256, 256)
        )
        in_channels = 256
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        # Classifier
        self.classifier = nn.Linear(256 * 7 * 7, self.num_classes) # 256*7*7 = 12544
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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