import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv(x)
        out += residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.res_blocks = nn.Sequential(ResBlock(64), ResBlock(64))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        self._create_layers(in_channels, num_classes, max_params=500000)

        self.in_shape = None
        self._forwards = []

    def _create_layers(self, in_channels, num_classes, max_params):
        layer_size = 64
        layer_count = 0
        total_params = 0

        layers = []
        layers += [
            nn.Conv2d(in_channels, layer_size, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        total_params += sum(p.numel() for p in layers[0].parameters())

        block_size = 64 * 6 * 6
        for _ in range(layer_count):
            block = ResBlock(layer_size)
            layers += [block]
            total_params += sum(p.numel() for p in block.parameters())
            if total_params > max_params:
                break

        self.features = nn.Sequential(*layers)
        self.intermediate = layer_size * 6 * 6
        self.dropout = nn.Dropout(p=0.3)
        self.last_linear_size = min(self.intermediate, max_params // 2)
        self.last_linear = nn.Linear(self.last_linear_size, num_classes)

    def forward(self, x):
        # x should be of shape [B, 3, 32, 32]
        x = self.conv1(x)
        x = self.res_blocks(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.last_linear(x)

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