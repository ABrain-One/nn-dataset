import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU(inplace=True)
        
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_block(32, 64, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_block(64, 128, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            self._make_block(128, 256, kernel_size=3, padding=1, stride=1),
        )
        
        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

    def _make_block(self, in_channels, out_channels, kernel_size, padding, stride):
        block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size, padding, stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self._initialize_weights(block)
        return block

    def _initialize_weights(self, module):
        for name, param in module.named_parameters():
            if name.startswith('conv'):
                nn.init.kaiming_normal_(param.weight, mode='fan_out', nonlinearity='relu')
                if param.bias is not None:
                    nn.init.constant_(param.bias, 0)
            elif name.startswith('bn') or name.startswith('BatchNorm'):
                nn.init.constant_(param.weight, 1)
                nn.init.constant_(param.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(param.weight, 0, 0.01)
                nn.init.constant_(param.bias, 0)

    def forward(self, x):
        x = self.stem_relu(self.stem_bn(self.stem(x)))
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), -1, 8, 8)
        x = self.classifier(x.view(x.size(0), -1))
        return x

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