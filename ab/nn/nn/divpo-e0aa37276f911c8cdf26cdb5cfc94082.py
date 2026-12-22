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
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     # 32 -> 128
            #     nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 128
            #     nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 32
            #     nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True)
            # )
            # ... repeat blocks as needed ...
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = x.flatten(1)
        x = self.classifier(x)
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

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

# Edge-friendly latency budget, target max_ops <= 250M
# Design within the following resource bounds:
# params <= 500000
# max_ops <= 250000000
# Assume no knowledge of target dataset (justify choices based on generalized patterns)
# Derive structures based on the following indicative block:
#