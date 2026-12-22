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
            # d = 1, n = 3, 32-64, s = 1
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 64-128, s = 2
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 128-256, s = 2
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # Inverted residual blocks
            # d = 2, n = 3, 256-512, s = 2
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            # 512-512, s = 1
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )
        self.to(device)
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# Size and weight restriction target: params <= 500000
# Design criteria:
# - Achieve params as close to 500000 as possible.
# - Achieve the highest test time throughput (edge efficiency).
# - Use standard PyTorch layers only.
# - Optimize for the given image size (32x32).
# - Consider CACHE HINTS: accessing repeated module names caching RB.

# Auto-generated diagram:
# net (Net):
#   stem: Sequential(
#     Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
#     BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#   )
#   layers: Sequential(
#     Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
#     BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#     Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
#     BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#     Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
#     BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#     Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
#     BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#     Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False)
#     BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
#     ReLU(inplace=True)
#   )
#   classifier: Sequential(
#     AdaptiveAvgPool2d(output_size=(6, 6))
#     Flatten(start_dim=1, end_dim=-1)
#     Linear(in_features=512, out_features=4096, bias=True)
#     ReLU(inplace=True)
#     Dropout(p=0.5, inplace=False)
#     Linear(in_features=4096, out_features=100, bias=True)
#   )

# Supported hyperparameters: {'lr', 'momentum'}