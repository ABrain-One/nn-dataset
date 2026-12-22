import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 2, expand_ratio=3),
            InvertedResidual(32, 64, 2, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 64, 2, expand_ratio=3),
            InvertedResidual(64, 128, 2, expand_ratio=3)
        )
        self.classifier = nn.Linear(128, num_classes)

        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = torch.mean(x, dim=(2, 3))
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
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

# Implement your own InvertedResidual class based on the above specs.
# The InvertedResidual class should contain the full implementation of the block, including forward() and any helper functions or blocks.
# Use the provided InvertedResidual class template above to implement your own version.
# The block should use the input/output dimensions specified in the task description (e.g., use out_channels=32; do not hardcode to 16, 32, 64, or any other numbers).
# This block should NOT use any blocks or classes outside the class definition (do NOT use any helper classes or methods from above).
# If you need to use a helper function or another class (like a GELU or LayerNorm), you can use a helper class template from above or create one below.
# For example, you could define a LayerNorm class and use it in your InvertedResidual class:
#   class LayerNorm(nn.Module): 
#       def __init__(self, d): ... 
#       def forward(self, x): ...
#   class YourInvertedResidualBlock(nn.Module): 
#       def __init__(self, ...): ... 
#       def _helper_func(self, ...): ... 
#       def forward(self, x): 
#           ...
#       class LayerNorm(nn.Module):
#           def __init__(self, d):
#               super().__init__()
#               ...
#           def forward(self, x):
#               ...
#           def _helper_func(self, ...):
#               ...
#       ...