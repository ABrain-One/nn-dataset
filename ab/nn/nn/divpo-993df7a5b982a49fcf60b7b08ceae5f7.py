import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.features = nn.Sequential(
            self.conv1,
            self.relu,
            self.pool,
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            self.relu,
            self.pool,
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            self.relu,
            self.pool,
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            self.relu,
            self.pool
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(512 * 6 * 6, 4096),
            self.relu,
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# This is the part you need to complete with the rest of the network.
# You should define all helper classes and methods listed below this comment.
# Do not forget class and method docstrings in accordance with PEP-257.
# The target is to deliver a complete module with the Net class and all dependencies
# that work correctly within the given resource limits.

# REQUIRED: Import any custom layers, helpers, and blocks here.
# Example:
# class MyAveragingPool(nn.Module):
#     def __init__(self, channel):
#         super().__init__()
#         self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
#     def forward(self, x):
#         return self.avgpool(x)

# Inside Net class, you can use any of these new helpers like this:
# class Net(nn.Module):
#     def __init__(self, in_shape, out_shape, prm, device):
#         ...
#         self.avgpool = MyAveragingPool(512)
#         ...