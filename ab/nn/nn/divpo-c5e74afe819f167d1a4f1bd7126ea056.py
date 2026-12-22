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
            #     nn.Conv2d(32, 128, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 128
            #     nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 32
            #     nn.Conv2d(128, 32, kernel_size=1, bias=False),
            #     nn.BatchNorm2d(32),
            # )
            # ... repeat blocks as needed ...
            # Final pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Edge-friendly max param count: 500000
# Example inverted residual block (to follow the pattern above and not exceed params):
# def inverted_residual(in_channels, out_channels, stride, expand_ratio):
#     hidden_channels = int(in_channels * expand_ratio)
#     return nn.Sequential(
#         # pointwise
#         nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
#         nn.BatchNorm2d(hidden_channels),
#         nn.ReLU6(inplace=True),
#         # depthwise
#         nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False),
#         nn.BatchNorm2d(hidden_channels),
#         nn.ReLU6(inplace=True),
#         # pointwise
#         nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
#         nn.BatchNorm2d(out_channels),
#     )
# Use this pattern to build the 'layers' Sequential above the edge parameter limit.