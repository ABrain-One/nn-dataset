import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Add more layers here (up to 5 blocks of inverted residual blocks)

            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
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

# Auto-generated helper class for inverted residual blocks
class Block:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.expand_ratio = expand_ratio

        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        mid_channels = (expand_ratio * in_channels)

        # Differs from paper due to not using SE blocks
        self.conv = nn.Sequential(
            # pointwise
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU6(inplace=True),
            # depthwise
            nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU6(inplace=True),
            # pointwise
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Calculate total params
def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Dummy prm for train_setup
prm = {'lr': 0.01, 'momentum': 0.9}
device = torch.device('cpu')

# Design criteria:
# - Achieve params <= 500000
# - Aim for good average epoch time (prefer slightly higher params for faster training)
# - Choose architecture based on the above constraints

# Example of a similar-sized model (as a reference):
# Net (params: 381299):
# ..I.          .I.        .I.        .I.        .I.        .I.        .I.        .I.        .I.        .I.
# ..I.          .I.        .I.        .I.        .I.        .I.        .I.        .I.        .I.        .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  .............  .............
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ...I   ...  ...I   ...  ...I   ...  ...I   ...  ...I   ...  ...I   ...
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ...I   ...  ...I   ...  ...I   ...  ...I   ...  ...I   ...
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  .............  .............
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.
# ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.    .I.  ..I.