import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.stride = stride

        if stride == 1 and in_channels == out_channels:
            self.residual = nn.Sequential()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)

        out += self.residual(x)
        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(128, 256, stride=2, expansion=6)
        self.layer2 = nn.Sequential(
            Block(256, 512, stride=2, expansion=6),
            Block(512, 512),
            Block(512, 512)
        )
        self.layer3 = nn.Sequential(
            Block(512, 1024, stride=2, expansion=6),
            Block(1024, 1024),
            Block(1024, 1024)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

# Calculate the total number of parameters
def get_total_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Target parameter count
target_params = 500000

# Design guidelines:
# - Stay close to the target parameter count.
# - Focus on creating a fast model (edge-friendly).

# Synthetic guidance for the first conv's output channels based on the input shape:
in_channels = 3  # Fixed for the first conv based on the constraint

# Use the provided in_channels directly for the first conv's input channels.
# Calculate the output channels such that the total params stay under the target.
# The rest of the channel count is determined by the block and subsequent layers' choices.

# Estimate the maximum number of channels allowed in the first block (after expansion)
# This is a rough estimate and may need adjustment based on the actual layer choices.
max_first_block_channels = int((target_params / 5) ** 0.5)

# Calculate the output channels for the first block based on the parameter budget
first_block_channels = min(max_first_block_channels, int((target_params / 5) ** 0.5))

# The rest of the channel count is determined by the subsequent layers and their choices.
# Since this is an estimate, the actual number of channels in the layers may exceed
# the calculated value to ensure the parameter count is not exceeded.

# Now calculate the final number of channels for the first conv based on the block's output
# This is an estimate and may exceed the calculated value to ensure the parameter count is not exceeded.
first_conv_out_channels = min(in_channels, first_block_channels * 6)

# The rest of the design is guided by the following constraints and the estimated channel count:

# Calculate the estimated total params after the first few layers to ensure we stay under the limit
# This is an estimate and may exceed the target if the block choices result in high channel counts.
# Adjust the block's expansion factor or other choices to ensure the parameter count is not exceeded.

# Example of how to use the estimated first_conv_out_channels in Net definition:
# (This is just a template for the first conv; the actual layer choices will be made based on the constraints and the estimated channel count.)
# Net._make_layer(
#     Block(
#         in_channels=first_conv_out_channels,
#         out_channels=first_conv_out_channels,
#         expansion=6  # Use this expansion factor or adjust it if necessary
#     ),
#     num_blocks=3,