import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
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
            nn.Dropout(p=0.5),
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Hyperparameters passed from the dataset, may contain: lr, momentum, weight_decay, dropout
# Build a dummy model to extract the first conv's input channels (do NOT use in_shape[0], use in_shape[1]).
# The dummy model MUST NOT have any weights that are not part of the final training setup.
class DummyNet(nn.Module):
    def __init__(self, in_shape):
        super().__init__()
        self.conv = Net(in_shape, None, None, None)

    def forward(self, x):
        return self.conv.conv1(x)

def design_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = DummyNet(in_shape)
    channel_count = model(torch.zeros(*in_shape)).shape[1]
    del model

    # Choose an architectural pattern that works well with the channel count.
    # The chosen blocks should be designed to keep the activation channels below or near the limit.
    # - Prefer shallow blocks with few layers.
    # - Use projection shortcuts that match the feature channel count to the input.
    # - Consider blocks that adapt channel counts to the input (e.g. ResBlock{3, 3}_SE with SE=True).
    # - Experiment with layer combinations that use 1x1 convolutions for channel reduction/expansion.

    # Example block pattern (as a starting point, can be substituted with similar blocks with fewer layers):
    class ResBlock(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1, se=False):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.se = se and out_channels < 256 and (in_channels < 256 or stride != 1)
            self.se_module = SELayer(out_channels) if self.se else None
            self.stride = stride

            if in_channels != out_channels:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.downsample = None

        def forward(self, x):
            residual = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            if self.se:
                out = self.se_module(out)
            if self.downsample is not None:
                residual = self.downsample(x)
            out += residual
            out = self.relu(out)
            return out

        def forward_resblocks(self, x):
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            if self.se:
                out = self.se_module(out)
            return out

    class SELayer(nn.Module):
        def __init__(self, channel):
            super().__init__()
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(channel, channel // 16, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channel // 16, channel, bias=False),
                nn.Sigmoid()
            )

        def forward(self, x):
            b, c, _, _ = x.size()
            y = self.avg_pool(x).view(b, c)
            y = self.fc(y).view(b, c, 1, 1)
            return x * y.expand_as(x)

    # Define the Net class with the chosen structure and the given parameters.
    # The total parameter count must be <= 500000.
    # Use in_shape[1] to get the channels, do not use in_shape[0] or any other magic number.
    # The resulting model must be ready for training with prm['lr'], prm['momentum'] (and weight_decay if present).
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            in_channels = in_shape[1]  # channels-first (C, H, W)
            num_classes = int(out_shape[0])
            reduce_channels = lambda c: max(8, int(c * 0.25))

            self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
            self.relu = nn.ReLU(inplace=True)
            self.pool = nn.MaxPool2