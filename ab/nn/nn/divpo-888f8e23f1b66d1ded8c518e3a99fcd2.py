import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks (template)
            # Block(32, 32, 3, 1, 1, 1),
            # ... repeat 3 more times ...
            # End with average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        # Parameters below the threshold: fine-tune the entire model
        self._check_params(500000)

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

    def _check_params(self, limit):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if total > limit:
            # Keep the first conv and classifier; prune the rest
            conv_params = sum(p.numel() for p in self.stem.parameters() if p.requires_grad)
            classifier_params = sum(p.numel() for p in self.layers.parameters() if p.requires_grad)
            target = limit - classifier_params
            for m in self.layers:
                if isinstance(m, nn.Conv2d):
                    conv_params -= sum(p.numel() for p in m.parameters() if p.requires_grad)
                    if conv_params <= target:
                        # Replace the block with a smaller equivalent
                        pruned_channels = conv_params // (3 * 3 * 32)
                        self.layers = nn.Sequential(
                            self.layers[:1],
                            Block(32, pruned_channels, kernel_size=3, padding=1, stride=1, expand_ratio=1),
                            self.layers[1:]
                        )
                        self._check_params(limit)  # recheck params after pruning
                        break

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride, expand_ratio):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand_ratio = expand_ratio
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if expand_ratio != 1:
            hidden_dim = int(out_channels * expand_ratio)
            self.conv3 = nn.Conv2d(in_channels, hidden_dim, 1, stride=stride, bias=False)
        else:
            self.conv3 = None

    def forward(self, x):
        if self.conv3 is not None:
            x = self.act1(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            x = self.act1(x + self.conv3(x))
        else:
            x = self.act1(self.bn1(self.conv1(x)))
            x = self.act1(self.bn2(self.conv2(x)))
        return x