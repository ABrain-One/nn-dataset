import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device

        self.conv1 = nn.Conv2d(in_channels=in_shape[1], out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block1 = self._make_block(64, 64, 2)
        self.block2 = self._make_block(64, 128, 2)
        self.block3 = self._make_block(128, 256, 2)
        self.block4 = self._make_block(256, 512, 2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

    def _make_block(self, in_channels, out_channels, num_blocks):
        blocks = []
        for i in range(num_blocks):
            blocks.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            blocks.append(nn.BatchNorm2d(out_channels))
            blocks.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.avgpool(x)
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
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0001
}

# Dummy input to infer architecture shape correctly
dummy_input = torch.randn(1, 3, 32, 32)

# Choose one of the two possible shapes:
# in_shape = [3, 32, 32]   # for RGB images in (C, H, W) channels-first format
in_shape = [1, 3, 32, 32]  # for grayscale images in (N, C, H, W) channels-last format
out_shape = [10]

# Ensure that the network does not hardcode input size and that
# the first layer can work with any channel count from the input shape.

model = Net(in_shape=in_shape, out_shape=out_shape, prm=parameters, device='cpu')

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Parameters: {total_params}")