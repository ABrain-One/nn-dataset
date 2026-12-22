import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, self.num_classes)

    def build_features(self):
        layers = []
        # Exported blocks are named '0', '1', '2', etc.
        # Here we create a list of all blocks we'll use:
        # 0, 1, 2 (these are the first 3 blocks of the first conv-group)
        # 3, 4 (these are the first 2 blocks of the second conv-group)
        # 5, 6 (these are the first 2 blocks of the third conv-group)
        #
        # This means we'll be using blocks 0-5.
        #
        # Note: when using the '0' block, we use 0-5.
        # So, for example, when using the 0 block,
        # we add '0', '1', '2', '3', '4', and '5'.
        blocks = ['0', '1', '2', '3', '4', '5']

        # Add the first conv-group (blocks 0-2)
        for i in range(3):
            layers.append(Block(self.in_channels, 16))
            self.in_channels = 16
            if i < 2: # only add a downsample for the first two blocks
                layers.append(nn.MaxPool2d(2, 2))

        # Add the second conv-group (blocks 3-4)
        for i in range(3, 5):
            layers.append(Block(self.in_channels, 32))
            self.in_channels = 32
            if i < 4: # only add a downsample for the first three blocks
                layers.append(nn.MaxPool2d(2, 2))

        # Add the third conv-group (blocks 5-6)
        for i in range(5, 7):
            layers.append(Block(self.in_channels, 64))
            self.in_channels = 64
            if i < 6: # only add a downsample for the first four blocks
                layers.append(nn.MaxPool2d(2, 2))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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