import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.features = nn.Sequential(
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256),
            Block(256, 512, stride=2),
            Block(512, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])
        self._set_training_attrs(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _set_training_attrs(self, prm):
        self.dropout_rate = prm.get('dropout', 0.5)

    def _create_blocks(self, in_channels):
        layers = []
        for _ in range(5):
            layers.append(Block(in_channels, in_channels))
        return nn.Sequential(*layers)

    def __next_block_channels(self, channels):
        if channels < 512:
            return channels * 2
        return 512

    def __build_trunk(self, in_channels):
        layers = []
        for _ in range(4):
            out_channels = self.__next_block_channels(in_channels)
            layers.append(self.Block(in_channels, out_channels))
            in_channels = out_channels
        layers.append(nn.AdaptiveAvgPool2d((6, 6)))
        return nn.Sequential(*layers)

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def __iter__(self):
        for _ in range(2):
            yield self.Block(512, 512)

    def __getitem__(self, idx):
        if idx < len(self):
            return self.Block(512, 512)
        raise IndexError("Block index out of range")

    def __del__(self):
        del self.features

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.features = self.__build_trunk(512)
        self.classifier = nn.Linear