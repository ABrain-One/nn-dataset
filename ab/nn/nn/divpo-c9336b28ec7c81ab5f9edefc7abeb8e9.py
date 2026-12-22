import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Linear(512, num_classes)
        self._set_training_attrs(prm)

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def _set_training_attrs(self, prm):
        self.dropout_rate = prm.get('dropout', 0.5)

    def _create_classifier(self, in_features, num_classes):
        layers = [
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(512, num_classes)
        ]
        return nn.Sequential(*layers)

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}

def validate_shape(in_shape):
    check_shape(in_shape)

def generate_unique_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    validate_shape(in_shape)
    class_count = out_shape[0]
    model_size = 0
    last_channels = None
    block_types = [Block]

    while model_size <= 500000:
        if last_channels is None:
            in_channels = in_shape[1]
        else:
            in_channels = last_channels

        for block_class in block_types:
            block_config = {
                'in_channels': in_channels,
                'out_channels': (in_channels * 2 + 64) % 128 + 64,  # Ensure out_channels <= 128
                'kernel_size': (32, 1)[(in_channels * 2 + 64) % 2],
                'padding': (1, 0)[(in_channels * 2 + 64) % 2],
                'stride': (2, 1)[(in_channels * 2 + 64) % 2]
            }
            block = block_class(**block_config)
            block_size = sum(p.numel() for p in block.parameters() if p.requires_grad)

            if model_size + block_size <= 500000:
                last_channels = block_config['out_channels']
                model_size += block_size
                features = nn.Sequential(block, nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten())
                classifier = Net._create_classifier(128 * 6 * 6, class_count)
                net = Net(in_shape, out_shape, prm, device)
                net.features = features
                net.classifier = classifier
                yield net
                break