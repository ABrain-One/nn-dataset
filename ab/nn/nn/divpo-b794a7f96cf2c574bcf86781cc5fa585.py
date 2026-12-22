import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128)
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated single-layer block (do NOT modify).
class _LEARNER_BLOCK:
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        self.block = Block(in_channels, out_channels, kernel_size, stride, padding)

    def __call__(self, x):
        return self.block(x)

# Stable 4x4 Conv2d_same (padding='same') equivalent:
def _conv_same(in_channels, out_channels, kernel_size=3, stride=1, padding=1):
    assert stride == 1 or stride == 2, 'Stride must be 1 or 2'
    if stride == 2:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))
        )
    elif stride == 1:
        return nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)

# Target model (do NOT exceed 500000 parameters). Must pass all unit tests.
class model_to_train(nn.Module):
    def __init__(self, in_shape, out_shape, prm):
        super().__init__()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.block_units = [[16, 16, 3, 1, 1], [16, 16, 3, 1, 1], [16, 16, 3, 1, 1]]
        self.config = {'name': 'Net', 'in_channels': 3, 'num_blocks': 1, 'num_classes': 10, 'dropout_rate': 0.0,
                       'input_shape': (3, 32, 32), 'block_config': [[16, 16, 3, 1, 1], [16, 16, 3, 1, 1], [16, 16, 3, 1, 1]]}
        self.in_channels = in_channels = 3
        self.num_classes = num_classes = 10
        self.dropout_rate = dropout_rate = 0.0
        self.input_shape = input_shape = (3, 32, 32)
        self.block_config = block_config = [[16, 16, 3, 1, 1], [16, 16, 3, 1, 1], [16, 16, 3, 1, 1]]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.device = device
        self.block_list = nn.ModuleList()
        self.dropout_layer = nn.Dropout(p=dropout_rate)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(16, num_classes)

        self._build_model()

    def _build_model(self):
        in_channels = self.in_channels
        for i, block_cfg in enumerate(self.block_config):
            block_channels = block_cfg[0]
            block_kernel_size = block_cfg[2]
            block_stride = block_cfg[3]
            block_padding = block_cfg[4]
            block_layer = _LEARNER_BLOCK(in_channels, block_channels, block_kernel_size, block_stride, block_padding)
            self.block_list.append(block_layer)
            in_channels = block_channels
        self.features = nn.Sequential(*self.block_list)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}