import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(Block, 32, 32, 3, stride=1)
        self.layer2 = self.make_layer(Block, 32, 64, 4, stride=2)
        self.layer3 = self.make_layer(Block, 64, 128, 6, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_device(device):
    return 'cuda' if torch.cuda.is_available() and device == 'gpu' else 'cpu'

def generate_name():
    return 'Simple32x32_Block32_64_128_64_128'

def train_setup(prm):
    device = check_device(prm.get('device', 'gpu'))
    prm['device'] = device
    prm['lr'] = prm.get('lr', 0.01)
    prm['momentum'] = prm.get('momentum', 0.9)
    prm['dropout'] = prm.get('dropout', 0.3)
    prm['weight_decay'] = prm.get('weight_decay', 0.0)
    return prm

def get_model(in_shape, out_shape, prm):
    prm = train_setup(prm)
    device = check_device(prm['device'])
    model_name = generate_name()
    model_params = prm.get('model_params', {})
    model_params['num_classes'] = out_shape[0]
    model_params['in_channels'] = in_shape[1]
    model_params['input_shape'] = in_shape
    model_params['dropout'] = prm.get('dropout', 0.3)
    model_params['batch_norm'] = True
    model_params['pooling'] = 'avg'
    model_params['filters'] = [32, 32, 64, 128, 128]
    model_params['blocks'] = [1, 1, 1, 2, 2]
    model_params['kernel_sizes'] = [3, 3, 3, 3, 3]
    model_params['strides'] = [1, 1, 1, 2, 1]
    model_params['padding'] = [1, 1, 1, 1, 1]

    if model_name.startswith('Efficient'):
        model_params['input_shape'] = in_shape
        model_params['dropout'] = prm.get('dropout', 0.3)
        model_params['num_classes'] = out_shape[0]

    if model_name.startswith('Tiny'):
        model_params['filters'] = [16, 32, 64, 128]
        model_params['blocks'] = [1, 2, 3, 4]
        model_params['kernel_sizes'] = [3, 3, 3, 3]
        model_params['strides'] = [1, 2, 2, 2]
        model_params['padding'] = [1, 1, 1, 1]

    model_params['filters'] = model_params['filters'][:sum(model_params['blocks'])]
    model_params['kernel_sizes'] = model_params['kernel_sizes'][:sum(model_params['blocks'])]
    model_params['strides'] = model_params['strides'][:sum(model_params['blocks'])]
    model_params['padding'] = model_params['padding'][:sum(model_params['blocks'])]

    model_params['input_shape'] = (32, 32)
    model_params['num_classes'] = out_shape[0]

    model_params['input_channels'] = model_params['input_shape'][0]
    model_params['input_size'] = (model_params['input_shape'][1], model_params['input_shape'][2])

    model_params['block_types'] = [Block] * len(model_params['blocks'])

    model_params['total_blocks'] = sum(model_params['blocks'])
    model_params['total_filters'] = sum(model_params['filters'])

    model_params['block_params'] = []
    current_filters = model