import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 2)
        self.layer2 = self.make_layer(32, 64, 2, stride=2)
        self.layer3 = self.make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.act1(out)

        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model_config():
    return {'channels': 32, 'blocks': [2, 2, 2], 'dropout': 0.2}

def get_input_shape():
    return (3, 32, 32)

def estimate_parameters(config):
    blocks = config['blocks']
    channels = config['channels']
    in_channels = 3
    total_params = 0

    # Calculate the total number of parameters for the first layer
    first_layer_params = in_channels * channels * 3 * 3 + channels
    total_params += first_layer_params

    # Calculate the total number of parameters for the residual blocks
    for block in blocks:
        block_params = channels * (3 * 3 * channels + 2 * channels) + (channels if block == 1 else channels * (block - 1))
        total_params += block_params

    # Multiply by 2 for Conv2d and BatchNorm2d layers
    total_params *= 2

    # Add the parameters for the last linear layer
    last_layer_params = (channels * (32 // 2 * 32 // 2) + 1) * 10
    total_params += last_layer_params

    # Ensure the total parameters are within the limit
    total_params = min(total_params, 500000)
    return total_params

def train_pipeline(device, prm):
    prm = {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'weight_decay': prm.get('weight_decay', 0.0005),
        'dropout': prm.get('dropout', 0.2),
    }

    config = get_model_config()
    in_shape = get_input_shape()
    prm['lr'] = prm.get('lr', 0.01)
    prm['momentum'] = prm.get('momentum', 0.9)
    prm['weight_decay'] = prm.get('weight_decay', 0.0005)

    total_params = estimate_parameters(config)
    NetClass = Net
    net = NetClass(in_shape, (10,), prm, device)
    net.train_setup(prm)
    dataset = torch.randn(128, *in_shape).to(device)
    labels = torch.randint(0, 10, (128,)).to(device)
    train_data = [(dataset, labels)]
    net.learn(train_data)
    return net

def train_pipeline_with_constraints(device, prm):
    prm['lr'] = prm.get('lr', 0.01)
    prm['momentum'] = prm.get('momentum', 0.9)