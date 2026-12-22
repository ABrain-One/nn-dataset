import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            Block(256, 512, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self._create_optimizer(prm)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=0.0005
        )
        self.criterion = nn.CrossEntropyLoss().to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _create_optimizer(self, prm):
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum
        )
    def __repr__(self):
        return f'Net(in_channels={self.in_channels}, num_classes={self.num_classes})'

def check_shape(shape):
    assert isinstance(shape, (list, tuple)), shape
    assert len(shape) == 4, shape
    assert shape[1] in {1, 3}, shape[1]
    assert shape[2] >= 32, shape[2]
    assert shape[3] >= 32, shape[3]

def generate_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    print(model)
    # Total params
    count = 0
    for layer in model.children():
        if isinstance(layer, nn.Conv2d):
            count += layer.weight.numel()
        elif isinstance(layer, nn.BatchNorm2d):
            count += layer.weight.numel() + layer.bias.numel()
        elif isinstance(layer, nn.Linear):
            count += layer.weight.numel() + layer.bias.numel()
    assert count <= 500000, count
    return model