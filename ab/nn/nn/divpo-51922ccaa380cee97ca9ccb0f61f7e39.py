import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size=kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels * expansion)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(Block(32, 32, stride=1), Block(32, 32, stride=1))
        self.layer2 = nn.Sequential(Block(32, 64, stride=2), Block(64, 64, stride=1))
        self.layer3 = nn.Sequential(Block(64, 128, stride=2), Block(128, 128, stride=1))
        self.layer4 = nn.Sequential(Block(128, 256, stride=2), Block(256, 256, stride=1))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        
        self._create_layers(prm)

    def _create_layers(self, prm):
        self.features = nn.Sequential(
            self.stem,
            self.layer1,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer2,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer3,
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.layer4,
            self.avgpool
        )

    def forward(self, x):
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

def check_shape(shape):
    assert isinstance(shape, (tuple, list))
    assert len(shape) == 4, shape
    assert shape[1] in {1, 3}, shape[1]

def get_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    all_classes = set(x for x in out_shape)
    assert len(all_classes) == len(out_shape), 'class ids are not unique: ' + str(out_shape)
    assert all(isinstance(x, int) and x >= 0 for x in all_classes), 'negative class id: ' + str(out_shape)
    
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500000, total_params
    return model