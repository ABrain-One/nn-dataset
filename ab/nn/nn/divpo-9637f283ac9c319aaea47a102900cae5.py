import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else 3  # channels-first (C, H, W)
        self.num_classes = int(out_shape[0])
        self.stem = self._make_layers([
            Block(self.in_channels, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(2, 2)
        ])
        self.layer1 = self._make_layers([
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(2, 2)
        ])
        self.layer2 = self._make_layers([
            Block(128, 256, stride=1),
            Block(256, 256, stride=1),
            nn.MaxPool2d(2, 2)
        ])
        self.layer3 = self._make_layers([
            Block(256, 512, stride=1),
            Block(512, 512, stride=1),
            nn.MaxPool2d(2, 2)
        ])
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layers(self, blocks):
        layers = []
        for block in blocks:
            layers.append(block)
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.pool(out)
        out = out.flatten(1)
        out = self.classifier(out)
        return out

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

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'dropout': 0.3
}

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def train_validate_model(model, train_data, validate_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    for epoch in range(10):  # for performance, only one epoch of training
        model.learn(train_data)
        model.eval()
        with torch.no_grad():
            for inputs, labels in validate_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
                total = labels.size(0)
                correct = (predicted == labels).sum().item()
    return model.state_dict()

# Dummy dataset and dataloader for testing. MUST be replaced with actual data!
batch_size = 32
dummy_dataset = torch.randn(batch_size, 3, 32, 32)  # C x H x W
dummy_labels = torch.randint(0, 10, (batch_size,), dtype=torch.long)
dummy_data = [(dummy_dataset, dummy_labels)]

def test_model_size(model):
    assert(sum(p.numel() for p in model.parameters()) <= 500000)

def train(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    final_state_dict = train_validate_model(net, dummy_data, dummy_data, prm)
    t_size = sum(v.numel() for v in final_state_dict.values())
    test_model_size(net)
    return net, t_size