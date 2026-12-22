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
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = self.make_layer(Block, 32, 32, 3, stride=1)
        self.layer2 = self.make_layer(Block, 32, 64, 3, stride=2)
        self.layer3 = self.make_layer(Block, 64, 128, 3, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_validate(model, train_data, val_data, prm):
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        if val_data:
            model.eval()
            with torch.no_grad():
                correct = 0
                total = 0
                for images, labels in val_data:
                    images = images.to(model.device)
                    labels = labels.to(model.device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            print(f'Validation Accuracy: {100 * correct / total}%')
    return model

def generate_name():
    return 'EdgeFriendlyResNet_32x32_3channels_lr0.01_momentum0.9'

def train(in_shape, out_shape, prm):
    device = torch.device('cpu')
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    prm['weight_decay'] = 0.0005
    out_name = generate_name()
    print(f'Training {out_name} with prm {prm}')
    model = Net(in_shape, out_shape, prm, device)
    assert count_params(model) <= 500000
    train_data = torch.utils.data.DataLoader(torch.randn(100, *in_shape), batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(torch.randn(10, *in_shape), batch_size=32, shuffle=True)
    model = train_validate(model, train_data, val_data, prm)
    torch.save(model.state_dict(), out_name + '.pth')
    return out_name