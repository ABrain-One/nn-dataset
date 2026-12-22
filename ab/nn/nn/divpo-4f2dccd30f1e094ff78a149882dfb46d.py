import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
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
            self.optimizer.step()

# Block class (helper)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        residual = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_one_epoch(model, train_loader, device, optimizer, criterion):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

def train_model(model, train_loader, device, optimizer, criterion, num_epochs):
    for epoch in range(num_epochs):
        train_one_epoch(model, train_loader, device, optimizer, criterion)
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {criterion.loss.item()}')

def generate_model_name(in_channels, num_classes):
    return f'TinyNet_C{in_channels}_K10_B1_P1_R{num_classes}'

def create_model(in_channels, num_classes, in_shape, out_shape):
    model = nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.AdaptiveAvgPool2d((6, 6)),
        nn.Flatten(),
        nn.Linear(64 * 6 * 6, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, num_classes)
    )

    model_name = generate_model_name(in_channels, num_classes)
    model_size = get_model_size(model)

    if model_size <= 500000:
        return Net(in_shape, out_shape, {'lr': 0.01, 'momentum': 0.9}, device)
    else:
        raise ValueError(f'Model {model_name} exceeds the parameter limit of 500,000.')

def get_final_layer_channels(model):
    for layer in reversed(model.children()):
        if isinstance(layer, nn.Conv2d):
            return layer.out_channels
    return None

def check_layer_compatibility(layer, in_channels):
    if isinstance(layer, nn.Conv2d) and layer.in_channels != in_channels:
        return False
    return True

def is_compatible_with_in_channels(model, in_channels):
    for layer in model.children():
        if not check_layer_compatibility(layer, in_channels):
            return False
    return True

def validate_in_channels(prm, in_shape, out_shape, device):
    in_channels = in_shape[1]
    num_classes = out_shape[0]

    if 'in_channels' in prm:
        in_channels = prm['in_channels']

    model = create_model(in_channels, num_classes, in_shape, out_shape)
    final_channels = get_final_layer_channels(model)

    if final_channels is None or final_channels != in_channels:
        return False

    return is_compatible_with_in_channels(model, in_channels)

def make_deterministic():
    torch.manual_seed(1234)
    torch.backends.cudnn.deterministic = True
    torch.backends.cud