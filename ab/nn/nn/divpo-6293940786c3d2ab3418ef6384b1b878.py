import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # Derive from in_shape
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return nn.functional.relu(out + identity)

def check_train_shape(train_shape):
    return train_shape is None or len(train_shape) == 4 and train_shape[1] in [1, 3]

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_val_split(dataset, val_frac, seed):
    num_val = int(val_frac * len(dataset))
    num_train = len(dataset) - num_val
    train_set, val_set = random_split(dataset, (num_train, num_val), generator=torch.manual_seed(seed))
    return train_set, val_set

def train_dataset(dataset, prm):
    batch_size = prm.get('batch_size', 64)
    num_workers = prm.get('num_workers', 2)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

def get_device(prm):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_setup(model, prm):
    device = get_device(prm)
    model.train_setup(prm)
    return model, device

def learn_model(model, train_data, prm):
    device = get_device(prm)
    model, device = train_setup(model, prm)
    model.learn(train_data)
    return model

def train(model, train_data, prm):
    device = get_device(prm)
    model, device = train_setup(model, prm)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
    return model

def learn_and_validate(model, train_data, val_data, prm):
    device = get_device(prm)
    model, device = train_setup(model, prm)
    for epoch in range(prm.get('epochs', 1)):
        model.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            model.optimizer.step()

        model.eval()
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
        accuracy = total_correct / total_samples
        print(f'Epoch {epoch+1}/{prm.get("epochs", 1)} - Validation Accuracy: {accuracy:.4f}')
    return model

def create_model(in_shape, out_shape, prm):
    assert in_shape is not None and len(in_shape) == 4, 'Expected (N, C, H, W) or (C, H, W) input shape'
    assert len(out_shape) == 2 and isinstance(out_shape, tuple), 'Expected (N, num_classes) or (num_classes,) output shape'
    assert isinstance(prm, dict), 'Expected a dictionary of hyperparameters'
    assert prm is not None and 'lr' in prm and 'momentum'