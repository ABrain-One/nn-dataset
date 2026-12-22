import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive input channels
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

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

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, dataloader, criterion, optimizer, device):
    model.train()
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def run_test(prm, dataset, device):
    prm = {**prm, 'batch_size': 64}
    in_shape = (3, 32, 32) if isinstance(dataset[0][0], tuple) else (32, 32, 3)
    model = Net(in_shape, (10,), prm, device)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500000, f"Total params: {total_params} exceeds limit by {total_params - 500000}"

    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        break  # Fetch a single batch to avoid slowing the test too much

    try:
        train_loop(model, train_loader, criterion, optimizer, device)
    except Exception as e:
        print(f"Failed after initial train_loop with error: {e}")
        return False

    return total_params <= 500000

def tune_hyperparams(prm, dataset, device):
    candidates = {
        'lr': [0.01, 0.001],
        'momentum': [0.9, 0.8, 0.95],
        'weight_decay': [0.0005, 0.0001]
    }

    best_params = None
    best_loss = float('inf')

    for lr in candidates['lr']:
        for momentum in candidates['momentum']:
            for weight_decay in candidates['weight_decay']:
                new_prm = dict(prm)
                new_prm.update({'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay})

                if run_test(new_prm, dataset, device):
                    print(f"Found a valid configuration: lr={lr}, momentum={momentum}, weight_decay={weight_decay}")
                    return new_prm

                print(f"Testing failed: lr={lr}, momentum={momentum}, weight_decay={weight_decay}")

    return best_params

def get_model(in_shape, out_shape, prm, device):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005
    }
    prm = tune_hyperparams(prm, None, device)
    return Net(in_shape, out_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}