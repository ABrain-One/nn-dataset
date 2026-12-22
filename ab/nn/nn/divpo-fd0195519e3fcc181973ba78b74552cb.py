import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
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
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm, device):
    model.train_setup(prm)
    best_acc = 0.0
    for epoch in range(prm.get('epochs', 25)):
        model.learn(train_data)

        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for inputs, labels in val_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        epoch_acc = correct / total
        print(f'Epoch {epoch+1}, Accuracy: {epoch_acc:.4f}')
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), 'best_model.pth')
    return best_acc

def run(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['epochs'] = 25
    prm['lr'] = 0.01
    prm.setdefault('weight_decay', 0.0005)
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    total_params = model.count_params()
    assert total_params <= 500000, f"Total parameters exceed limit: {total_params} > 500000"

    # Generate dummy data to create train_loader and val_loader
    batch_size = 64
    dummy_data = torch.randn(batch_size, *in_shape[1:])
    train_loader = [(dummy_data, torch.randint(0, out_shape[0], (batch_size,))) for _ in range(10)]
    val_loader = [(dummy_data, torch.randint(0, out_shape[0], (batch_size,))) for _ in range(2)]

    # Get best accuracy after training
    best_acc = train_validate_model(model, train_loader, val_loader, prm, device)
    return best_acc, model.to_onnx("model.onnx", dummy_data, export_params=True)