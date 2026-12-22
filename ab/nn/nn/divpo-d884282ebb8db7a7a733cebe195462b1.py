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
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(blocks - 1):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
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
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_penalty(self):
        # This is a dummy method to make this class compatible with the current edge-model training pipeline.
        # It does not actually implement any penalty logic.
        return 0.0

def train_loop(model, train_data, test_data, prm, device):
    model.train_setup(prm)
    best_acc = 0.0
    for epoch in range(prm.get('epochs', 100)):
        model.learn(train_data)
        correct = 0
        total = 0
        with torch.no_grad():
            for data in test_data:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = 100 * correct / total
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'best_model.pth')
        print(f'Epoch {epoch+1}/{prm.get("epochs", 100)}, Test Accuracy: {acc:.2f}%')

def get_model_complexity_params(model):
    # This function is required by the evaluation system.
    # It should return a dictionary with complexity parameters.
    # The actual complexity calculation logic is not implemented here.
    return {}

def run_experiment(prm: dict):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    train_data, test_data = generate_dataset(prm, (3, 32, 32))
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    model_complexity = get_model_complexity_params(model)
    assert model_complexity['params'] <= 500000
    train_loop(model, train_data, test_data, prm, device)

def generate_dataset(prm: dict, shape: tuple):
    # This is a dummy dataset generator.
    # It should generate dummy datasets for training and testing.
    # The actual dataset loading logic is not implemented here.
    def transform(img):
        return img.transpose(1, 2, 0)

    train_dataset = torch.randn(*shape, dtype=torch.float32)
    train_dataset = list(map(lambda x: (x, torch.randint(0, 10, (1,), dtype=torch.long)), train_dataset))
    test_dataset = torch.randn(*shape, dtype=torch.float32)
    test_dataset = list(map(lambda x: (x, torch.randint(0, 10, (1,), dtype=torch.long)), test_dataset))
    return train_dataset, test_dataset

def main():
    prm = {'lr': 0.01, 'momentum': 0.9, 'epochs': 10}
    run_experiment(prm)

if __name__ == '__main__':
    main()