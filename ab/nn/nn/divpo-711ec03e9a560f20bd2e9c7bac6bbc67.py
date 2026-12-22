import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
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
        x = self.stem(x)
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

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_dataset_means_stds(dataset):
    channels_first = len(dataset[0][0].shape) == 3
    if channels_first:
        shape = (3, 1, 1)
    else:
        shape = (1, 3, 1, 1)
    means = [0.0] * 3
    stds = [0.0] * 3
    for img, label in dataset:
        if channels_first:
            img = img[0]
        for c in range(3):
            means[c] += img[c].mean().item()
            stds[c] += img[c].std().item()
    for i in range(3):
        means[i] /= len(dataset)
        stds[i] /= len(dataset)
    return torch.tensor(means).view(shape).to(torch.float32), torch.tensor(stds).view(shape).to(torch.float32)

def get_best_hyperparameters(dataset, model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = list(map(lambda x: (x[0].to(device), x[1]), dataset.take(10)))
    means, stds = get_dataset_means_stds(train_dataset)
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    model, device = train_setup(model, prm)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0005)
    )
    criterion = nn.CrossEntropyLoss().to(device)
    model.learn(train_data)
    _, best_acc = test_model(model, dataset.test_data, criterion, device)
    return {'lr': prm['lr'], 'momentum': prm['momentum'], 'weight_decay': prm['weight_decay'], 'best_acc': best_acc}

def test_model(model, test_data, criterion, device):
    model.eval()
    correct = 0
    total = 0
    loss = 0.0
    with torch.no_grad():
        for inputs, labels in test_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss += criterion(outputs, labels).item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    loss /= len(test_data)
    accuracy = correct / total
    return loss, accuracy

def train(model, dataset, prm, device):
    train_dataset = list(map(lambda x: (x[0].to(device), x[1]), dataset.train_data))
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    model.train_setup(prm)
    model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    for inputs, labels in train_data:
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def generate_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(in_shape, out_shape, prm, device)
    prm['lr']