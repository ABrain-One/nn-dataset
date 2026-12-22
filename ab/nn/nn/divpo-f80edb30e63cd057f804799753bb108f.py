import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def learn_rate(prm):
    return prm.get('lr', 0.01)

def get_epoch_loss(model, train_data, device):
    model.train_setup(prm={'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005})
    loss = 0.0
    model.to(device)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        batch_loss = model.criteria[0](outputs, labels)
        batch_loss.backward()
        loss += batch_loss.item() * inputs.size(0)
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        model.optimizer.step()
    return loss / len(train_data.dataset)

def check_accuracy(data_loader, model, device="cuda"):
    model.eval()
    num_correct = 0
    num_samples = 0
    model.to(device)
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
    return num_correct.float() / num_samples

def train_epoch(model, data_loader, device):
    model.train()
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        model.optimizer.step()

def train_model(model, train_data, val_data, prm, device):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 10)):
        train_epoch(model, train_data, device)
        with torch.no_grad():
            train_accuracy = check_accuracy(train_data, model, device)
            val_accuracy = check_accuracy(val_data, model, device)
            print(f"Epoch {epoch+1}/{prm.get('epochs', 10)} - Train Loss: {get_epoch_loss(model, train_data, device)} - Train Accuracy: {train_accuracy} - Val Accuracy: {val_accuracy}")
        if (epoch + 1) % 5 == 0:
            learning_rate = learn_rate(prm)
            for param_group in model.optimizer.param_groups:
                param_group['lr'] = learning_rate / 3
            print(f"Epoch {epoch+1} - Learning rate reduced to {learning_rate / 3}")