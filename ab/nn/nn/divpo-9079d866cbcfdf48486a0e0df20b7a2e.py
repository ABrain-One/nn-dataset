import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d((6, 6))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()


def tune_hyperparams(prm, train_data, device):
    prm = prm.copy()
    in_shape = (3, 32, 32)  # edge-friendly input shape (C, H, W)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01  # default LR for edge devices
    model.train_setup(prm)
    optimizer = model.optimizer
    optimizer_criterion = (nn.CrossEntropyLoss(), model)
    trainer = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 0.95 ** epoch)

    def train_epoch(model, train_data, epoch):
        model.learn(train_data)
        for param_group in optimizer.param_groups:
            param_group['lr'] = trainer.get_lr()[0]
        trainer.step()

    best_error = 1.0
    for epoch in range(3):  # edge-friendly epoch budget
        train_epoch(model, train_data, epoch)
        val_error = validate(model, device, prm.get('momentum', 0.9))
        if val_error < best_error:
            best_error = val_error
            best_prm = prm
    return best_prm


def validate(model, device, momentum):
    model.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for inputs, labels in test_dataset:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
    return 1 - total_correct / total_samples


def generate_name():
    return 'EdgeFriendlyTinyConv(32_32)'


def get_model(in_shape, out_shape, prm, device):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005
    }
    model = Net(in_shape, out_shape, prm, device)
    prm = prm.copy()
    prm.update(tune_hyperparams(prm, train_dataset, device))
    return model


# Dummy definitions to satisfy the module scope requirements
train_dataset = None
test_dataset = None
def supported_hyperparameters():
    return {'lr', 'momentum'}

# Dummy dataset objects to avoid import errors
class DummyDataset:
    def __init__(self, name):
        self.name = name
        self.size = 0

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        return self.size

train_dataset = DummyDataset('train_dataset')
test_dataset = DummyDataset('test_dataset')