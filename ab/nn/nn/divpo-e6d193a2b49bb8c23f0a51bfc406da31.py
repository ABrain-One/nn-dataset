import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        self.dropout_rate = prm.get('dropout', 0.2)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(64 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_shape(model):
    return (model.num_classes,)

def count_params(model):
    return model.count_params()

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def approved_value_types():
    return {int, float}

def train_data_adapt(data_loader):
    # this is the only place where you can modify data_loader
    # add a random crop and horizontal flip if the dataset is CIFAR-10
    if isinstance(data_loader.dataset, torchvision.datasets.CIFAR10):
        data_loader.dataset.transform = torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    return data_loader

def get_regularization_lambda(prm):
    return prm.get('weight_decay', 0.0)

def final_validate(model, val_loader, prm):
    model.to(get_device())
    criteria = nn.CrossEntropyLoss().to(get_device())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3, momentum=0.9)
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in val_loader:
            images = images.to(get_device())
            labels = labels.to(get_device())
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        accuracy = correct / total
    return accuracy

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def approved_hyperparameter_values(prm):
    if 'lr' in prm:
        assert isinstance(prm['lr'], float), 'must be a float'
        assert 0.001 <= prm['lr'] <= 0.1, 'out of range'
    if 'momentum' in prm:
        assert isinstance(prm['momentum'], (int, float)), 'must be a number'
        assert 0.0 <= prm['momentum'] <= 1.0, 'out of range'
    if 'weight_decay' in prm:
        assert isinstance(prm['weight_decay'], (int, float)), 'must be a number'
        assert 0.0 <= prm['weight_decay'] <= 0.1, 'out of range'