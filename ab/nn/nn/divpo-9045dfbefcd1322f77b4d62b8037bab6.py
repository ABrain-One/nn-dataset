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
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.in_size = (32, 32)  # CIFAR-10 image size
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.AvgPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.AvgPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(prm):
    return None  # This is a dummy check_shape function. In a real scenario, it would validate input shapes.

def train_pipeline(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)  # Channels-first shape expected by the model
    out_shape = (10,)
    dataset_path = './data'  # Placeholder for the dataset path
    train_dataset = torchvision.datasets.CIFAR10(dataset_path, train=True, download=True,
                                                 transform=torchvision.transforms.ToTensor())
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 64), shuffle=True)
    model = Net(in_shape, out_shape, prm, device)
    model_size = model.count_params()
    assert model_size <= 500000, 'Model parameter count exceeds the limit.'
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
    return model

def tune_hyperparameters(hyper_space, prm):
    if 'lr' not in hyper_space:
        hyper_space['lr'] = [0.01, 0.001, 0.0001]
    if 'momentum' not in hyper_space:
        hyper_space['momentum'] = [0.9, 0.85, 0.8]
    return hyper_space

def get_best_hyperparameters(hyper_space, prm):
    best_acc = 0
    best_hyperparams = {}
    for lr in hyper_space['lr']:
        for momentum in hyper_space['momentum']:
            new_prm = {**prm, 'lr': lr, 'momentum': momentum}
            try:
                model = train_pipeline(new_prm)
                val_dataset = torchvision.datasets.CIFAR10(dataset_path, train=False, download=True,
                                                           transform=torchvision.transforms.ToTensor())
                val_data = torch.utils.data.DataLoader(val_dataset, batch_size=prm.get('batch_size', 64))
                accuracy = validate_model(model, val_data)
                if accuracy > best_acc:
                    best_acc = accuracy
                    best_hyperparams = new_prm
            except RuntimeError:
                continue
    return best_hyperparams

def validate_model(model, val_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images, labels = images.to(model.device), labels.to(model.device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def generate_model(in_shape, out_shape, prm):
    hyper_space = {'lr': [0.01, 0.001], 'momentum': [0.9, 0.85]}
    prm_copy = {k: v for k, v in prm.items() if k not in ['lr', 'momentum']}
    best_hyperparams = get_best_hyperparameters(hyper_space, prm_copy)
    return train_pipeline(best_hyperparams)