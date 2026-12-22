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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_color(self, color_format):
        if color_format == 'gray':
            # Convert grayscale image to RGB
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        return self

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.2)

    def get_weight_decay(self, prm):
        return prm.get('weight_decay', 0.0005)

    def get_input_resolution(self):
        # For CIFAR-10, the input resolution is always 32x32 (32,32)
        return (32, 32)

    def get_transforms(self):
        # Define standard transforms for CIFAR-10
        return nn.Sequential(
            nn.RandomHorizontalFlip(),
            nn.RandomCrop(32, padding=4),
            nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
        )

    def get_batch_size(self, prm):
        return prm.get('batch_size', 128)

    def get_epochs(self, prm):
        return prm.get('epochs', 100)

    def get_device(self):
        return self.device

    def get_optimizer(self):
        return self.optimizer

    def get_criterion(self):
        return self.criteria[0]

    def get_scheduler(self, prm):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=prm.get('step_size', 30), gamma=prm.get('gamma', 0.1))

    def get_data_loader(self, dataset, prm):
        batch_size = self.get_batch_size(prm)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    def fit(self, dataset, prm):
        train_data = self.get_data_loader(dataset, prm)
        self.train_setup(prm)
        for epoch in range(self.get_epochs(prm)):
            self.learn(train_data)
            if self.get_scheduler(prm):
                self.get_scheduler(prm).step()
        return self.count_params() <= 500000


def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, prm['lr'], device

def get_optimizer(model):
    return model.get_optimizer()

def get_criterion(model):
    return model.get_criterion()

def get_data_loader(dataset, prm):
    return model.get_data_loader(dataset, prm)

def learn(train_data, model, prm):
    model.learn(train_data)

def count_params(model):
    return model.count_params()

def from_color(model, color_format):
    return model.from_color(color_format)

def get_input_resolution(model):
    return model.get_input_resolution()

def get_transforms(model):
    return model.get_transforms()

def get_device(model):
    return model.get_device()

def get_learning_rate(model, prm):
    return model.get_learning_rate(prm)

def get_momentum(model, prm):
    return model.get_momentum(prm)

def get_dropout(model, prm):
    return model.get_dropout(prm)

def get_weight_decay(model, prm):
    return model.get_weight_decay(prm)

def get_epochs(model, prm):
    return model.get_epochs(prm)

def get_batch_size(model, prm):
    return model.get_batch_size(prm)

def get_step_size(model, prm):
    return model.get_step_size(prm)

def get_gamma(model, prm):
    return model.get_gamma(prm)

def get_scheduler(model, prm):
    return model.get_scheduler(prm)

def fit(dataset, prm):
    model, prm['lr'], device = train_setup(prm)
    train_data = get_data_loader(dataset, prm)
    learn(train_data, model, prm)
    return count_params(model) <= 500000

def evaluate(model, data_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(model.get_device()), labels.to(model.get_device())