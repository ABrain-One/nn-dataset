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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def set_learning_rate(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    def get_dropout_ratio(self):
        return self.classifier[0].p

def get_train_transform(size):
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.RandomResizedCrop(size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomApply(nn.ModuleList([
            nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)
        ]), p=0.8),
        nn.RandomGrayscale(p=0.2),
        nn.Normalize(0.5, 0.5)
    )

def get_test_transform(size):
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.Resize(size),
        nn.Normalize(0.5, 0.5)
    )

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def set_learning_rate(model, lr):
    for param_group in model.optimizer.param_groups:
        param_group['lr'] = lr

def get_dropout_ratio(model):
    return model.classifier[0].p

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['dropout'] = get_dropout_ratio(model)
    model_size = sum(p.numel() for p in model.parameters())
    assert model_size <= 500000, f'Total parameter count {model_size} exceeds limit {500000}'
    return model

def get_train_transform(size):
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.RandomResizedCrop(size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomApply(nn.ModuleList([
            nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)
        ]), p=0.8),
        nn.RandomGrayscale(p=0.2),
        nn.Normalize(0.5, 0.5)
    )

def get_test_transform(size):
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.Resize(size),
        nn.Normalize(0.5, 0.5)
    )

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['dropout'] = get_dropout_ratio(model)
    model_size = sum(p.numel() for p in model.parameters())
    assert model_size <= 500000, f'Total parameter count {model_size} exceeds limit {500000}'
    return model

def get_train_transform():
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.RandomResizedCrop(32, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomApply(nn.ModuleList([
            nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)
        ]), p=0.8),
        nn.RandomGrayscale(p=0.2),
        nn.Normalize(0.5, 0.5)
    )

def get_test_transform():
    return nn.Sequential(
        nn.Pad2d(4, padding_mode='reflect'),
        nn.Resize(32),
        nn.Normalize(0.5, 0.5)
    )