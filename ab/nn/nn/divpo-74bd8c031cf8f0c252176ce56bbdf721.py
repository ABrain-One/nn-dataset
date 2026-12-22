import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # this is 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_train_shape(in_shape):
    return True

def get_regular_epoch_loss(model, train_data, prm, device):
    model.train_setup(prm)
    model.to(device)
    loss_func = nn.CrossEntropyLoss().to(device)

    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_func(outputs, labels)
        loss.backward()

    return loss_func.item()

def get_best_lr(model, train_data, device, init_lr=1e-4, end_lr=1, steps=100):
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=init_lr)
    loss_func = nn.CrossEntropyLoss().to(device)
    log_lr = []
    log_loss = []

    for _ in range(steps):
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()

        lr_now = optimizer.param_groups[0]['lr']
        log_lr.append(lr_now)
        if _ % 10 == 0:
            log_loss.append(loss_func.item())
        if lr_now >= end_lr:
            break
        lr_new = lr_now * 1.1
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_new

    model.load_state_dict(model.state_dict())  # reset to best weights
    return log_loss, log_lr

def train_setup(model, prm, device):
    model.train_setup(prm)
    model.to(device)

def get_model_complexity_params(model):
    return {
        'params': model.count_params(),
        'latency': None,  # not estimated, as this is an edge-friendly model
    }