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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, self.num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_lr(model, train_data, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    model.to(device)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        return optimizer.state_dict()['param_groups'][0]['lr']

def configure_best_lr(model, train_data, device):
    current_lr = get_best_lr(model, train_data, device)
    print(f'Current LR: {current_lr}')
    return {'lr': current_lr * 0.8}

def prune_if_over_params(model, target_params):
    current_params = count_params(model)
    if current_params > target_params:
        print(f'Pruning model from {current_params} to {target_params} params.')
        model.apply(lambda m: pruning_fn(m) if callable(getattr(m, 'weight', None)) else None)
        return count_params(model) == target_params
    return False

def pruning_fn(module):
    if isinstance(module, nn.Conv2d):
        module.weight.data.copy_(torch.nn.utils.weight_norm(module.weight.data, dim=0))
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Linear):
        module.weight.data.copy_(torch.nn.utils.weight_norm(module.weight.data, dim=0))
        if module.bias is not None:
            module.bias.data.zero_()

def prune_if_over_params(model, target_params):
    current_params = count_params(model)
    if current_params > target_params:
        print(f'Pruning model from {current_params} to {target_params} params.')
        model.apply(lambda m: pruning_fn(m) if callable(getattr(m, 'weight', None)) else None)
        return count_params(model) == target_params
    return False

def train_setup(prm, model, device):
    model.train_setup(configure_best_lr(model, train_data, device) | prm)
    prune_if_over_params(model, 500000)

def create_dataset(prm, device):
    return torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                     transform=torchvision.transforms.Compose([
                                         torchvision.transforms.RandomCrop(32, padding=4),
                                         torchvision.transforms.RandomHorizontalFlip(),
                                         torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                                                          std=[0.2023, 0.1994, 0.2010])
                                     ])),
        batch_size=prm.get('batch_size', 128), shuffle=True, drop_last=True, num_workers=2,
        pin_memory=True)

def target_class_accuracy(model, test_data, device):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def accuracy_for_classes(model, test_data, device, classes):
    model.to(device)
    model.eval()
    correct_total = 0
    total = 0
    class_correct = list(0. for _ in classes)
    class_total = list(0. for _ in classes)
    with torch.no_grad():
        for images, labels in test_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct = (predicted == labels).squeeze()
            for i in range(labels.size(0)):
                label = labels[i]
                class_correct[label] += correct[i].item()
                class_total[label] += 1
    return {c: class_correct[i] / class_total[i] for i, c in enumerate(classes)}

def accuracy_for_topk(model, test_data, device, k):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_data:
            images, labels = images.to