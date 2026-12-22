import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # should be 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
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

def get_train_batch(data_obj, device):
    data, _ = next(iter(data_obj))
    return data.to(device)

def learn_for_epoch(model, data_obj, prm, device):
    model.train_setup(prm)
    train_data = data_obj.to(device)
    train_batch = get_train_batch(data_obj, device)
    model.learn([(train_batch, torch.zeros(train_batch.shape[0], dtype=torch.long, device=device))])
    return model

def train_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    data_obj = torch.utils.data.DataLoader(torch.rand(100, *in_shape), batch_size=32, shuffle=True)
    model = learn_for_epoch(model, data_obj, prm, device)
    return model

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def check_model_size(model):
    return get_model_size(model) <= 500000

def select_training_data(dataset):
    return dataset

def train_and_get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    dataset = select_training_data(dataset)
    model = train_model(in_shape, out_shape, prm, device)
    assert check_model_size(model), 'Model size exceeded limit.'
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def train_for_epochs(model, train_data, prm):
    model.train()
    for epoch in range(prm.get('epochs', 1)):
        for inputs, labels in train_data:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria(outputs, labels)
            loss.backward()
            model.optimizer.step()
    return model

import torchvision.transforms as transforms

def create_transforms(input_size):
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

def create_data_loader(dataset, transforms, batch_size):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

def create_datasets(train_transforms, test_transforms):
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transforms)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transforms)
    return train_dataset, test_dataset

def prepare_for_training(model, train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    best_hyperparameters = get_best_hyperparameters()
    learning_rate = best_hyperparameters['lr']
    momentum = best_hyperparameters['momentum']
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    criterion = nn.CrossEntropyLoss()
    model.train()
    return model, optimizer, criterion

def train_model_with_data(train_dataset, test_dataset, prm):
    input_size = prm.get('input_size', 32)
    batch_size = prm.get('batch_size', 32)
    train_transforms = create_transforms(input_size)
    test_transforms = create_transforms(input_size)
    train_data_loader = create_data_loader(train_dataset, train_transforms, batch_size)
    test_data_loader = create_data_loader(test_dataset, test_transforms, batch_size)
    model = Net(in_shape=(3, input_size, input_size), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model, optimizer, criterion = prepare_for_training(model, train_data_loader, prm)