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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters())

def get_train_transform(size):
    return nn.Sequential(
        nn.Pad(padding=2, padding_mode='reflect'),
        nn.RandomErasing(p=0.5),
        nn.RandomHorizontalFlip(p=0.5),
        nn.RandomVerticalFlip(p=0.5),
        nn.RandomRotation(degrees=(-15, 15)),
        nn.CenterCrop(size)
    )

def get_test_transform(size):
    return nn.Sequential(
        nn.Pad(padding=2, padding_mode='reflect'),
        nn.CenterCrop(size)
    )

def get_dataset(prm):
    train_transform = get_train_transform(32)
    test_transform = get_test_transform(32)
    dataset_root = prm.get('data_root', './data')
    train_dataset = torchvision.datasets.CIFAR10(
        root=dataset_root,
        train=True,
        download=True,
        transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=dataset_root,
        train=False,
        download=True,
        transform=test_transform
    )
    return train_dataset, test_dataset

def get_data_loader(prm, is_train=True):
    dataset, _ = get_dataset(prm)
    batch_size = prm.get('batch_size', 64)
    shuffle = True if is_train else False
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def create_model(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)  # channels-first C x H x W
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    return model

def train(prm):
    model = create_model(prm)
    train_loader = get_data_loader(prm)
    model.train_setup(prm)
    for epoch in range(1, prm.get('epochs', 1) + 1):
        model.learn(train_loader)
        print(f'Epoch {epoch}, trained with {model.get_complexity():,} parameters')
    return model

def main(prm):
    # Evaluator requires this function to return the final model and accuracy
    model = train(prm)
    test_loader = get_data_loader(prm, is_train=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            inputs, labels = data
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f'Test Accuracy of the model on the 10000 test images: {accuracy:.2f}%')
    return model, accuracy