import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_val_split(dataset):
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    return train_dataset, val_dataset

def get_dataset(prm):
    if prm.get('dataset') == 'cifar10':
        transform = nn.Sequential(
            nn.RandomHorizontalFlip(),
            nn.RandomCrop(32, padding=4),
            nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),
        )
        dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        return train_val_split(dataset)

def configure_optimizers(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    model_size = model.count_params()
    assert model_size <= 500000, f"Total parameter count {model_size} exceeds the limit of 500000"
    return model

def train_loop(model, train_data, prm):
    device = next(model.parameters()).device
    model.train()
    optimizer = configure_optimizers(model, prm)
    criterion = nn.CrossEntropyLoss()
    
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()

def run_training(in_shape, out_shape, prm):
    prm = {**prm, 'dataset': 'cifar10'}
    train_dataset, val_dataset = get_dataset(prm)
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    model = create_model(in_shape, out_shape, prm)
    train_loop(model, train_data, prm)
    val_loop(model, val_data, prm)

def val_loop(model, val_data, prm):
    device = next(model.parameters()).device
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    print(f'Validation Accuracy: {100 * correct / total}%')

def main():
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'dataset': 'cifar10'}
    run_training(in_shape, out_shape, prm)

if __name__ == "__main__":
    main()