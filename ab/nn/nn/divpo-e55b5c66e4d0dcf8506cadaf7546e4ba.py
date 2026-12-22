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
        self.layer1 = self.make_layer(32, 32, 2)
        self.layer2 = self.make_layer(32, 64, 2, stride=2)
        self.layer3 = self.make_layer(64, 128, 2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def configure_optimizers(model, prm):
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9)
    )
    return optimizer

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)
    return model, configure_optimizers(model, prm), nn.CrossEntropyLoss()

def learn(model, train_data, prm):
    model, optimizer, criterion = train_setup(model, prm)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def in_shape_to_channels_first(in_shape):
    return (in_shape[1], in_shape[2], in_shape[3]) if len(in_shape) == 4 else in_shape

def get_equivalent_channels_first_shape(in_shape):
    channels_first_shape = in_shape_to_channels_first(in_shape)
    if len(in_shape) == 4 and in_shape[0] == 3:
        channels_first_shape = (3,) + channels_first_shape[1:]
    return channels_first_shape

def fetch_dataset_stats(dataset):
    return (torch.tensor([0.4914, 0.4822, 0.4465]), torch.tensor([0.2023, 0.1994, 0.2010]))

def train_setup_with_dataset(model, prm, dataset):
    train_dataset = dataset
    train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 32), shuffle=True, num_workers=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    return model, optimizer, criterion, train_data_loader, device

def train_dataset_for_pruning(model, prm):
    dataset = CIFAR10(root='./data', train=True, download=True, transform=transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*fetch_dataset_stats(CIFAR10(root='./data', train=True, download=True)))
    ]))
    train_dataset = dataset
    train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 32), shuffle=True, num_workers=2)
    return train_dataset, train_data_loader

def train(model, prm):
    train_dataset, train_data_loader = train_dataset_for_pruning(model, prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    model.train()
    for epoch in range(prm.get('epochs', 100)):
        for inputs, labels in train_data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

def target_pruning_ratio(model):
    total_params = sum(p.numel() for p in model.parameters())
    pruned_params = total_params * 0.5
    return pruned_params / total_params

def target_params_count(model):
    return int(model.get_total_params() * target_pruning_ratio(model))

def prune_model_by_ratio(model, ratio):
    total_params = sum(p.numel() for p in model.parameters())
    params_to_prune = total_params * ratio
    return prune_model_by_count(model, int(params_to_prune))

def prune_model_by_count(model, target_params):
    total_params = sum(p.numel() for p in model.parameters())