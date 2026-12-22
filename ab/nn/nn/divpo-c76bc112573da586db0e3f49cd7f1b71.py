import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override, channels-first
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_transform(image_size):
    return nn.Sequential(
        nn.ConstantPad2d(padding=4, fill=0),
        nn.RandomCrop(image_size),
        nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        nn.RandomHorizontalFlip()
    )

def get_data_loaders(batch_size, prm):
    from torchvision import datasets, transforms
    crop_size = 32  # standard crop size for CIFAR-10

    train_transform = nn.Sequential(
        transforms.RandomCrop(crop_size, padding=4),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    )

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    root_dir = './data'
    train_dataset = datasets.CIFAR10(root_dir, train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root_dir, train=False, download=True, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

def train(model, train_loader, prm):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_loader)
        if epoch % 5 == 0:
            val_loss = validate(model, train_loader, prm)
            print(f'Epoch {epoch}, Train Loss: {val_loss:.4f}')

def validate(model, data_loader, prm):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(model.device), target.to(model.device)
            output = model(data)
            loss = nn.CrossEntropyLoss()(output, target)
            total_loss += loss.item() * data.size(0)
    avg_loss = total_loss / len(data_loader.dataset)
    return avg_loss

def run():
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)
    prm = {
        'epochs': 10,
        'lr': 0.01,
        'momentum': 0.9,
        'dropout': 0.3
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Net(in_shape, out_shape, prm, device)
    train_loader, _ = get_data_loaders(64, prm)
    total_params = model.count_params()

    assert total_params <= 500000, f"Total params {total_params} exceeds limit of 500000"

    train(model, train_loader, prm)

    try:
        if not torch.cuda.is_available():
            raise AssertionError("Edge-friendly model must run on CPU")
        model_to_export = model.to(device)
    except ValueError:
        model_to_export = model  # Fall back to CPU version for export

    response = {
        "model": model_to_export,
        "params": total_params,
        "prm": prm,
        "min_value": 0.0,
        "max_value": 1.0,
        "input_specs": {
            "shape": in_shape,
            "dtype": torch.float32
        }
    }
    return response

if __name__ == "__main__":
    run()