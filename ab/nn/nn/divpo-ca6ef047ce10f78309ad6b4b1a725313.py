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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def get_penalty(self):
        # L2 regularization (weight decay)
        return sum(p.pow(2).sum() for p in self.parameters() if p.requires_grad)

def get_volume(model):
    # Count weights (excluding batchnorm and dropout)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def fetch_data(device, prm):
    # Fetch CIFAR10 (use batch size 96 for edge-friendly training)
    transform = nn.Sequential(
        nn.Pad(padding=2),
        nn.RandomErasing(p=0.25),
        nn.AdaptiveAvgPool2d((32, 32))
    )
    dataset = torchvision.datasets.CIFAR10(
        root='/data', train=True, download=True, transform=transform
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=96, shuffle=True, pin_memory=True, num_workers=2
    )
    return dataloader

def train_loop(model, prm):
    # Edge-friendly training loop with early stopping
    best_loss = float('inf')
    early_stop = 5
    device = torch.device('cpu')
    data_loader = fetch_data(device, prm)
    model.train_setup(prm)

    for epoch in range(1, 101):
        model.learn(data_loader)
        val_loss = validate_loop(model, device, prm)
        if val_loss < best_loss:
            best_loss = val_loss
            early_stop = 0
        else:
            early_stop += 1
        if early_stop >= 5:
            break

    return model

def validate_loop(model, device, prm):
    # Validate with no grad
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for inputs, labels in fetch_data(device, prm):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
    return total_loss / len(fetch_data(device, prm).dataset)

def prm_from_args(args):
    # Create prm from command line args
    return {
        'lr': args.lr,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'dropout': args.dropout
    }

def main(args):
    prm = prm_from_args(args)
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device='cpu')
    volume = get_volume(model)
    assert volume <= 500000, f'Total weights: {volume} exceed budget by {volume - 500000}.'

    prm_check = set(prm.keys())
    supported = set(supported_hyperparameters())
    assert supported.issubset(prm_check), f'Missing or unexpected hyperparameters: {prm_check.symmetric_difference(supported)}'

    train_data = fetch_data(model.device, prm)
    model = train_loop(model, prm)
    model_path = 'model.pth'
    torch.save(model.state_dict(), model_path)

if __name__ == '__main__':
    import argparse
    import torchvision
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--momentum', type=float, default=0.8)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--dropout', type=float, default=0.3)
    args = parser.parse_args()
    main(args)