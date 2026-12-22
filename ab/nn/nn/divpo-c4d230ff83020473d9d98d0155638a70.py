import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, use_bn=False)
        self.layer2 = nn.Sequential(
            Block(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        self.to(device)
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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

    def __repr__(self):
        return super().__repr__() + f"\n{self.stem}\n{self.layer1}\n{self.layer2}\n{self.layer3}\n{self.layer4}\n{self.layer5}"

def check_shape(shape):
    return len(shape) == 4 and shape[1] > 0 and all(i > 0 for i in shape[2:])

def validate_prm(prm):
    return isinstance(prm, dict) and all(isinstance(k, str) for k in prm)

def parse_args(argv):
    import argparse
    parser = argparse.ArgumentParser(description='PyTorch CIFAR training')
    parser_group = parser.add_mutually_exclusive_group(required=True)
    parser_group.add_argument('--train-data', metavar='PATH',
                              help='path to dataset (default: None)')
    parser_group.add_argument('--model-out', metavar='PATH',
                              help='path to save model (default: None)')
    parser.add_argument('--epochs', default=2, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_initial(argv)
    return parser.parse_args()

def main(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(100,), prm=prm, device=device)
    assert check_shape((3, 32, 32)), 'Invalid input shape'
    assert validate_prm(prm), 'Invalid hyperparameters'

    train_data = None
    if prm.get('train-data', None):
        train_dataset = torchvision.datasets.CIFAR100(root=prm['train-data'], train=True, download=True, transform=transforms.ToTensor())
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
        train_data = iter(train_loader)

    model.train_setup(prm)
    if train_data:
        model.learn(train_data)

    if prm.get('model-out', None):
        torch.save(model.state_dict(), prm['model-out'])

if __name__ == '__main__':
    args = parse_args(sys.argv[1:])
    prm = {'lr': 0.01, 'momentum': 0.9, 'train-data': args.train_data}
    if args.epochs > 1:
        prm['epochs'] = args.epochs
    main(prm)