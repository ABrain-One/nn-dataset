import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape, do NOT hardcode
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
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
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparams(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                                          transform=torchvision.transforms.ToTensor()),
                                             batch_size=64, shuffle=False)
    prm['epochs'] = 1
    best_loss = float('inf')
    best_hyperparams = prm.copy()
    for _ in range(5):  # limit to 5 trials for edge-friendliness
        model.train_setup(prm)
        model.optimizer.zero_grad()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_hyperparams = prm.copy()
                if count_params(model) <= 500000:
                    break
        if count_params(model) <= 500000:
            break
    return best_hyperparams

def generate_model(in_shape, out_shape, prm):
    best_hyperparams = get_best_hyperparams(in_shape, out_shape, prm)
    model = Net(in_shape, out_shape, best_hyperparams, torch.device('cpu'))
    model.load_state_dict(torch.load('best_model.pth'))
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}