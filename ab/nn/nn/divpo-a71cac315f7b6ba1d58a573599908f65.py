import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_valid_size(prm):
    return prm.get('batch_size', 64)

def get_data_loaders(prm):
    batch_size = train_valid_size(prm)
    kwargs = {'num_workers': 1, 'pin_memory': True} if torch.cuda.is_available() else {}
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, **kwargs), None

def learn_model(model, train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    optimizer = model.optimizer
    criterion = model.criteria[0]
    model.to(device)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    return model

def get_best_channels(channels, layer_sizes, batch_size):
    best_channels = None
    best_params = 500000
    for in_channels in channels:
        model = Net(in_shape=(in_channels, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
        params = model.count_params()
        if params <= best_params:
            best_params = params
            best_channels = in_channels
    return best_channels

def get_best_layersize(channels, layer_sizes, batch_size):
    best_layersize = None
    best_params = 500000
    for out_channels in layer_sizes:
        for in_channels in channels:
            model = Net(in_shape=(in_channels, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
            params = model.count_params()
            if params <= best_params:
                best_params = params
                best_layersize = out_channels
    return best_layersize

def design_model(in_shape, out_shape, prm):
    channels = [32, 64, 128]
    layer_sizes = [32, 64, 128]
    best_channels = get_best_channels(channels, layer_sizes, train_valid_size(prm))
    best_layersize = get_best_layersize(channels, layer_sizes, train_valid_size(prm))
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.layer1 = model.make_layer(in_channels=best_channels, out_channels=best_layersize, blocks=3, stride=1)
    model.layer2 = model.make_layer(best_layersize, best_layersize * 2, 3, 2)
    model.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
    model.classifier = nn.Sequential(
        nn.Dropout(p=prm.get('dropout', 0.5)),
        nn.Linear(best_layersize * 4 * 4, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, out_shape[0])
    )
    return model, model.count_params()