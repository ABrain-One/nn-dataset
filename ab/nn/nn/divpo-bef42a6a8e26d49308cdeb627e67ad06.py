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
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)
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
        x = self.avg_pool(x)
        x = x.flatten(1)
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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_to_config(prm):
    cfg = {'batch_size': prm.get('batch_size', 64)}
    cfg.update({'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)})
    if 'weight_decay' in prm:
        cfg['weight_decay'] = prm['weight_decay']
    return cfg

def get_data_loaders(dataset, prm):
    batch_size = prm_to_config(prm)['batch_size']
    pin_memory = 'cuda' in prm['device'].type()
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)

def train_setup(self_or_cls, prm, device):
    model = self_or_cls(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model

def learn(self_or_cls, model, train_data):
    model.learn(train_data)
    return model

def get_model(prm):
    prm = {k: v for k, v in prm.items() if k in supported_hyperparameters()}
    device = torch.device('cpu')
    cfg = prm_to_config(prm)
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    train_data = get_data_loaders(dataset, prm)
    model = train_setup(Net, prm, device)
    model = learn(Net, model, train_data)
    return model, cfg, supported_hyperparameters()

# Include the following lines to produce a valid Python script:
if __name__ == "__main__":
    prm = {"lr": 0.01, "momentum": 0.9, "weight_decay": 0.0005}
    model, cfg, supported = get_model(prm)
    print(f"Model:\n{model}\nConfig: {cfg}\nSupported hyperparameters: {supported}")