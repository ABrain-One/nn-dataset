import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(64, 64, 2, 1)
        self.layer2 = self._make_layer(64, 128, 2, 2)
        self.layer3 = self._make_layer(128, 256, 2, 2)
        self.layer4 = self._make_layer(256, 512, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_kwargs(prm):
    kwargs = {}
    for hp in supported_hyperparameters():
        kwargs[hp] = prm.get(hp, None)
    return kwargs

def train_setup(prm):
    kwargs = prm_to_kwargs(prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model

def learn(model, train_data):
    model.learn(train_data)

def get_model():
    return Net

def get_class_to_train():
    return Net

def get_hyperparameters():
    return supported_hyperparameters()

def get_prm_to_kwargs():
    return prm_to_kwargs

def get_train_setup():
    return train_setup

def get_learn():
    return learn

def get_supported_hyperparameters():
    return supported_hyperparameters()

def get_in_shape():
    return (3, 32, 32)

def get_out_shape():
    return (10,)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_criterion():
    return nn.CrossEntropyLoss()

def get_optimizer(model, prm):
    kwargs = prm_to_kwargs(prm)
    return torch.optim.SGD(model.parameters(), lr=kwargs['lr'], momentum=kwargs['momentum'])

def get_scheduler(optimizer, prm):
    kwargs = prm_to_kwargs(prm)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=kwargs.get('lr_decay', 0.1))

def get_transforms(train=True):
    if train:
        return nn.Sequential(
            nn.RandomResizedCrop(size=32, scale=(0.64, 1.0), ratio=(0.75, 1.3333)),
            nn.RandomHorizontalFlip(),
            nn.RandomApply(transforms=[
                nn.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
                nn.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 0.5)),
            ], p=0.5)
        )
    else:
        return nn.Sequential(
            nn.Resize(size=(32, 32)),
            nn.CenterCrop(size=(32, 32))
        )

def get_train_transforms():
    return get_transforms(train=True)

def get_val_transforms():
    return get_transforms(train=False)

def get_data_transforms(train):
    if train:
        return get_train_transforms()
    else:
        return get_val_transforms()

def get_data_loader(dataset, batch_size, prm):
    transforms = get_data_transforms(train=True)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, transform=transforms)

def get_test_loader(dataset, batch_size):
    transforms = get_data_transforms(train=False)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=2, pin_memory=True, transform=transforms)

def get_train_data_loader(dataset, batch_size, prm):
    return get_data_loader(dataset, batch_size, prm)

def get_val_data_loader(dataset, batch_size):
    return get_test_loader