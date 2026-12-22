import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True, use_relu=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=(not use_bn)),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
        ]
        if use_relu:
            layers.append(nn.ReLU(inplace=True))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 64, kernel_size=3, stride=1, padding=1, use_bn=True, use_relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1, use_bn=True, use_relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, stride=1, padding=1, use_bn=True, use_relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, kernel_size=3, stride=1, padding=1, use_bn=True, use_relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512 * 8 * 8, num_classes)
        self.to(device)

        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f"{self.__class__.__name__}(params={sum(p.numel() for p in self.parameters() if p.requires_grad)}"

def check_shape(o):
    assert isinstance(o, tuple) and len(o) == 4, "must return a B x C x H x W torch.Size"
    assert o[1] == 3, "channels must be 3"

def export_to_script(model):
    return type(model)(**{k: v for k, v in model.__dict__.items() if k not in ('features', 'classifier')})

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    assert isinstance(model, Net)
    assert len(model) == 2, "must be one module + classifier"
    assert all(isinstance(m, Block) for m in model[0])
    model.classifier = nn.Sequential(
        nn.AdaptiveAvgPool2d((6, 6)),
        nn.Flatten(),
        nn.Linear(512 * 6 * 6, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=prm.get('dropout', 0.5), inplace=True),
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=prm.get('dropout', 0.5), inplace=True),
        nn.Linear(4096, out_shape[0])
    )
    model = export_to_script(model)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}