import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 64, kernel_size=3, stride=2, padding=1),
            Block(64, 128, kernel_size=3, stride=2, padding=1),
            Block(128, 256, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=prm.get('dropout', 0.3))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        self.to(device)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(features={self.features}, classifier={self.classifier})'

def check_shape(shape):
    assert isinstance(shape, tuple)
    assert len(shape) == 4
    assert shape[1] in {1, 3}  # channels
    assert shape[2] > 0 and shape[3] > 0  # width, height

def create_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    class_count = out_shape[0]
    assert class_count > 0
    assert isinstance(prm, dict)
    assert device.lower().startswith('cuda')

    model = Net(
        in_shape,
        out_shape,
        prm,
        device
    )
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000

    def train_wrapper(model, train_data):
        model.features.requires_grad_(False)
        model.features.conv1.requires_grad_(True)
        model.features.bn1.requires_grad_(True)
        model._learn = model.learn

        def learn(model, train_data):
            model._learn(train_data)
            model.features.requires_grad_(False)
            for name, param in model.features.named_parameters():
                if 'conv1' in name or 'bn1' in name:
                    param.requires_grad_(True)

        model.learn = types.MethodType(learn, model, Net)

    import types
    train_wrapper(model, None)
    return model