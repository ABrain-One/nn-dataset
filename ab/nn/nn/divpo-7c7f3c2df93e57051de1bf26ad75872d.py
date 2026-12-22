import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guide
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def build_model(train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = next(iter(train_data))[0].shape
    model = Net(in_shape, out_shape=(len(prm['labels']),), prm=prm, device=device)
    return model

def check_shape(shape):
    assert isinstance(shape, tuple) and len(shape) in (3, 4)
    assert shape[0] in {1, 3}
    if len(shape) == 4:
        assert shape[1] in {1, 3}

def invariant_shape(shape):
    # channels-first (C, H, W)
    return (shape[1], shape[2], shape[3]) if len(shape) == 4 else (1, shape[1], shape[2])

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)

def get_input_specs(prm):
    check_shape(prm['in_shape'])
    in_shape = invariant_shape(prm['in_shape'])
    return in_shape, torch.rand(*in_shape).dtype

def construct_model(in_shape, out_shape, prm):
    prm = prm or {}
    prm['labels'] = out_shape  # for consistency with FastAI style
    model = build_model(train_data, prm)
    prm['in_shape'] = in_shape
    prm['momentum'] = 0.9  # standard value for SGD
    train_setup(model, prm)
    return model