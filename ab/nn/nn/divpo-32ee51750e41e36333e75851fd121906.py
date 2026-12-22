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
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_sequence_order(model):
    # Check if the first layer is Conv2d, the second layer is ReLU, etc.
    layers = list(model.children())
    for i, layer in enumerate(layers[:-1]):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            assert isinstance(layers[i + 1], nn.ReLU)
        elif isinstance(layer, nn.ReLU):
            assert isinstance(layers[i + 1], (nn.Conv2d, nn.Linear))

def validate_prm(prm):
    assert 'lr' in prm
    assert 'momentum' in prm

def create_model(in_shape, out_shape, prm):
    validate_prm(prm)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    assert count_parameters(model) <= 500000
    check_sequence_order(model)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}