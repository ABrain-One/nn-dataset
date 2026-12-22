import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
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
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_shape_and_train(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    assert isinstance(model, nn.Module)
    inputs = torch.rand(in_shape)
    try:
        outputs = model(inputs)
        assert outputs.shape[0] == in_shape[0] and len(outputs.shape) == 2 and outputs.shape[1] == out_shape[0]
    except AssertionError as e:
        print(f"Output shape mismatch: {outputs.shape} != {(in_shape[0], out_shape[0])}")
        raise e
    loss_fn = nn.CrossEntropyLoss()
    targets = torch.empty(in_shape[0], dtype=torch.long).random_(out_shape[0])
    try:
        loss = loss_fn(outputs, targets)
        assert loss.item() >= 0.0
    except AssertionError as e:
        print(f"Loss value invalid: {loss.item()}")
        raise e
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    optimizer.zero_grad()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None
    try:
        model.train_setup(prm)
    except Exception as e:
        print(f"Failed during training setup: {e}")
        raise e
    inputs = inputs.to('cpu')
    try:
        model.learn([(inputs, targets)])
    except Exception as e:
        print(f"Failed during learn(): {e}")
        raise e
    return True

# Dummy output to avoid syntax error
print("Dummy output to avoid syntax error")