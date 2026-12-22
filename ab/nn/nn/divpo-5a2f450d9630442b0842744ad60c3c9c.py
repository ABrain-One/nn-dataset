import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the new shape guidelines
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
            nn.Dropout(p=prm.get('dropout', 0.2)),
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.to(device), device

def get_input_shape(in_shape):
    # Use in_shape as (batch, channels, height, width) per the new guidelines
    return (in_shape[1], 32, 32)  # Convert to (channels, width, height)

def count_params(net):
    return net.count_params()

def check_equivariance(net, prm, device):
    # Use this method to ensure your model is valid. If not, return a valid model.
    # This method will test the model with a trivial input and ensure the output channels match the expected output shape.
    # If you return from this function, it must be with a valid Net class definition.

    # Example check (you should replace this with your own logic):
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)
    valid_net = Net(in_shape, out_shape, prm, device)
    valid_net.to(device)
    x = torch.randn(2, *in_shape).to(device)
    valid_out = valid_net(x)
    assert valid_out.shape[1] == out_shape[0], "Output channels do not match expected shape"
    return valid_net

def construct_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device_input = torch.rand(*in_shape).unsqueeze(0).to(device)
    check_equivariance(Net(in_shape, out_shape, prm, device), prm, device)
    return Net(in_shape, out_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum'}