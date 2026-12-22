import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)

# This is the Net class that will be instantiated.
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            # Using in_channels = in_shape[1] as per the new input shape requirement
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 512, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512*6*6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 10)
        )
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.total_params = self.get_n_params()


    def forward(self, x):
        x = self.features(x)
        return x

    def get_n_params(self):
        total_params = sum(p.numel() for p in self.parameters())
        return total_params

    def train_setup(self, prm):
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
            self.optimizer.step()