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
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device)
    return model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
in_channels = 3  # This is the default for RGB images, it will be overridden if in_shape[1] is provided
num_classes = 10

# Dummy input to infer input shape (channels-first C x H x W)
dummy_input = torch.randn(1, in_channels, 32, 32)
in_shape = (in_channels, 32, 32)

# Placeholder for out_shape and prm
out_shape = torch.Size([num_classes])
prm = {'lr': 0.01, 'momentum': 0.9}

# Instantiate the Net class with the dummy input shape
model = Net(in_shape, out_shape, prm, device)

# Check the total number of parameters to ensure it's under the limit
total_params = model.count_params()
assert total_params <= 500000, f"Total parameters {total_params} exceed the limit of 500000."