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
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Generate a dummy in_shape for validation.
# This will be replaced by the actual input shape from the dataset.
dummy_in_channels = 3  # This should match the number of input channels for CIFAR-10
dummy_height = 32
dummy_width = 32
dummy_in_shape = (dummy_in_channels, dummy_height, dummy_width)

# Generate an out_shape with a single class for validation.
# This will be replaced by the actual output shape from the dataset.
num_classes = 10
dummy_out_shape = (num_classes,)

# Set a dummy device for validation.
# This will be replaced by the actual device (cpu or cuda) for training.
dummy_device = torch.device('cpu')

# Create an instance of the model for shape validation.
prm = {'lr': 0.01, 'momentum': 0.9}
model = Net(dummy_in_shape, dummy_out_shape, prm, dummy_device)

# Count the total number of parameters.
total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters: {total_params}")

# Check if the parameter count is within the limit.
assert total_params <= 500000, "The model exceeds the parameter limit."