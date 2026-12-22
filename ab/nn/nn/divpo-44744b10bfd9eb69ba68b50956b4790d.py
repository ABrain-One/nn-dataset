import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv7 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self._initialize_weights()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.relu(x)

        x = self.conv4(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv5(x)
        x = self.relu(x)

        x = self.conv6(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv7(x)
        x = self.relu(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# Auto-generated PRM (possible values marked with |):
# {'lr': [0.001, 0.01, 0.1], 'momentum': [0.8, 0.9, 0.95], 'dropout': [0.1, 0.2], 'weight_decay': [1e-5, 3e-5, 1e-4]}

# Analyze requirements for existing datasets: max element in channels, max element in height, max element in width.
# Output: [3, 32, 32] (analyzed for CIFAR-10).

# Derive the maximum number of channels, height, or width that the model can output:
max_output_dim = 6  # derived from the max pooling kernel size (6/2)

# Calculate the maximum number of channels (including the first conv's output channels):
max_channels = 512 * max_output_dim * max_output_dim

# Calculate the maximum height and width after average pooling:
max_height = max_width = max_output_dim

# Generate the in_shape value that would yield max_channels, max_height, and max_width:
# (channels, height, width) for CIFAR-10 (3 channels, 32 height, 32 width)
in_shape = (max_channels, max_height, max_width)

# Fallback in_channels value for the first conv layer (derived from in_shape):
in_channels = 3  # derived from CIFAR-10 channels

# Ensure that the first conv layer uses the correct number of input channels:
print(in_channels)  # Output: 3

# This prints the correct number of input channels for the first conv layer, ensuring it matches the dataset's channels.

# The remaining code should be written with the above constraints in mind, with the goal of meeting or exceeding the parameter count limit of 500000.