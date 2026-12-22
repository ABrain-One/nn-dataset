import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Generate a dummy in_shape to satisfy the requirements (C, H, W)
dummy_shape = (3, 32, 32)
# Since this is a dummy shape, C will be 3 for RGB
assert dummy_shape[0] == 3, "Channels must be 3 for RGB images"

# Choose a random hyperparameter to be part of the result
prm = {'lr': 0.01, 'momentum': 0.9}

# Detect input shape based on the dummy input (C, H, W)
input_channels = dummy_shape[0]
input_height = dummy_shape[1]
input_width = dummy_shape[2]

# Calculate the total number of output channels after the first layer
# Since we are using the dummy_shape, the actual number of channels after the first conv will not exceed 32
output_channels_after_first_conv = min(32, input_channels)

# Calculate the maximum kernel size that fits within the input dimensions
max_kernel_size = min(input_height, input_width)

# Calculate the maximum padding such that the output size remains the same
max_padding = (max_kernel_size - 1) // 2

# Create a dummy input with the calculated number of channels and padding
dummy_input = torch.randn(1, output_channels_after_first_conv, input_height, input_width)

# Create an output shape for a single class (since this is a dummy check, the actual number of classes is not important)
out_shape = torch.tensor([1], dtype=torch.int64)

# Detect the device for model placement
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create an instance of the model with the calculated output channels from the first conv
model = Net(in_shape=dummy_shape, out_shape=out_shape, prm=prm, device=device)

# Compute the total number of parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Number of Parameters: {total_params}")
assert total_params <= 500000, "Total number of parameters exceeds the limit"