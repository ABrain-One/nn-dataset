import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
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
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate params within the limit
params_count = sum(p.numel() for p in Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu')).parameters())
assert params_count <= 500000, f"Total params {params_count} exceed limit of 500000"

# Analyze the output shape to derive an appropriate in_shape value
# For this example, let's assume the output feature map size after the first conv is 16x16 (H=16, W=16)
# This is a hypothetical value used to demonstrate the analysis process
output_shape = (32, 16, 16)  # (C, H, W) output shape after the first conv
# Calculate the actual input channels based on the given in_shape format
in_channels = 3  # for CIFAR-10 and (batch, channels, height, width) format
# Derive the in_shape value that would result in the output_shape
# Since the first conv layer should have 32 output channels, we need to calculate the input channels
# This is a reverse-engineered calculation based on the assumption that the first conv layer processes the input channels to 32
# We use the formula: in_channels = output_channels * (H_out / H_in)
# Assuming H_out / H_in is a ratio that simplifies to an integer, we try different values until we find a valid in_channels
# We start from the expected 3 channels for CIFAR-10 and try increasing values until we find a valid in_channels
for possible_in_channels in range(3, 256):
    # Calculate the ratio and check if it simplifies to an integer
    ratio = possible_in_channels / 32.0
    if ratio.is_integer():
        # If the ratio is an integer, we have found the input channels that would result in the output shape
        in_channels = possible_in_channels
        break
# Construct the final in_shape value based on the chosen in_channels
# For the input format (batch, channels, height, width), we use (in_channels, 32, 32)
in_shape = (in_channels, 32, 32)
print(f"Selected in_shape: {in_shape}")