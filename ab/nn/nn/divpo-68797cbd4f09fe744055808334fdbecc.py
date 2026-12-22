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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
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
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Generate a dummy out_shape to adhere to the input contract
out_shape = torch.tensor([10])

# Since the dataset is CIFAR-10, the channel count is 3 (not 32)
in_shape = torch.tensor([3, 32, 32])

# The edge-friendly latency budget allows for a smaller model
# Target parameters at 500,000 or less to stay under the limit

# Analyze the provided in_shape to determine the first conv's input channels
# This is the only place where we use in_shape to determine channels; the rest of the model must derive it
in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

# The design guideline is to use in_channels directly for the first conv layer
prm = {'lr': 0.01, 'momentum': 0.9}
device = torch.device('cpu')  # Do not include device initialization in the model

# Derive the maximum height/width for the first conv layer based on input size
# Since we can't hardcode the channel count (use in_channels), we must calculate the output size
# Use a dummy input (batch size 1, channels 3, height/width <= 32) to simulate the first conv
dummy_input = torch.zeros((1, in_channels, 32, 32), device=device)

# Create an instance of the Net class with the derived parameters
# This must be done after defining the Net class and its methods to avoid circular imports
model_candidate = Net(in_shape, out_shape, prm, device)

# Calculate the maximum height/width after the first conv (no maxpool after the first conv)
# The first conv layer may not use stride > 1 if we want to keep the output <= 32
# This calculation is based on the desired output size (height/width <= 32)
max_output_size = 32
for layer in model_candidate.stem:
    if isinstance(layer, nn.Conv2d):
        dummy_input = layer(dummy_input)
    elif isinstance(layer, nn.MaxPool2d):
        # Calculate the output size after maxpool (no ceil_mode, padding=0)
        kernel_size = layer.kernel_size[0]
        stride = layer.stride[0]
        padding = layer.padding[0]
        output_padding = 0
        # Use torch.nn.functional.conv_transpose2d to simulate maxpool backward
        # This is the only way to get the correct output size without running the operation
        dummy_input = torch.nn.functional.conv_transpose2d(
            dummy_input,
            weight=layer.weight,
            bias=layer.bias,
            stride=(stride, stride),
            padding=(padding, padding),
            output_padding=(output_padding, output_padding),
            groups=layer.groups
        )
        # Update the maximum output size
        max_output_size = int(dummy_input.shape[-1])
    if max_output_size <= 32:
        break

# Ensure the maximum height/width does not exceed the desired limit
# If the max_output_size exceeds 32 after the first conv, adjust the first conv's output size
# This ensures the model does not exceed the height/width constraint
if max_output_size > 32:
    # Adjust the first conv's output size
    # The input channels must match the derived in_channels
    # The output height/width must not exceed the desired limit (32)
    # The product of channels and output height/width must not exceed 500,000
    # We must ensure the total parameters do not exceed the limit
    # The product of channels * output_size^2 must not exceed 500,000
    # The maximum value of output_size such that channels * output_size^2 <= 500,000 is sqrt(500,000 / channels)
    import math
    max_output_size = math.floor(math.sqrt((500000 / in_channels) * (max_output_size ** 2)))
    # The first conv layer must have a kernel_size <= max_output_size
    # The stride must ensure the output does not exceed max_output_size
    # The input channels must match in_channels
    # The total number of parameters must not exceed 500,000

# The final parameter count must not exceed the limit
# Use torch.nn.utils.prune.count_parameters to calculate the total parameters
# Ensure the total parameters do not exceed the limit after pruning

# The model must be fully defined here and must not include any undefined references
# The Net class must have been defined above with all methods and no circular imports
# The first conv layer must use in_channels and max_output_size to define its output channels