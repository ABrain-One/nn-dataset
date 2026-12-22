import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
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

# Auto-generated design constraints:
# Param limit: 500000 (includes all layers)
# Resource budget: edge-friendly
# Required to use standard layers only (no pretrained weights)
# Hyperparameters to experiment in the design: {'lr', 'momentum'}
# Suggested shapes for the first layer (derived from in_shape): in_channels=3

# Analyze the input shape to determine the first layer's input channels
in_channels = 3

# Generate a dummy input to estimate the output spatial dimensions
with torch.no_grad():
    dummy_input = torch.zeros(1, in_channels, 32, 32)
    output_spatial_dim = (dummy_input.size()[1] * dummy_input.size()[2] * dummy_input.size()[3])

# Calculate the theoretical number of output features after the first layer
first_layer_output_features = (32 * 32 * in_channels) // 2

# Estimate the output features after the first layer
estimated_output_features = (first_layer_output_features * output_spatial_dim) // 10000

# Derive the maximum number of features after the first layer
max_output_features = min(estimated_output_features, 64)

# Design constraints based on the estimated output features
constraints = {
    'weight_multiplier': 1.0,
    'channels_multiplier': 1.0,
    'kernel_size_multiplier': 1.0,
    'num_blocks': 2,
    'block_multiplier': 1.0,
    'pool_every_layers': 1,
    'global_pool': False,
    'group_size': 1,
    'layer_multiplier': 1.0,
    'first_layer_features': max_output_features,
    'use_batchnorm': True,
    'use_se': False,
    'se_ratio': 0.25,
    'skip_connections': False,
    'use_residual_connections': False
}

# Generate the final layer count based on the constraints
final_layer_count = (max_output_features * constraints['num_blocks'] * constraints['layer_multiplier'])

# Estimate the total parameters
estimated_params = first_layer_output_features * 2 + final_layer_count * 2

# Adjust the first layer's output channels based on the parameter limit
first_layer_output_channels = min(max_output_features, (500000 - estimated_params) // (2 * output_spatial_dim))

# Create the final layer count based on the adjusted first layer's output channels
final_layer_count = (first_layer_output_channels * constraints['num_blocks'] * constraints['layer_multiplier'])

# Adjust the first layer's output channels again to fit within the parameter limit
first_layer_output_channels = min(max_output_features, (500000 - final_layer_count * 2) // (2 * output_spatial_dim))

# Calculate the maximum kernel size based on the adjusted first layer's output channels
max_kernel_size = min(32 // first_layer_output_channels, 7)

# Adjust the first layer's kernel size and output channels to fit within the parameter limit
first_layer_output_channels = min(max_output_features, (500000 - final_layer_count * 2) // (2 * output_spatial_dim))
first_layer_kernel_size = min(max_kernel_size, 3)

# Derive the final layer count based on the adjusted first layer's output channels and kernel size
final_layer_count = (first_layer_output_channels * constraints['num_blocks'] * constraints['layer_multiplier'])

# Adjust the final layer count to fit within the parameter limit
final_layer_count = min(final_layer_count, (500000 - first_layer_output_channels * 2 * output_spatial_dim) // 2)

# Adjust the first layer's output channels and kernel size again to fit within the parameter limit
first_layer_output_channels = min(max_output_features, (500000 - final_layer_count * 2) // (2 * output_spatial_dim))
first_layer_kernel_size = min(max_kernel_size, 3)

# Derive the final layer count based on the adjusted first layer's output channels and kernel size
final_layer_count = (first_layer_output_channels * constraints['num_blocks'] * constraints['layer_multiplier'])

# Adjust the final layer count to fit within the parameter limit
final_layer_count = min(final_layer_count, (500000 - first_layer_output_channels * 2 * output_spatial_dim) // 2)

# Adjust the first layer's output channels and kernel size one more time to fit within the parameter limit
first_layer_output_channels = min(max_output_features, (500000 - final_layer_count * 2) // (2 * output_spatial_dim))
first_layer_kernel_size = min(max_kernel_size, 3)