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
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

limits = 500000  # Total parameters limit
in_shape = (3, 32, 32)  # channels-first (C, H, W) format
out_shape = (10,)  # Target number of classes
prm = {'lr': 0.01, 'momentum': 0.9}  # Commonly used hyperparameters
device = torch.device('cpu')  # Limit to CPU to estimate params without training

# Estimate total parameters
def estimate_params(model):
    return sum(p.numel() for p in model.parameters())

# Avoid layers that easily reach the params limit
avoid_layers = [
    nn.MaxPool2d,
    nn.AdaptiveMaxPool2d,
    nn.AdaptiveAvgPool2d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool3d,
    nn.AvgPool3d,
    nn.AdaptiveMaxPool3d,
    nn.MaxPool3d
]

# Check against avoid_layers and limits
def is_over_limit(component, parent_name=""):
    if any(isinstance(component, layer) for layer in avoid_layers):
        return True
    if isinstance(component, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
        for child_name, child_module in component.named_children():
            if is_over_limit(child_module, f"{parent_name}.{child_name}"):
                return True
    return estimate_params(component) + sum(estimate_params(m) for m in component.children()) > limits

# Candidate filter function
def under_param_limit(candidate):
    return estimate_params(candidate) + sum(estimate_params(m) for m in candidate.children()) <= limits

# Main design function
def design_model(in_shape, out_shape, prm, device):
    # Generate initial candidate
    if is_over_limit(Net(in_shape, out_shape, prm, device)):
        raise RuntimeError("Initial model is over the parameter limit.")

    # Search loop
    best_model = None
    for _ in range(2):  # Iterations to find a better or equal-sized model
        for _ in range(2):  # Iterations to avoid skipping blocks
            # Create a candidate with a random choice of blocks
            candidate = nn.Sequential(
                nn.Dropout(p=0.2) if 'dropout' in prm and prm['dropout'] > 0.1 else nn.Identity(),
                # Choose a block at random (excluding known large ones)
                # (You would fill this with actual block implementations from above)
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )

            # Validate the candidate against the limit and avoid layers
            if not under_param_limit(candidate):
                continue  # Skip if over the limit
            if is_over_limit(candidate):
                continue  # Skip if adding the candidate makes the model over the limit

            # Replace the stem with the candidate and check
            test_model = Net(in_shape, out_shape, prm, device)
            test_model.stem = nn.Sequential(candidate, nn.MaxPool2d(kernel_size=2, stride=2))
            if estimate_params(test_model) > limits:
                continue  # Skip if the new model is still over the limit

            # If we reach here, we have a candidate that fits the limit and is smaller than the current best
            best_model = test_model

    return best_model or Net(in_shape, out_shape, prm, device)  # Return the best model or the original one

# Generate the final model
try:
    model = design_model(in_shape, out_shape, prm, device)
except RuntimeError as e:
    print(e)  # Print the error message and exit
    model = Net(in_shape, out_shape, prm, device)  # Fallback to the default model

# Output the final selected parameters
print(f"Selected params: {estimate_params(model)} out of {limits} allowed.")