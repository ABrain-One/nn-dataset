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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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

# Hyperparameters that should be within the specified limit (500000 params)
max_params = 500000

# Define the maximum allowable parameter count based on the architecture
def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Define a helper function to calculate the number of parameters using the model's forward()
def calculate_parameters(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return get_parameter_count(model)

# Run the helper function to determine the maximum number of parameters
def find_max_params(in_shape, out_shape, prm):
    # Use the provided in_shape to calculate the maximum number of parameters
    max_params_allowed = max_params
    max_params_allowed -= calculate_parameters(in_shape, out_shape, prm)

    # Define a search space for the first conv layer's out_channels
    search_space = [32, 64, 128]
    for out_channels in search_space:
        # Define a new prm dictionary with the search value
        new_prm = {**prm, 'out_channels': out_channels}
        # Calculate the number of parameters for the current configuration
        params_with_current_config = calculate_parameters(in_shape, out_shape, new_prm)
        # Check if the current configuration exceeds the limit
        if params_with_current_config > max_params_allowed:
            # If it does, return the previous out_channels value
            return out_channels - 1
        # If it doesn't, continue with the next value

    # If the loop completes without finding a suitable configuration, return the last value
    return search_space[-1]

# Main execution block (must be present)
def main(in_shape, out_shape, prm):
    # Find the maximum number of parameters within the budget
    max_channels = find_max_params(in_shape, out_shape, prm)
    # Define the final prm dictionary with the maximum channels value
    prm['out_channels'] = max_channels
    # Create the model
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    # Return the model
    return model

# REQUIRED: Define a unique class name
class Net_1:
    def __init__(self, in_shape, out_shape, prm):
        self.net = main(in_shape, out_shape, prm)
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm

    def learn(self, train_data):
        self.net.learn(train_data)

    def train_setup(self, prm):
        self.net.train_setup(prm)

    def forward(self, x):
        return self.net(x)