import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — derive from in_shape
        self.num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def build_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_shape_after_forward(in_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = build_model(in_shape, out_shape=(10,), prm=prm)
    x = torch.randn(*in_shape)
    try:
        output = model(x)
        assert output.shape[1] == 10, 'Output should have 10 classes'
        return True
    except Exception as e:
        print(f'Shape check failed: {e}')
        return False

# Generate a random 4D shape (batch-first) that represents an image with valid dimensions
out_shape = (10,)  # Target output shape for classification
in_shape = (3, 32, 32)  # channels-first (C, H, W)

# Check if the model can run a forward pass with the given input shape
in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
if in_channels != 3:
    print(f'Invalid input channels: {in_channels}. Expected 3 for CIFAR-10 images.')
else:
    print('Input shape is valid for CIFAR-10 images.')

# Run the check_shape_after_forward function
result = check_shape_after_forward(in_shape)
print(f'check_shape_after_forward passed: {result}')

# Define the final model with the determined input channels
try:
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = build_model((3, 32, 32), out_shape, prm)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, 'Total parameters exceed the limit.'
    print(f'Total Parameters: {total_params}')
except AssertionError as e:
    print(f'Build failed due to parameter count exceeding the limit: {e}')
except Exception as e:
    print(f'An unexpected error occurred: {e}')