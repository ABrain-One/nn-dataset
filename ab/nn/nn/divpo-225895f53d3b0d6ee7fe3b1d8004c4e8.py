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

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Hyperparameters used in training
lr = 0.01
momentum = 0.9
weight_decay = 0.0005

# Dummy in_shape and out_shape for shape computation
in_shape = [3, 32, 32]
out_shape = [10]

# Generate a small dummy dataset to estimate the model size
dummy_dataset = torch.randn(1, *in_shape)
input_size = tuple(dummy_dataset.shape[1:])

# Calculate the total number of parameters
def compute_model_size(model):
    return sum(p.numel() for p in model.parameters())

# Target size constraint (params <= 500000)
target_size = 500000

# Estimate initial model size based on the dummy dataset input size
initial_size = compute_model_size(Net(in_shape, out_shape, {'lr': lr, 'momentum': momentum}, torch.device('cpu')))

# Adjust the input size to fit within the size constraint
# This loop will adapt the input size to meet the size constraint by reducing the channel count or spatial dimensions
# The loop will exit once the model size is below or at the target size
while compute_model_size(Net(in_shape, out_shape, {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay}, torch.device('cpu'))) > target_size:
    # Reduce the channel count or spatial dimensions
    in_channels = in_shape[1]
    height, width = input_size[1:]
    while in_channels * height * width > target_size:
        in_channels //= 2
        height //= 2
        width //= 2
        if height < 8 or width < 8:  # Ensure the spatial size is at least 8x8
            break
    # Update the in_shape to reflect the changes
    in_shape = [in_channels, height, width]

# Final model size estimation with the adjusted input size
final_model_size = compute_model_size(Net(in_shape, out_shape, {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay}, torch.device('cpu')))

# Output the final architecture design
print("Final Model Architecture:")
net = Net(in_shape, out_shape, {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay}, torch.device('cpu'))
print(net)

# Ensure the final model size is not over the limit
assert final_model_size <= target_size, "The model size exceeds the target size constraint."