import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derived from input
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

                               
#######################################################
# Calculate the total number of parameters
def compute_total_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    return total_params

# Target number of parameters
target_params = 500000

# Design a layer to ensure we hit the parameter count
input_channels = 3  # for CIFAR-10
for channels in [32, 32, 64, 64, 128]:
    layer_channels = channels
    # Calculate the number of output channels for the last conv layer
    last_channels = (layer_channels * 6 * 6 + 128 * 6 * 6) // 2
    # Create a dummy Net to calculate the total number of parameters
    dummy_model = Net(
        in_shape=(1, input_channels, 32, 32),  # dummy input shape
        out_shape=(10,),  # dummy output shape
        prm={},  # dummy hyperparameters
        device=torch.device('cpu')  # dummy device
    )
    dummy_model.layer3 = nn.Sequential(
        nn.Conv2d(layer_channels, layer_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(layer_channels),
        nn.ReLU(inplace=True)
    )
    dummy_model.avgpool = nn.AdaptiveAvgPool2d((6, 6))
    dummy_model.classifier = nn.Linear(last_channels, 10)
    total_params = compute_total_params(dummy_model)
    # Check if we've hit the target
    if total_params <= target_params:
        input_channels = layer_channels  # keep this layer's channels for the final model
    # Clean up to avoid OOM when creating the final model
    dummy_model = None

# Now create the final model with the determined input channels
in_shape = (3, 32, 32) if input_channels == 3 else (input_channels, 32, 32)
model = Net(
    in_shape=in_shape,
    out_shape=(10,),
    prm={'lr': 0.01, 'momentum': 0.9},  # base hyperparameters
    device=torch.device('cpu')
)

# Verify that the total parameters are within the limit
assert compute_total_params(model) <= target_params, "Total parameters exceeded the limit."