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
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device, nn.CrossEntropyLoss()

def get_input_shape(dataset):
    # Use dataset[0][0] for (C, H, W) channels-first
    return dataset[0][0].shape

def design_model(in_shape, out_shape, prm):
    # Derive the expected input channels from the first dataset sample
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    device = torch.device('cpu')
    base_channels = [16, 32, 64, 128]  # recommended channel sizes for the first conv

    # Select a starting number of channels based on the input channels
    for channels in base_channels:
        if channels <= in_channels:
            start_channels = channels
            break
    else:
        start_channels = in_channels

    # Calculate the total number of parameters to ensure it's within the limit
    target_params = 500000
    for channels in base_channels:
        if start_channels + channels * 6 * 6 * 3 <= target_params:
            start_channels = channels
        else:
            break

    # Design the model with the selected number of channels
    model = Net(in_shape, out_shape, prm, device)
    total_params = count_parameters(model)

    # Adjust the first conv's channels if the total params exceed the limit
    if total_params > target_params:
        channels_diff = total_params - target_params
        for _ in range(3):
            for layers in model.children():
                for layer in layers.children():
                    if isinstance(layer, nn.Conv2d):
                        # Reduce the channels of the first conv layer
                        layer.out_channels -= channels_diff // 2
                        total_params = count_parameters(model)
                        if total_params <= target_params:
                            return model
                        # If the reduction is not enough, try again with a larger reduction
                        layer.out_channels = max(layer.out_channels, start_channels)

    return model

# Generate a dummy CIFAR-10 dataset for input shape
dummy_dataset = [(torch.randn(3, 32, 32), torch.zeros(1, dtype=torch.long, requires_grad=False))]

# Generate the final model
in_shape = (3, 32, 32)  # channels-first (C, H, W)
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9}
model = design_model(in_shape, out_shape, prm)