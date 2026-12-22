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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def get_input_shape(dataset):
    # Use the first element of dataset to infer the input shape
    # For CIFAR-10, this should be (3, 32, 32) channels-first (C, H, W)
    # Always return it as (batch, channels, height, width) even for single-sample inference
    return (1, 3, 32, 32)

def learn(net, train_data):
    net.learn(train_data)

def run_single(prm):
    # Define an arbitrary constant input shape (simulate a real one from CIFAR-10)
    in_shape = (1, 3, 32, 32)
    out_shape = (10,)
    device = torch.device('cpu')

    # Create an instance of Net with the given hyperparameters
    net = Net(in_shape, out_shape, prm, device)

    # Assign a random weight to ensure forward pass is triggered
    net.classifier.weight.data.copy_(torch.randn(net.classifier.weight.shape))

    # Count parameters and log (this will be the actual count since we defined net.layer1 and net.layer2)
    param_count = count_params(net)
    print(f"Total params: {param_count}")

    # If params are over the limit, clean up and return an empty module
    if param_count > 500000:
        return nn.Module()

    # Generate a dummy dataset to ensure net.train_setup() and net.learn() run correctly
    dummy_dataset = torch.utils.data.TensorDataset(torch.randn(10, in_shape[1], in_shape[2], in_shape[3]), torch.zeros(10, dtype=torch.long))
    train_data, _ = torch.utils.data.random_split(dummy_dataset, [1, 0])
    train_data = torch.utils.data.DataLoader(train_data, batch_size=10, shuffle=False)

    # Get a proper input_shape from CIFAR-10 (for real inference)
    real_in_shape = get_input_shape(torchvision.datasets.CIFAR10(root='.', train=False, download=True))

    # Prepare for training setup and run it
    net, device = train_setup(net, prm)

    # Run the learn() function to ensure the optimizer and loss function are set up
    learn(net, train_data)

    # Get the final, correct input_shape and return net
    return net

# Required export to define the final layer dimensions
in_channels = 3
out_channels = 32
input_shape = (in_channels, 32, 32)
out_shape = (out_channels, 32, 32)