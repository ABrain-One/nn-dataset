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
        x = torch.flatten(x, 1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Use this to generate a valid shape (C, H, W) for the model's input
    # For CIFAR-10, the returned shape should be (3, 32, 32)
    # Make sure it's channels-first (C, H, W) and use the correct channel count for the dataset
    return (3, 32, 32)

def construct_model(in_shape, out_shape, prm):
    # Since this is the edge-friendly model, optimize for latency:
    # Use depth-wise separable convolutions, batch norm fusion, and squeeze-excitation blocks if applicable.
    # The resulting model should not exceed 500,000 parameters and ideally fit within the latency budget.
    # The resulting model must operate within the edge-friendly latency constraints.
    # Design the model around the given input shape (channels-first) and use prm['momentum'] for the SGD momentum.
    # The model must be under 500,000 parameters and fall within the latency constraints.

    # Due to the edge-friendly constraint, the model design should be optimized for speed.
    # Use depthwise separable convolutions and fuse batch norm where possible.
    # Incorporate squeeze-excitation (SE) blocks for channel attention if they help meet latency goals.

    # Example SE block for reference (may not be used if it doesn't meet latency goals):
    class SEBlock(nn.Module):
        def __init__(self, in_channels, reduction=16):
            super(SEBlock, self).__init__()
            self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Sequential(
                nn.Linear(in_channels, in_channels // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(in_channels // reduction, in_channels, bias=False),
                nn.Sigmoid()
            )

        def forward(self, x):
            b, c, _, _ = x.size()
            y = self.avg_pool(x).view(b, c)
            y = self.fc(y).view(b, c, 1, 1)
            return x * y.expand_as(x)

    # Define the Net class below, using in_shape, out_shape, and prm to provide:
    # class Net(nn.Module):
    #     def __init__(self, in_shape, out_shape, prm, device):
    #         ...
    #     def forward(self, x):
    #         ...
    #     def train_setup(self, prm):
    #         ...
    #     def learn(self, train_data):
    #         ...

    # The resulting model should meet the complexity and latency requirements, with an emphasis on edge-friendly performance.
    # The design should be based on the given input shape and use prm['momentum'] for the SGD momentum.

    # Example for how to use the provided in_shape to generate a valid channels-first input shape:
    valid_in_shape = (in_shape[1], 32, 32) if in_shape[1] == 3 else (3, 32, 32)

    # Now generate the model using the Net class template below:
    assert isinstance(valid_in_shape, tuple) and len(valid_in_shape) == 3, "Invalid input shape"
    assert isinstance(out_shape, tuple) and len(out_shape) == 2, "Invalid output shape"

    try:
        with torch.no_grad():
            model = Net(
                in_shape=valid_in_shape,
                out_shape=out_shape,
                prm=prm,
                device=torch.device('cpu')
            )
            total_params = sum(p.numel() for p in model.parameters())
    except Exception as e:
        raise RuntimeError(f"Failed to construct the model: {e}")

    assert total_params <= 500000, "The model exceeds the parameter limit"
    return model