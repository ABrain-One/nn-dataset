import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_block(32, 64, 2, True)
        self.block2 = self._make_block(64, 128, 2, True)
        self.block3 = self._make_block(128, 256, 2, True)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_block(self, in_channels, out_channels, blocks, downsample):
        layers = []
        for i in range(blocks):
            stride = 2 if i == 0 and downsample else 1
            layers += [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            ]
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

# This is the first layer for the edge-friendly model, which should be optimized for parameters <= 500000.
def edge_friendly_first_layer(in_channels, out_channels, kernel_size, stride, padding):
    # This function should return a single convolutional layer with the specified parameters.
    # The goal is to create an edge-friendly layer that minimizes latency.
    # For example, using groups, depthwise convolutions, or separable convolutions can make the layer more efficient.
    # The resulting layer should have parameters <= 500000.
    # Do not forget to use nn.Sequential to wrap your layer(s) and include any batch normalization layers.

    # Example: a depthwise separable convolution with 1x1 pointwise convolution
    # This is a placeholder; you should replace it with your own design.
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        nn.ReLU(inplace=True)
    )

def check_size(*args):
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))
    total_params = sum(p.numel() for p in net.parameters())
    assert total_params <= 500000, "Total parameters exceed the limit."
    x = torch.randn(32, 3, 32, 32)
    y = net(x)
    assert y.shape[1] == 10, "Output shape is incorrect."

def train_setup(net, prm):
    net.train_setup(prm)

def learn(net, train_data):
    net.learn(train_data)

def select_layers(layer_indices):
    # You can implement this function if you want to experiment with different layers.
    # For example, you might want to use depthwise separable convolutions or other efficient layer types.
    # This function should return a list of layers to include in the model based on the given indices.
    # The resulting list should be used in the Net class's _make_block method.
    return []  # Placeholder; replace with your implementation

def supported_hyperparameters():
    return {'lr', 'momentum'}

def design_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            num_classes = int(out_shape[0])
            in_channels = in_shape[1]
            self.stem = nn.Sequential(
                edge_friendly_first_layer(in_channels, 32, 3, 1, 1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
            self.block1 = self._make_block(32, 64, 2, True)
            self.block2 = self._make_block(64, 128, 2, True)
            self.block3 = self._make_block(128, 256, 2, True)
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
            self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        def _make_block(self, in_channels, out_channels, blocks, downsample):
            layers = []
            for i in range(blocks):
                stride = 2 if i == 0 and downsample else 1
                layers += [
                    nn.Sequential(
                        edge_friendly_first_layer(in_channels, out_channels, 3, stride, 1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                ]
                in_channels = out_channels
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.stem(x)
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            x = self.avgpool(x)
            x = x.flatten(1)
            return self.classifier(x)

    self = Net(in_shape, out_shape, prm, device)
    self.check_size = check_size
    self.train_setup = train_setup
    self.learn = learn
    self.supported_hyperparameters = supported_hyperparameters
    return self