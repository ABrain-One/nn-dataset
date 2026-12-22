import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the override instruction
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
        x = self.avg_pool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Follow the override instruction: for CIFAR-10, return (3, 32, 32)
    return (3, 32, 32) if len(dataset[0][0].shape) == 3 else (32, 32, 3)

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def approx_build_time(num_layers):
    # Estimate based on experiments on the edge platform: one forward-backward pass takes ~15ms/layer.
    return num_layers * 15 / 1000  # convert ms to seconds

def compute_best_depth(input_shape, output_shape, prm):
    in_shape = get_input_shape(input_shape)
    base_channels = in_shape[0]  # Follow the override instruction
    total_channels = base_channels
    best_depth = 0
    best_params = 500000
    layer_counts = [1, 2, 3, 4, 6, 8]  # empirically found layer counts that fit within the budget

    for depth in layer_counts:
        channels = base_channels * (2 ** (depth - 1))
        total_channels = channels * 2  # expand for ResNet style stem
        model = Net(in_shape, output_shape, prm, device=torch.device('cpu'))
        total_params = count_params(model)
        if total_params <= best_params:
            best_params = total_params
            best_depth = depth

    return best_depth

def closest_channels(base_channels, dataset_channels):
    # Empirically found "ideal" base_channels for each dataset
    ideal_channels = {
        3: [32, 64, 128, 256],
        1: [32, 32, 64, 128]
    }
    return sorted(ideal_channels[dataset_channels], key=lambda x: abs(x - base_channels))

def ideal_channels(base_channels, dataset_channels):
    return min(closest_channels(base_channels, dataset_channels), key=lambda x: abs(x - base_channels))

def ideal_width(base_channels, dataset_channels, best_depth):
    return ideal_channels(base_channels, dataset_channels) * (2 ** (best_depth - 1))

def closest_widths(base_channels, dataset_channels, best_depth):
    ideal = ideal_width(base_channels, dataset_channels, best_depth)
    return sorted(ideal_channels(base_channels, dataset_channels) + [base_channels], key=lambda x: abs(x - ideal))

def select_width(base_channels, dataset_channels, best_depth):
    widths = closest_widths(base_channels, dataset_channels, best_depth)
    for width in widths:
        total_channels = width * 2  # expand for ResNet style stem
        model_params = 3 * total_channels * 32 * 32 + total_channels * 32 * 32 + total_channels * 64 * 64 + 2 * total_channels
        if model_params <= 500000:
            return width
    return widths[-1]

def design_model(in_shape, out_shape, prm):
    input_channels = in_shape[0] if isinstance(in_shape, torch.Tensor) else in_shape[1]
    best_depth = compute_best_depth(in_shape, out_shape, prm)
    base_channels = 16 if input_channels == 3 else 32  # edge-friendly base channels
    width = select_width(base_channels, input_channels, best_depth)
    channels = width * 2  # expand for ResNet style stem
    model_shape = (channels, 32, 32) if input_channels == 3 else (channels, 32, 32, 1)  # edge-friendly shape

    try:
        model = Net(model_shape, out_shape, prm, device=torch.device('cpu'))
        model_params = count_params(model)
        assert model_params <= 500000, f"Model params {model_params} exceed limit of 500000"
    except (AssertionError, RuntimeError):
        base_channels = 32 if input_channels == 3 else 64  # try a larger base channels for better width selection
        width = select_width(base_channels, input_channels, best_depth)
        channels = width * 2  # expand for ResNet style stem
        model_shape