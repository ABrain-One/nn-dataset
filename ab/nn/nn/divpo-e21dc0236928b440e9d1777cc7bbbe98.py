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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_seq_len(model, seq_len):
    # Check if the sequence length of the model does not exceed the given seq_len
    return all(getattr(model, f'layer{i}').in_features <= seq_len for i in range(1, 4))

def closest_node(node_list, target):
    return min(node_list, key=lambda x: abs(x - target))

def get_best_depth(start_node, end_node, depth_range):
    depths = []
    for depth in depth_range:
        depth_list = [start_node + i for i in range(depth * 2 + 1)]
        closest = closest_node(depth_list, end_node)
        depths.append((depth, closest))
    return min(depths, key=lambda x: abs(x[1] - end_node))[0]

def get_closest_size(size_list, target):
    return min(size_list, key=lambda x: abs(x - target))

def compute_out_features(in_features, depth, growth_rate):
    return in_features + depth * growth_rate

def compute_in_out_features(in_features, depth, growth_rate, prm):
    # Calculate the maximum depth based on the number of layers
    max_depth = prm.get('max_depth', 16)
    max_depth = min(max_depth, depth)

    # Calculate the target out_features based on the number of layers
    target_out_features = prm.get('target_out_features', 192)
    target_out_features = min(target_out_features, in_features + max_depth * growth_rate)

    # Calculate the closest out_features to the target
    out_features_candidates = [
        in_features + i * growth_rate
        for i in range(1, max_depth + 1)
        if in_features + i * growth_rate <= target_out_features
    ]
    closest_out_features = get_closest_size(out_features_candidates, target_out_features)

    # Calculate the best depth based on the closest out_features
    best_depth = get_best_depth(in_features, closest_out_features, range(1, max_depth + 1))

    # Calculate the final in_features and out_features
    final_in_features = in_features + best_depth * growth_rate
    final_out_features = in_features + best_depth * growth_rate

    return final_in_features, final_out_features

def compute_out_channels(in_channels, depth, growth_rate):
    return in_channels + depth * growth_rate

def compute_in_out_channels(in_channels, depth, growth_rate, prm):
    # Calculate the maximum depth based on the number of layers
    max_depth = prm.get('max_depth', 16)
    max_depth = min(max_depth, depth)

    # Calculate the target out_channels based on the number of layers
    target_out_channels = prm.get('target_out_channels', 32)
    target_out_channels = min(target_out_channels, in_channels + max_depth * growth_rate)

    # Calculate the closest out_channels to the target
    out_channels_candidates = [
        in_channels + i * growth_rate
        for i in range(1, max_depth + 1)
        if in_channels + i * growth_rate <= target_out_channels
    ]
    closest_out_channels = get_closest_size(out_channels_candidates, target_out_channels)

    # Calculate the best depth based on the closest out_channels
    best_depth = get_best_depth(in_channels, closest_out_channels, range(1, max_depth + 1))

    # Calculate the final in_channels and out_channels
    final_in_channels = in_channels + best_depth * growth_rate
    final_out_channels = in_channels + best_depth * growth_rate

    return final_in_channels, final_out_channels

def compute_out_filters(in_filters, depth, growth_rate):
    return in_filters + depth * growth_rate

def compute_in_out_filters(in_filters, depth, growth_rate, prm):
    # Calculate the maximum depth based on the number of layers
    max_depth = prm.get('max_depth', 16)
    max_depth = min(max_depth, depth)

    # Calculate the target out_filters based on the number of layers
    target_