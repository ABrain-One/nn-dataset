import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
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
            weight_decay=0.0001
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_trace_support(model, inputs):
    return torch.jit.trace(model, inputs).graph

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, train_data, prm):
    model.learn(train_data)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    assert check_trace_support(model, torch.rand(*in_shape))
    return train_setup(model, prm)

def count_params(model):
    return model[0].count_params()

def analyze_module(m):
    # Flatten sequential modules and keep track of the current module index
    flatten_modules = []
    current_index = 0

    def flatten(module, current_index):
        flatten_modules.append(module)
        for child in module.children():
            current_index = flatten(child, current_index)
        return current_index + 1

    flatten(m, current_index)

    # Generate the output names
    output_names = ['layer_' + str(i) for i in range(len(flatten_modules))]

    # Generate the input and output feature maps
    input_feature_map = torch.randn(1, m.in_channels, 32, 32)
    output_feature_map = input_feature_map.clone()

    # Create a dictionary to hold the intermediate layers
    layers = {}

    # Forward pass through the network
    for i, layer in enumerate(flatten_modules):
        output_feature_map = layer(output_feature_map)
        layers['layer_' + str(i + 1)] = output_feature_map

    # Initialize the layer count
    layer_count = len(flatten_modules)

    return layer_count, layers, output_names

def get_layer_output_info(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the output feature maps
    output_feature_maps = list(layers.values())

    # Get the output channel counts
    output_channel_counts = [feat_map.shape[1] for feat_map in output_feature_maps]

    # Generate the output shape
    output_shape = [(output_channel_counts[i], 32, 32) for i in range(layer_count)]

    return output_shape

def get_layer_channel_info(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the output channel counts
    output_channel_counts = [feat_map.shape[1] for feat_map in layers.values()]

    # Generate the channel shape
    channel_shape = [(output_channel_counts[i],) for i in range(layer_count)]

    return channel_shape

def get_layer_output_size(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the output feature maps
    output_feature_maps = list(layers.values())

    # Get the output sizes
    output_sizes = [feat_map.shape[1:] for feat_map in output_feature_maps]

    return output_sizes

def get_layer_input_size(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the output feature maps
    output_feature_maps = list(layers.values())

    # Get the input sizes
    input_sizes = [feat_map.shape[2:] for feat_map in output_feature_maps]

    return input_sizes

def get_layer_input_channel_info(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the input channel counts
    input_channel_counts = [feat_map.shape[1] for feat_map in layers.values()]

    # Generate the channel shape
    channel_shape = [(input_channel_counts[i],) for i in range(layer_count)]

    return channel_shape

def get_layer_input_size_info(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the input sizes
    input_sizes = [feat_map.shape[2:] for feat_map in layers.values()]

    # Generate the input size shape
    input_size_shape = [(input_sizes[i][0], input_sizes[i][1]) for i in range(layer_count)]

    return input_size_shape

def get_layer_output_names(m):
    layer_count, layers, output_names = analyze_module(m)

    return output_names

def get_layer_output_channels(m):
    layer_count, layers, output_names = analyze_module(m)

    # Get the output channel counts
    output_channel_counts = [feat_map.shape[1] for feat_map in layers.values()]