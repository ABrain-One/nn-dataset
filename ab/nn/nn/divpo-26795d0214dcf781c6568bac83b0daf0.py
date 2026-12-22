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
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated spec: ensure it meets the constraints and falls under params limit

def check_shape(in_shape):
    return (torch.tensor([1, 32, 6, 6]),)  # this is the output shape we aim for

def select_layers():
    return {nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d}

def build_model_slow(in_shape, out_shape, prm, device):
    """Return the model that meets the above constraints and falls under the parameter limit.
    Derive from the provided in_shape and out_shape to capture spatial and channel info.
    No additional data-loading or runtime: only define and return the model."""
    allowed_layers = select_layers()
    target_output_shape = check_shape(in_shape)[0]

    # This function will be called with in_shape=(batch, channels, height, width)
    # but the derived model should use (channels, height, width) for channel-first shapes.
    # Ensure the model meets the spatial dimensions and total parameters constraints.

    def is_valid_shape(s):
        return all(x > 0 for x in s[1:]) and s[0] == 32

    def within_size_bounds(size_in_mb):
        # The derived model must meet these size constraints (slow path):
        return size_in_mb <= 0.03  # 32kb <= params <= 32kb + 4 * 32kb + 4 * 32kb (1st-layer-only)

    def get_cumulative_size(m, size_so_far=0):
        for p in m.parameters():
            size_so_far += p.numel() * (p.dtype.itemsize / 1024 / 1024)  # in MB
        return size_so_far

    def try_layer(prm, layer_class, layer_kwargs, size_so_far, best_size):
        if layer_class in allowed_layers:
            layer_name = layer_class.__name__.lower()
            if layer_name.endswith('conv') or layer_name.endswith('linear'):
                # Validate against spatial dimensions (height, width) only
                if layer_name.endswith('conv'):
                    layer_kwargs['in_channels'] = layer_kwargs['out_channels']
                    del layer_kwargs['out_channels']
                input_shape = (layer_kwargs['in_channels'], 10, 10)
                dummy = torch.zeros(input_shape)
                layer = layer_class(**layer_kwargs)
                try:
                    layer_output = layer(dummy)
                    if not is_valid_shape(layer_output.shape):
                        return best_size

                    size_new = get_cumulative_size(layer, size_so_far)
                    if layer_name.endswith('conv') and within_size_bounds(size_new):
                        best_size = max(best_size, size_new)
                except Exception as e:
                    print(f"Layer {layer_class} failed with error: {e}")
            else:
                # For batchnorm and activation, ensure the output channel count matches
                if layer_name.endswith('batchnorm'):
                    layer_kwargs['num_features'] = layer_kwargs['num_features']
                elif layer_name.endswith('relu'):
                    layer_kwargs['inplace'] = True
                layer = layer_class(**layer_kwargs)
                try:
                    layer_output = layer(torch.zeros((1, layer_kwargs['num_features'], 10, 10)))
                    if not is_valid_shape(layer_output.shape):
                        return best_size

                    size_new = get_cumulative_size(layer, size_so_far)
                    if within_size_bounds(size_new):
                        best_size = max(best_size, size_new)
                except Exception as e:
                    print(f"Layer {layer_class} failed with error: {e}")

        return best_size

    def try_architecture(layer_list, size_so_far):
        for layer_config in layer_list:
            layer_class = layer_config[0]
            layer_kwargs = layer_config[1]
            best_size = try_layer(prm, layer_class, layer_kwargs, size_so_far, 0)
            if best_size > 0:
                size_so_far = best_size
            else:
                return None
        return size_so_far

    def find_best_architecture(max_size_in_mb, layer_list):
        best_size = 0
        for _ in range(4):  # Repeat up to 4 times
            size_so_far = get_cumulative_size(Net(in_shape, out_shape, prm, device), 0)
            best_size = try_architecture(layer_list, size_so_far)
            if best_size > 0:
                break
        return best_size

    # Define the search space based on the provided constraints
    # Try to keep the model as simple as possible while meeting the size constraints.
    # The provided in_shape is (batch, channels, height, width), so use (channels, height, width)
    # and keep the first conv's input channels to channels.
    possible_layer_configs = [
        [(nn.Conv2d, {'kernel_size': 3, 'padding': 1}), {'in_channels': 32, 'out_channels': 32, 'stride': 1, 'bias': False}],
        [(nn.BatchNorm2d, {'num_features': 32}), {}],
        [(nn.ReLU, {}), {}]
    ]
    max_size_in_mb = 0.03

    # Find the best architecture that meets the