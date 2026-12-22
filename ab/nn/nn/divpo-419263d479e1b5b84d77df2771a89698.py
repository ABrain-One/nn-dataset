import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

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
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(model, prm):
    model.train_setup(prm)

def get_learning_rate(model):
    return model.learning_rate

def learn(model, train_data):
    model.learn(train_data)

def model_to_edge_compatible(model):
    # Replace BatchNorm with SyncBatchNorm (if PyTorch 1.5+), use ReLU6 for activation
    # If not 1.5+, use our custom EdgeReLU to keep under 15ms latency
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # Replace with SyncBatchNorm if possible
            if 'SyncBatchNorm' in dir(nn) and torch.__version__ >= '1.5.0':
                m = nn.SyncBatchNorm.convert_sync_batch_norm(m)
            # Otherwise, use our custom EdgeReLU
            else:
                m = EdgeReLU(m.num_features)
        elif isinstance(m, nn.ReLU):
            m = nn.ReLU6(inplace=True) if torch.__version__ >= '1.5.0' else EdgeReLU(m.inplace)
    return model

# Custom EdgeReLU to maintain latency under 15ms (for PyTorch < 1.5)
class EdgeReLU(nn.Module):
    def __init__(self, inplace=False):
        super(EdgeReLU, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return torch.clamp(x, min=0, max=6)

def analyze_module(module, input_size):
    # Use try-except to check for unsupported layer types
    try:
        with torch.no_grad():
            batch_size = 1
            dummy_input = torch.randn(batch_size, *input_size)
            # Check for unsupported layers
            unsupported_layers = ['ConvTranspose2d', 'MaxPool2d']
            for layer_name, layer_class in nn._v2.named_modules(module):
                if layer_name.endswith('features') and layer_class.__name__ in unsupported_layers:
                    raise ValueError(f"Unsupported layer type {layer_class.__name__} found in features.")
            # Check if output channels match expected output size
            module.eval()
            module(dummy_input)
            out_channels = module(dummy_input).shape[1]
            return out_channels == 32
    except Exception as e:
        print(f"Analysis error: {e}")
        return False

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = {**prm, 'dropout': 0.2}
    net = Net(in_shape, out_shape, prm, device)
    input_size = (3, 32, 32) if len(in_shape) == 3 else (1, 32, 32)
    net_output_channels = net._design_output_channels(input_size, prm)

    # Check if the model output channels match the expected 32
    if net_output_channels != 32:
        print(f"Design mismatch: model outputs {net_output_channels} channels, expected 32.")
        return None

    if analyze_module(net.features, input_size):
        return net

    # If analysis fails or unsupported layers are found, update the design
    prm['dropout'] = 0.3 if prm['dropout'] == 0.2 else 0.2
    net_output_channels = net._design_output_channels(input_size, prm)

    if net_output_channels == 32:
        return net

    # If output channels still do not match, print error and return None
    print("Failed to design a model with the specified output channels.")
    return None

def _design_output_channels(self, input_size, prm):
    channels = 32
    self._build_features(input_size, channels, prm)
    return self.features[-1].out_channels

def _build_features(self, input_size, out_channels, prm):
    in_channels = input_size[1] if len(input_size) == 3 else input_size[0]
    layers = []
    in_channels = in_channels
    layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
    layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    self.features = nn.Sequential(*layers)

    self