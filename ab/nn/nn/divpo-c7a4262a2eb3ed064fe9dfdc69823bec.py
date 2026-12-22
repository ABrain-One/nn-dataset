import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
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

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated size and parameter check
def check_size_and_params(model, in_shape, max_params):
    dummy_input = torch.randn(*in_shape)
    model_size = sum(p.numel() for p in model.parameters())
    if model_size > max_params:
        return False, None  # Exceeds parameter limit

    # Calculate the output feature size after the first convolution
    with torch.no_grad():
        out_shape = model(dummy_input).shape
    flat_out_size = out_shape[1] * out_shape[2] * out_shape[3]

    # Calculate the theoretical MACs (multiply-accumulate operations)
    # This is an estimate and does not account for all optimizations
    theoretical_macs = in_shape[1] * in_shape[2] * in_shape[3] * flat_out_size

    # Check if the theoretical MACs exceed the latency budget
    # The budget is quite tight, so we allow only a small fraction of the theoretical maximum
    latency_budget = theoretical_macs * 0.00001  # 0.01% of the theoretical maximum

    return True, latency_budget

def trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def ensure_minimum_params(model, min_params):
    current_params = trainable_parameters(model)
    if current_params < min_params:
        for param in model.parameters():
            param.data.zero_()
        return True
    return False

# Entry point for model generation
def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    max_params = 500000
    min_params = max_params * 0.5  # Ensure at least half of the limit
    num_attempts = 0
    best_model = None
    best_latency = float('inf')

    while best_model is None or best_latency > prm['latency_bound']:
        num_attempts += 1
        if num_attempts > 5:
            raise RuntimeError("Failed to find a model within the latency budget after multiple attempts.")

        model = Net(in_shape, out_shape, prm, device)
        if not ensure_minimum_params(model, min_params):
            continue

        latency_bound = prm['latency_bound']
        success, new_latency_bound = check_size_and_params(model, in_shape, max_params)
        if not success:
            continue

        if new_latency_bound is not None and new_latency_bound < latency_bound:
            latency_bound = new_latency_bound

        if best_model is None or trainable_parameters(model) < trainable_parameters(best_model):
            best_model = model
            best_latency = latency_bound

    return best_model

# The following code is for debugging and is not part of the model generation process
if __name__ == '__main__':
    in_shape = (3, 32, 32)  # (batch, channels, height, width) for CIFAR-10
    out_shape = (10,)  # (num_classes,) for CIFAR-10
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'dropout': 0.3,
        'num_epochs': 10,
        'batch_size': 64,
        'in_channels': in_shape[1],
        'image_size': in_shape[2],
        'num_classes': out_shape[0],
        'latency_bound': 0.0000001  # 1e-7 seconds
    }
    model = generate_model(in_shape, out_shape, prm)
    print(model)
    print("Total Parameters: ", trainable_parameters(model))