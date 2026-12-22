import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.build_layer(32, 32, stride=1, num_blocks=2)
        self.layer2 = self.build_layer(32, 64, stride=2, num_blocks=2)
        self.layer3 = self.build_layer(64, 128, stride=2, num_blocks=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def build_layer(self, in_channels, out_channels, stride, num_blocks):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(num_blocks - 1):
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, prm, train_data, val_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    for epoch in range(1, 101):
        model.learn(train_data)
        with torch.no_grad():
            correct, total = 0, 0
            for inputs, labels in val_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            print(f'Epoch {epoch}, Accuracy: {correct / total:.4f}')
    return model

def generate_unique_name():
    return 'edge_cifar10_fast_2023'

def run(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    name = generate_unique_name()
    prm['model_name'] = name
    model = train_validate_model(model, prm, train_data, val_data)
    return model_to_script(model), name, model.count_params()

# Dummy datasets for type check; actual data loading is not required.
train_data = torch.utils.data.DataLoader([[torch.zeros(3, 32, 32), torch.tensor([0])]], batch_size=32, shuffle=True)
val_data = torch.utils.data.DataLoader([[torch.zeros(3, 32, 32), torch.tensor([0])]], batch_size=32)

def model_to_script(model):
    # This function should return a scripted version of the model.
    # For example, using torch.jit.script(model) would script the model.
    # You do not need to implement the full tracing logic here.
    return torch.jit.script(model)

# Entry point: design and return the final model
in_shape = (3, 32, 32)  # channels-first (C, H, W) format expected
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9}  # include any fixed hyperparameters your model will use

try:
    result = run(in_shape, out_shape, prm)
    if isinstance(result, tuple) and len(result) == 3 and all(isinstance(item, torch.Tensor) for item in result):
        script_model, model_name, param_count = result
        assert param_count <= 500000
    else:
        raise ValueError("run() must return a tuple of (scripted_model, model_name, param_count).")
except RuntimeError as e:
    print(f"RuntimeError encountered: {e}")
    result = None