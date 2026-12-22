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
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(blocks - 1):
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_archetype(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=torch.device('cpu'))

def check_archetype(archetype, in_shape, out_shape, prm):
    dummy_input = torch.randn(*in_shape)
    model = archetype(in_shape, out_shape, prm)
    model.eval()
    try:
        out = model(dummy_input)
        assert out.shape[0] == in_shape[0]
        assert out.shape[1] == out_shape[0]
    except (AssertionError, RuntimeError, NameError):
        return False
    return True

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    archetype = get_archetype(in_shape, out_shape, prm)
    model = Net(in_shape, out_shape, prm, device)
    archetype.to(device)
    archetype.eval()
    archetype.apply(lambda m: setattr(m, 'weight', archetype.weight.data.clone()) if hasattr(m, 'weight') else None)
    model.layer1[0][0].weight.data = archetype.layer1[0][0].weight.data.clone()
    model.layer2[0][0].weight.data = archetype.layer2[0][0].weight.data.clone()
    model.layer3[0][0].weight.data = archetype.layer3[0][0].weight.data.clone()
    model.classifier[1].weight.data = archetype.classifier[1].weight.data.clone()
    model.classifier[1].bias.data = archetype.classifier[1].bias.data.clone()
    return model

def check_model_validity(model):
    dummy_input = torch.randn(*model.in_shape)
    try:
        model(dummy_input)
        return True
    except Exception:
        return False

def train_setup(model, prm):
    model.to(device)
    model.criteria = (nn.CrossEntropyLoss().to(device),)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
    )
    return model

def train(model, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def learn(model, train_data):
    train_setup(model, prm)
    train(model, train_data)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_unique_name():
    return 'EdgeOptimizedCIFAR10Classifier'

def get_model_complexity_params(model):
    params = model.in_shape[0] * 3 * 32 * 32 + model.in_shape[0] * 32 * 32
    latency = 3.5  # Placeholder latency value
    return params, latency

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_model_complexity(model):
    return model.in_shape[0] * 3 * 32 * 32 + model.in_shape[0] * 32 * 32

def get_model_throughput(model):
    return model.in_shape[0] * 3 * 32 * 32 / 3.5  # Placeholder throughput calculation

def get_model_latency(model):
    return 3.5  # Placeholder latency value

def get_model_accuracy(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def get_model_training_time(model, train_loader, prm):
    model.train()
    epoch_size = len(train_loader)
    start_time = time.time()
    for epoch in range(epoch_size):
        for i, data in enumerate(train_loader):
            inputs, labels = data
            inputs