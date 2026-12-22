import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a dummy in_shape for the sake of the check - this is not used in the model.
# In the evaluation context, this would be a real input shape like (3, 32, 32) or (batch, 3, 32, 32).
in_shape = [3, 32, 32]
out_shape = [(10,)]

# The value of prm will be supplied when the model is instantiated.
prm = {'lr': 0.01, 'momentum': 0.9}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_model_volume(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_params(model_weights):
    model = Net(in_shape, out_shape, prm, device)
    model.load_state_dict(model_weights)
    return get_model_volume(model)

def train_setup(model_weights, prm):
    model = Net(in_shape, out_shape, prm, device)
    model.load_state_dict(model_weights)
    model.train_setup(prm)
    return model

def learn(model, train_data):
    model.learn(train_data)
    return model.state_dict()

def get_model(in_shape, out_shape, prm):
    model_weights = torch.zeros(1)  # placeholder; actual weights will be provided
    model_volume = count_params(model_weights)
    try:
        model_ideal_volume = sum(int(v) for v in out_shape[0]) + 3 * 32 * 32 + 32 * 32 * 3 + 32 + 2 * (32 + 32 * 32 * 3) + 6 * 6 * 128 + 128 * 6 * 6
        prm['dropout'] = 0.5 if model_volume > 250000 else 0.0  # edge-friendly tuning
        prm['weight_decay'] = 0.0005 if model_volume > 300000 else 0.0  # edge-friendly tuning
    except ValueError:  # out_shape is not yet initialized
        pass

    return train_setup(model_weights, prm)

def evaluate(model, val_data):
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total