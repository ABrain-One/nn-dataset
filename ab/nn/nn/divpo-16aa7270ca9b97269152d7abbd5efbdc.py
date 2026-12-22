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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            self.optimizer.step()

    def summary(self):
        return str(self)

    def get_complexity(self, input_size):
        # Pre-built method to estimate MACs, use as-is
        return self._get_model_complexity_info(input_size)

    def _get_model_complexity_info(self, input_size):
        # Use torchinfo for accurate MACs estimation
        from torchinfo import summary
        device_ids = [0] if torch.cuda.is_available() else None
        try:
            summary(self, input_size=input_size, device=device_ids)
        except RuntimeError as e:
            print(f"Error estimating model complexity: {e}")
            return None

    def _count_parameters(self, only_trainable=False):
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_param_count(self):
        return self._count_parameters(only_trainable=False)

    def get_trainable_params(self):
        return self._count_parameters(only_trainable=True)

    def to(self, device):
        super().to(device)
        self.device = device
        return self

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, prm

def get_complexity(model, input_size):
    return model._get_model_complexity_info(input_size)

def get_param_count(model):
    return model.get_param_count()

def get_trainable_params(model):
    return model.get_trainable_params()

def learn(model, train_data):
    model.learn(train_data)

def summary(model):
    return model.summary()