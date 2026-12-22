import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the channel extraction rule
        self.in_size = (32, 32)  # CIFAR-10 image size
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.Dropout(p=self.dropout_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.Dropout(p=self.dropout_rate),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.Dropout(p=self.dropout_rate),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

def get_best_channels(in_shape, prm, target_params):
    best_params = None
    best_channels = None
    search_space = [32, 64, 128]

    for channels in search_space:
        model_params = calculate_model_size(in_shape, prm, channels, target_params)
        if model_params <= target_params:
            if best_params is None or channels < best_channels:
                best_params = model_params
                best_channels = channels

    return best_channels

def calculate_model_size(in_shape, prm, out_channels, target_params):
    dummy_input = torch.randn(in_shape)
    model = Net(in_shape, out_shape=(3,), prm=prm, device='cpu')
    model.features[0] = nn.Conv2d(in_shape[1], out_channels, kernel_size=3, stride=1, padding=1)
    model.to('cpu').eval()
    torch.jit.trace(model, dummy_input)
    return count_params(model)

def generate_model(in_shape, out_shape, prm):
    target_params = 500000
    device = torch.device('cpu')
    best_channels = get_best_channels(in_shape, prm, target_params)
    prm['channels'] = best_channels  # for consistency if get_best_channels is used elsewhere
    model = Net(in_shape, out_shape, prm, device)
    model.features[0] = nn.Conv2d(in_shape[1], best_channels, kernel_size=3, stride=1, padding=1)
    return model.to(device)

def supported_hyperparameters():
    return {'lr', 'momentum'}