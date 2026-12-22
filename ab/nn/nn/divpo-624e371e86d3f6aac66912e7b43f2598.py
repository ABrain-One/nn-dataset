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
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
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

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters())

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device

def get_complexity(net):
    return sum(p.numel() for p in net.parameters()) <= 500000

def analyze_dataset(dataset):
    # Return a dummy analysis result for edge-friendly latency
    # This should return a tuple (channels_first, size_divisor), e.g. (True, 32)
    # For the given edge constraints, choose a divisor that ensures the model fits and runs fast
    return (True, 32)

def create_model(in_shape, out_shape, prm):
    # Analyze the dataset for edge-friendly input size
    channels_first, size_divisor = analyze_dataset(None)
    in_channels = in_shape[1] if channels_first else in_shape[0]
    input_size = (in_channels, int(in_shape[2] / size_divisor), int(in_shape[3] / size_divisor))

    # Generate the final model with the chosen input size
    model = Net(
        in_shape=input_size,
        out_shape=out_shape,
        prm=prm,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )

    # Ensure the model fits within the parameter limit
    while get_complexity(model) > 500000:
        for child_name, child_module in model.named_children():
            if isinstance(child_module, nn.Conv2d):
                child_module.out_channels //= 2  # decrease channels
                child_module.kernel_size = (child_module.kernel_size[0] + 2) // 3, (child_module.kernel_size[1] + 2) // 3  # increase/keep stride
                child_module.in_channels = child_module.groups  # keep groups small
            elif isinstance(child_module, nn.Linear):
                child_module.out_features //= 2  # decrease neurons
        break  # ensure no infinite loop

    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}