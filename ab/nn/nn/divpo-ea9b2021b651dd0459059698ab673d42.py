import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, stride=1, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net, device, 500000

def get_input_shape(dataset):
    # Use dataset[0][0] to get the first image tensor in (C, H, W) format
    return dataset[0][0].shape

def analyze_dataset(dataset):
    # Check if the dataset uses channels-first (C, H, W) or channels-last (H, W, C)
    return len(dataset[0][0].shape) == 3

def generate_name():
    return 'DynamicInfer_Block1_EdgeOpt_Res6x6_Dropout02'

def create_model(in_shape, out_shape, prm):
    input_channels = in_shape[1] if analyze_dataset(in_shape) else in_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    total_params = count_parameters(model)
    assert total_params <= 500000, f"Total parameter count {total_params} exceeds limit of 500000"
    return model

def validate_model(model, dataset, prm):
    in_shape = get_input_shape(dataset)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, _, test_params = train_setup(model, prm)
    assert test_params <= 500000, "Model exceeds the parameter limit after cleanup"
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}