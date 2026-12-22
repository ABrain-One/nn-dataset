import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derived from in_shape
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.device = device
    return net

def get_input_shape(dataset):
    # Derive input shape from dataset for channels-first (C, H, W) format
    return (3, 32, 32)  # example; should match dataset.output_shape

def design_model(in_shape, out_shape, prm):
    in_channels = get_input_shape(None)[0]  # should match dataset channels
    Net = Net(in_shape, out_shape, prm, device='cpu')
    total_params = count_params(Net)
    try:
        prm = {
            'lr': 0.01,
            'momentum': 0.9,
            'weight_decay': 0.0005  # for potential regularization
        }
        in_shape = (in_channels, 32, 32)  # channels-first (C, H, W)
        Net = Net(in_shape, out_shape, prm, device='cpu')
        dummy_input = torch.randn(in_shape)
        torch.jit.script(Net)(dummy_input)  # throws if incompatible
        _ = Net(torch.zeros(in_shape))  # validate forward pass
        assert total_params <= 500000, 'Total params exceed limit.'
    except (RuntimeError, AssertionError, TypeError) as e:
        print(f"Failed to build model with error: {e}")
        raise ValueError("Failed to meet performance constraints.")
    return Net

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}