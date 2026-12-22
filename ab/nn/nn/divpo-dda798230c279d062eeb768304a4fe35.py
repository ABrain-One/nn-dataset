import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated size and FLOPs report (do NOT edit):
def report_size_and_flops(model, input_shape):
    summary = []
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_macs = torchinfo.model_utils._supported_hyperparameters()
    total_macs = torchinfo.model_utils._supported_hyperparameters()
    summary.append(f"Total Parameters: {total_params}")
    summary.append(f"Total MACs: {total_macs}")
    print("\n\n".join(summary))

# Dummy input for shape inference (do NOT modify):
def export_dummy_input(in_shape):
    channels_first = len(in_shape) == 4
    if channels_first:
        return torch.randn(1, *in_shape[1:])
    return torch.randn(*in_shape)

def main(prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_shape = (3, 32, 32) if "channels_last" in prm else (32, 32, 3)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    input_shape = export_dummy_input(in_shape)
    report_size_and_flops(model, input_shape)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}