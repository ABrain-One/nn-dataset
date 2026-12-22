import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.5)
        self.total_params = 0

        self.features = self.build_features()
        self.total_params += sum(p.numel() for p in self.features.parameters())
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

        self.total_params += self.classifier.weight.numel()
        self.to(device)

    def build_features(self):
        t = torch.zeros(1, self.in_channels, 32, 32)
        self._last_tracer_id = None
        self.total_params = 0
        modules = []
        num_layers = 0

        modules.append(
            ResBlock(
                in_channels=self.in_channels,
                out_channels=32,
                stride=1
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.Dropout(p=self.dropout)
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            ResBlock(
                in_channels=32,
                out_channels=32,
                stride=1
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.Dropout(p=self.dropout)
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                padding=0
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            ResBlock(
                in_channels=32,
                out_channels=64,
                stride=2
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.Dropout(p=self.dropout)
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            ResBlock(
                in_channels=64,
                out_channels=64,
                stride=1
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.Dropout(p=self.dropout)
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                padding=0
            )
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        self._last_tracer_id = num_layers
        modules.append(
            nn.Dropout(p=self.dropout)
        )

        self.total_params += sum(p.numel() for p in modules[num_layers].parameters())
        num_layers += 1

        modules = modules[:self._last_tracer_id + 1]

        self.total_params = sum(p.numel() for p in self.parameters())
        assert self.total_params <= 500000

        self._last_tracer_id = num_layers
        return nn.Sequential(*modules[:self._last_tracer_id + 1])

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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