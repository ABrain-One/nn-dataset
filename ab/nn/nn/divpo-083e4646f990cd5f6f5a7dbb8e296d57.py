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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(64 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.dropout(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_sample():
    return {'lr': 0.01, 'momentum': 0.9}

def get_best_hyperparameters(trial):
    lr = trial.suggest_loguniform('lr', 1e-4, 1e-1)
    momentum = trial.suggest_uniform('momentum', 0.5, 0.99)
    return prm_sample()

def get_model(in_shape, out_shape, prm, device):
    class_count = out_shape[0]
    model_size_limit = 500000
    if in_shape[0] == 1:
        channels_first = False
    else:
        channels_first = True

    def time_model(net_constructor):
        net = net_constructor(in_shape, out_shape, prm, device)
        inputs = torch.randn(*in_shape)
        return sum(p.numel() for p in net.parameters())

    def try_model_size(channels, depth, channels_per_block):
        block_count = depth // channels_per_block
        total_params = 0
        for _ in range(block_count):
            total_params += channels * channels_per_block * 2 * (channels + channels_per_block)
            channels += channels_per_block
            total_params += channels * 2 * channels
        total_params += channels * channels
        return total_params <= model_size_limit

    def try_model(channels, depth, channels_per_block):
        if try_model_size(channels, depth, channels_per_block):
            class NetWithSize(Net):
                def __init__(self, in_shape, out_shape, prm, device):
                    super().__init__(in_shape, out_shape, prm, device)
                    self.model_size = time_model(NetWithSize)

            return NetWithSize(in_shape, out_shape, prm, device)

    def net_constructor(channels, depth, channels_per_block):
        def target_model(in_shape, out_shape, prm, device):
            layers = [
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ]
            channels_per_layer = channels_per_block
            channels_per_residual = channels_per_block // 2
            channels_per_conv = channels_per_layer

            def add_layers(channels, depth, channels_per_block):
                for _ in range(depth // channels_per_block):
                    layers += [
                        nn.Conv2d(channels, channels_per_conv * channels, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(channels_per_conv * channels),
                        nn.ReLU(inplace=True)
                    ]
                    channels_per_conv *= 2

                    if channels_per_conv % 2 == 0:
                        layers += [
                            nn.Conv2d(channels, channels_per_residual * channels, kernel_size=1, bias=False),
                            nn.BatchNorm2d(channels_per_residual * channels),
                            nn.ReLU(inplace=True)
                        ]
                        channels += channels_per_residual

                    channels_per_conv = channels_per_layer

            add_layers(channels, depth, channels_per_block)
            layers += [nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten()]

            fc_input_features = 6 * 6 * channels
            while fc_input_features > 256:
                fc_input_features //= 2

            layers += [
                nn.Linear(channels * 6 * 6, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, out_shape[0])
            ]

            return nn.Sequential(*layers)

        return target_model

    pruner = lambda trial: trial.suggest_categorical('channels', [64, 128, 256])
    pruner = lambda trial: trial.suggest_categorical('depth', [3, 4, 5, 6])
    pruner = lambda trial: trial.suggest_categorical('channels_per_block', [1, 2, 4])

    best_params = None
    best_size = float('inf')
    best_trial = None

    def objective(trial, in_shape, out_shape, prm, device):
        nonlocal best_params, best_size, best_trial

        channels = pruner(trial)
        depth = pruner(trial)
        channels_per_block = pruner(trial)

        model = try_model(channels, depth, channels_per_block)
        if model is None:
            return float('inf')

        model_size = time_model(model)
        if model_size > best_size:
            return float('inf')

        in_shape = in_shape if channels_first else (3, *in_shape[1:])
        model.train_setup(prm)
        optimizer = model.optimizer

        dataset_size = 2000
        inputs = torch.randn