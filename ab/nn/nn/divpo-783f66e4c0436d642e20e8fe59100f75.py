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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 128)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm):
    model.train_setup(prm)
    epochs = prm.get('epochs', 10)
    device = next(model.parameters()).device
    for epoch in range(epochs):
        model.learn(train_data)
        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in val_data:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = correct / total
        print(f'Epoch {epoch+1}/{epochs} - Validation Accuracy: {accuracy:.4f}')
    return model

def generate_unique_name():
    return 'simple_blocks_64128_avg6_dropout_edge'

def get_best_hyperparameters(trial_data):
    if not trial_data:
        return {'lr': 0.01, 'momentum': 0.9}
    return sorted(trial_data, key=lambda prm: prm.get('accuracy', 0.1))[-1]

def design_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'epochs': 10,
        **prm
    }
    prm_clone = prm.copy()
    max_params = 500000
    name_mem = generate_unique_name()
    trial_data = []

    for dropout in [False, 0.3]:
        prm_clone.update({'dropout': dropout})
        for blocks_count in [2, 3, 4, 5]:
            params = 0
            for out_channels in [32, 64, 128]:
                for in_channels in [32, 64, 128]:
                    if in_channels * blocks_count > 128 or params > max_params:
                        continue
                    layer_config = [
                        (in_channels, out_channels, True) if i == 0 else
                        (out_channels, out_channels, i % 2 == 0)
                        for i in range(blocks_count)
                    ]
                    layer_config[-1] = (out_channels, 128, False)  # last one to 128 and not stride
                    layer_config = [(in_channels, out_channels, stride) if i == 0 else
                                    (out_channels, out_channels, stride)
                                    for i, (in_channels, out_channels, stride) in enumerate(layer_config)]

                    net_config = {
                        'input_channels': in_channels,
                        'layers': layer_config,
                        'num_classes': out_shape[0],
                        'dropout_prob': prm_clone.get('dropout', 0.0)
                    }

                    model_name = f'{name_mem}_{blocks_count}_{out_channels}_{in_channels}_{int(dropout * 100)}'
                    trial_data.append({
                        'model_name': model_name,
                        'config': net_config,
                        'in_shape': in_shape,
                        'out_shape': out_shape,
                        'prm': prm_clone.copy()
                    })
                    params = max(params, sum(x.numel() for x in Net(**net_config).parameters()))

            if params > max_params:
                break

        best_hyperparameters = get_best_hyperparameters(trial_data)
        prm.update(best_hyperparameters)

    best_trial = sorted(trial_data, key=lambda x: x.get('accuracy', 0), reverse=True)[0]
    net_config = best_trial['config']
    net_config.update({'input_channels': in_shape[1] if len(in_shape) == 4 else in_shape[0]})
    model = Net(**net_config)
    model = train_validate_model(model, None, None, prm)
    return model, prm, name_mem