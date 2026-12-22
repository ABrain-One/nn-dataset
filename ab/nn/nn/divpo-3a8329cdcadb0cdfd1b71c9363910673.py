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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self._init_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_validate_model(model, train_data, val_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        model.eval()
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, labels)
    return model

def generate_model(in_shape, out_shape, prm):
    model_size = sum(p.numel() for p in Net(in_shape, out_shape, prm, None).parameters())
    while model_size > 500000:
        for layer_idx, layer in enumerate(Net(in_shape, out_shape, prm, None).children()):
            if layer_idx == 0:
                in_channels = in_shape[1]
                channels = [32, 32, 64, 64, 128]
                layers = [layer]
                blocks = [2, 2, 2, 2]
                for i in range(4):
                    if channels[i] > 128:
                        layers.append(nn.Sequential(
                            nn.Conv2d(channels[i] // 2, channels[i] // 2, kernel_size=1),
                            nn.ReLU(inplace=True)
                        ))
                        channels[i] = channels[i] // 2
                    if blocks[i] > 1:
                        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                        blocks[i] -= 1
                new_layer = nn.Sequential(*layers)
                new_layer._modules['0'].in_channels = in_channels
                new_layer._modules['0'].out_channels = channels[0]
                new_layer._modules['0']._modules['0'].in_channels = in_channels
                new_layer._modules['0']._modules['0'].out_channels = channels[0]
                new_layer._modules['0']._modules['0']._modules['0'].in_channels = in_channels
                new_layer._modules['0']._modules['0']._modules['0'].out_channels = channels[0]
                new_layer._modules['0']._modules['1'].in_channels = channels[0]
                new_layer._modules['0']._modules['1'].out_channels = channels[1]
                new_layer._modules['0']._modules['2'].in_channels = channels[1]
                new_layer._modules['0']._modules['2'].out_channels = channels[2]
                new_layer._modules['0']._modules['3'].in_channels = channels[2]
                new_layer._modules['0']._modules['3'].out_channels = channels[3]
                new_layer._modules['0']._modules['4'].in_channels = channels[3]
                new_layer._modules['0']._modules['4'].out_channels = channels[4]
                new_layer._modules['0']._modules['4']._modules['0'].in_channels = channels[3]
                new_layer._modules['0']._modules['4']._modules['0'].out_channels = channels[3]
                new_layer._modules['0']._modules['4']._modules['1'].in_channels = channels[3]
                new_layer._modules['0']._modules['4']._modules['1'].out_channels = channels[4]
                new_layer._modules['0']._modules['5'].in_channels = channels[4]
                new_layer._modules['0']._modules['5'].out_channels = channels[4]
                new_layer._modules['0']._modules['6'].in_channels = channels[4]
                new_layer._modules['0']._modules['6'].out_channels = channels[4]
                new_layer._modules['0']._modules['7'].in_channels = channels[4]
                new_layer._modules['0']._modules['7'].out_channels = channels[4]
                new_layer._modules['0']._modules['8'].in_channels = channels[4]
                new_layer._modules['0']._modules['8'].out_channels = channels[4]
                new_layer._modules['0']._modules['9'].in_channels = channels[4]