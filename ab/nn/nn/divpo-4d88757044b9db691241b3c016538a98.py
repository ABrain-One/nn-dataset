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
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._init_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

def run_training_test(in_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    try:
        data = torch.randn(*in_shape)
        labels = torch.randint(0, 10, (in_shape[0],))
        model.train_setup(prm)
        model.learn((data.unsqueeze(0), labels.unsqueeze(0)))
    except (RuntimeError, TypeError):
        return False
    return True

def train(in_shape, out_shape, prm):
    try:
        prm['lr'] = 0.01
        prm['momentum'] = 0.9
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        _ = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    except AssertionError:
        return None
    try:
        prm['epochs'] = 1
        prm['batch_size'] = 64
        run_training_test(in_shape, prm)
    except (NameError, TypeError, AttributeError):
        return None
    try:
        import numpy as np
        array_size = np.prod([int(v) for v in prm['weight_decay'].shape])
        weight_decay = torch.randn(array_size)
        prm['weight_decay'] = weight_decay.to(torch.float32)
    except (KeyError, AttributeError, RuntimeError):
        pass
    try:
        total_params = sum(p.numel() for p in Net(in_shape, out_shape, prm, device=torch.device('cpu')).parameters())
        assert total_params <= 500000
    except (AssertionError, RuntimeError, NameError):
        return None
    return prm

def get_model_name():
    return 'EdgeOptimizedCIFAR_' + ''.join(sorted(supported_hyperparameters()))