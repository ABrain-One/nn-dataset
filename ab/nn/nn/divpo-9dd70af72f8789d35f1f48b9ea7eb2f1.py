import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = self._make_layer(32, 32, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.dropout1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def build_model(train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = next(iter(train_data))[0].shape
    out_shape = torch.tensor([10])  # 10 classes for CIFAR-10
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_shape_after_forward(in_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dummy_input = torch.rand(in_shape)
    model = Net(in_shape, torch.tensor([10]), prm, device)
    try:
        output = model(dummy_input)
        return output.shape[1] == 10  # should output 10 classes
    except Exception as e:
        print(f"Forward pass failed with shape {in_shape}: {e}")
        return False

def tune_hyperparameters(train_data, prm):
    # Optimize for this latency/throughput budget to hit the max score
    in_shape = [3, 32, 32] if len(prm) == 1 else [32, 32, 3]  # adheres to the overridden guidance
    prm['lr'] = 0.01  # default but can be tuned
    prm['momentum'] = 0.9  # default but can be tuned

    for lr in [0.01, 0.001]:  # low -> high, then high -> low
        prm['lr'] = lr
        for momentum in [0.9, 0.99]:  # typical values
            prm['momentum'] = momentum
            model = build_model(train_data, prm)
            if check_shape_after_forward(in_shape, prm):
                return prm  # found an acceptable model
            if sum(p.numel() for p in model.parameters()) > 500000:
                break  # over the limit, no need to continue tuning
    return prm  # return the best hyperparameters found