import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=not use_bn),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, use_bn=False)
        self.layer2 = Block(32, 64, stride=2)
        self.layer3 = nn.Sequential(
            Block(64, 64),
            Block(64, 64)
        )
        self.layer4 = Block(64, 128, stride=2)
        self.layer5 = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            Block(128, 128)
        )
        self.layer6 = Block(128, 256, stride=2)
        self.layer7 = nn.Sequential(
            Block(256, 256),
            Block(256, 256),
            Block(256, 256),
            Block(256, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.pool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

BOUNDARY_PARAMETERS = {'dropout': 0.3}

def check_dropout(prm):
    return prm is None or 'dropout' not in prm

def get_edge_model(prm):
    model = None
    try:
        model = Net(
            in_shape=(3, 32, 32),
            out_shape=(100,),
            prm=prm,
            device=torch.device('cpu')
        )
        model_size = sum(p.numel() for p in model.parameters())
        while model_size > 500000:
            for m in model.modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    if m.in_features + m.out_features not in {32, 64, 128, 256}:
                        if m.in_features > m.out_features:
                            m.in_features //= 2
                        else:
                            m.out_features //= 2
                        m.weight = nn.Parameter(m.weight.view(m.in_features, m.out_features))
                    else:
                        m.out_features //= 2
                        m.weight = nn.Parameter(m.weight.view(m.in_features, m.out_features))
                    m.reset_parameters()
                    break
            model_size = sum(p.numel() for p in model.parameters())
        if check_dropout(prm):
            model.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        else:
            model.dropout = nn.Dropout()
        model.bind_dropout = lambda: setattr(model, 'dropout', nn.Dropout(p=prm.get('dropout', 0.3)))
        model.unbind_dropout = lambda: setattr(model, 'dropout', None)
    except:
        import traceback
        print("Failed to construct model:\n" + ''.join(traceback.format_exception_only(None, sys.exc_info()[1])))
        model = None
    return model

def best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}