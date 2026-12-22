import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def check_shape(prm):
    return None

def get_extra_layers(prm):
    return {}

def get_reg_coef(prm):
    return 0.001

def get_dropout_rate(prm):
    return prm.get('dropout', 0.5)

def get_data_transform(image_size):
    return nn.Sequential(
        nn.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )

def get_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    dropout_rate = get_dropout_rate(prm)
    extra_layers = get_extra_layers(prm)
    reg_coef = get_reg_coef(prm)

    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters())

    if total_params > 500000:
        raise ValueError(f'Total parameters exceed limit: {total_params}')

    if dropout_rate > 0:
        if 'classifier' in extra_layers:
            classifier = extra_layers['classifier']
        else:
            classifier = nn.Sequential(
                nn.Linear(in_shape[0], 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_rate),
                nn.Linear(1024, out_shape[0]),
                nn.LogSoftmax(dim=1)
            )
            extra_layers['classifier'] = classifier

        if 'regularizer' not in extra_layers:
            extra_layers['regularizer'] = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))

        if 'auxiliary' not in extra_layers:
            aux_dropout = nn.Dropout(p=0.1)
            aux_classifier = nn.Sequential(
                nn.Linear(in_shape[0], 512),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.5),
                nn.Linear(512, out_shape[0]),
                nn.LogSoftmax(dim=1)
            )
            extra_layers['auxiliary'] = aux_classifier

    return model, extra_layers, reg_coef, total_params