import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2_1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.layer2_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        self._set_parameters_with_pruning(prm)

    def _set_parameters_with_pruning(self, prm):
        lr = prm['lr']
        momentum = prm['momentum']

        if 'weight_decay' in prm:
            weight_decay = prm['weight_decay']
        else:
            weight_decay = 0.0

        if 'dropout' in prm:
            dropout = prm['dropout']
        else:
            dropout = 0.0

        opt_params = [{'params': self.conv1.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.bn1.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.layer1.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.layer2_1.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.layer2_2.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.layer3.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.avgpool.parameters(), 'lr': lr, 'weight_decay': weight_decay},
                      {'params': self.classifier.parameters(), 'lr': lr, 'weight_decay': weight_decay}, ]

        self.optimizer = torch.optim.SGD(opt_params, lr=lr, momentum=momentum)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x_l2_1 = self.layer2_1(x)
        x_l2_2 = self.layer2_2(x)
        x = x_l2_1 + x_l2_2
        x = self.layer3(x)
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

    def prune_model(self, prm):
        prune_percent = prm['prune_percent']

        # We only prune the weight of the conv layer and fc layer
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d):
                prune.l1_unstructured(module, name='weight', amount=prune_percent)
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name='weight', amount=prune_percent)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                module.weight.data.clamp_(-1, 1)

        self.prune_flag = True