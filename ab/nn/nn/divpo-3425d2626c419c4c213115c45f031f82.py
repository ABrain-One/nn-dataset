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
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_train_setup(model, prm):
    device = torch.device('cpu')
    data_loader = torch.utils.data.DataLoader(torch.randn(10, 3, 32, 32), batch_size=10)
    model.train_setup(prm)
    for inputs in data_loader:
        inputs = inputs.to(device)
        model.learn((inputs, torch.randint(0, 10, (10,))))
    return count_params(model) <= 500000

def prune_hyperparameters(prm, valid_prm):
    return {k: v for k, v in prm.items() if k in valid_prm}

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    valid_prm = {'lr', 'momentum', 'dropout'}
    prm = prune_hyperparameters(prm, valid_prm)
    final_shape = [int(out_shape[0])]
    limit_params = 500000
    trial_prm = {k: prm[k] for k in valid_prm}

    while True:
        model = Net(in_shape, final_shape, trial_prm, device)
        params_count = count_params(model)
        if params_count <= limit_params and check_train_setup(model, trial_prm):
            return model

        # If the model is too large, reduce the number of layers or reduce the number of channels
        # If the model is too small, increase the number of layers or increase the number of channels
        # If the model is too slow, reduce the number of channels or the number of units in the classifier
        # If the model is too fast, increase the number of channels or the number of units in the classifier
        # The number of channels should be increased in a way that maintains the input channels
        trial_prm['channels'] = int(in_shape[1])
        trial_prm['units'] = int(out_shape[0]) // 2
        trial_prm['layers'] = 1 if params_count > limit_params else 2
        trial_prm['dropout'] = 0.2 if 'dropout' not in trial_prm else trial_prm['dropout']
        final_shape[0] = 10 if final_shape[0] != 10 else 20

        # Ensure that the number of output channels in the classifier does not exceed the number of classes
        final_shape[0] = min(final_shape[0], int(out_shape[0]))
        # Ensure that the number of units in the classifier does not exceed the limit
        final_shape = [min(final_shape[0], limit_params // 10)]