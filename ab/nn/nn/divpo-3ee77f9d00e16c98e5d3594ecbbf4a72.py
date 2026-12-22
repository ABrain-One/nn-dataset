import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()


def train_loop(model, train_data, prm):
    model.train_setup(prm)
    for inputs, labels in train_data:
        model.learn(zip(inputs, labels))
    return model

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(self, prm):
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)
    self.model = Net(in_shape, out_shape, prm, self.device)
    self.best_acc = 0.0

def run_point(self, df, partition):
    prm = df.set_index('epoch').loc[0].to_dict()
    prm['epoch'] = 0  # no early stopping; train to full schedule
    prm['lr'] = 0.01 * (self.dataset_size / 100_000)  # scale LR down for larger datasets

    train_data = partition.to_dataloader(train_bs=32, num_workers=4, pin_memory=True)
    self.model = train_loop(self.model, train_data, prm)
    if self.model is None:
        raise ValueError("Model not provided or not updated after training.")

    val_data = partition.to_dataloader(train_bs=32, num_workers=4, pin_memory=True, shuffle=False)
    self.validate(val_data)
    return self.best_acc, count_params(self.model)