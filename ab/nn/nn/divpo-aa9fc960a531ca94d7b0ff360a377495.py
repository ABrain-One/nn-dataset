import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Residual block w/ prenorm and activation """
    def __init__(self, dim, drop_prob):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Dropout(drop_prob),
        )

    def forward(self, x):
        return x + self.block(x)

class Net(nn.Module):
    """ EfficientNet-style backbone w/ inverted residual blocks """

    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = None

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.block_1 = Block(16, drop_prob=0.2)
        self.block_2 = Block(16, drop_prob=0.2)

        self.features = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(16, 64, kernel_size=1),
        )

        self.classifier = nn.Linear(64, out_shape[0])

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.momentum = prm.get('momentum', 0.9)

    def build_classifier(self, num_classes, dropout):
        self.features = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(16, 64, kernel_size=1),
        )
        self.classifier = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(p=dropout)

    def load_pretrained(self, url):
        if url:
            state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu")
            self.load_state_dict(state_dict, strict=False)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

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