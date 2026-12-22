import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.build(in_shape, num_classes)

    def build(self, in_shape, num_classes):
        self._features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.avgpool,
            nn.Flatten(),
            self.dropout,
            self.fc1,
            self.relu,
            nn.Dropout(p=0.5),
        )
        self._classifier = nn.Sequential(
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self._features(x)
        x = self._classifier(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_feature_dim(self):
        return 512  # manually set after self.build()

def build_train_graph(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device)
    model.train_setup(prm)
    data = torch.rand(2, *in_shape)  # dummy batch
    params = sum([p.numel() for p in model.parameters() if p.requires_grad])
    return model, nn.CrossEntropyLoss(), params, data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
in_shape = (3, 32, 32)  # channels-first (C, H, W)
out_shape = (10,)
prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}

model = Net(in_shape, out_shape, prm, device)
model.to(device)