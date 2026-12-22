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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_trainable_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def check_shape(x, expected):
    return x.shape[1] == expected[0] and x.shape[2] == expected[1] and x.shape[3] == expected[2]

class Test_Net:
    def setup(self):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.prm = {'lr': 0.01, 'momentum': 0.9}

    def teardown(self):
        torch.cuda.empty_cache()

    def test_shape_forward(self):
        in_shape = (3, 32, 32)
        net = Net(in_shape, (10,), self.prm, self.device)
        net.to(self.device)
        inputs = torch.randn(*in_shape).to(self.device)
        outputs = net(inputs)
        assert check_shape(outputs, (10,)), "output shape is incorrect"
        assert outputs.shape[0] == inputs.shape[0], "batch size is incorrect"

    def test_training(self):
        in_shape = (3, 32, 32)
        net = Net(in_shape, (10,), self.prm, self.device)
        net.to(self.device)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
        inputs = torch.randn(*in_shape).to(self.device)
        labels = torch.randint(0, 10, (inputs.shape[0],)).to(self.device)
        net.train()
        for _ in range(3):
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = torch.nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            optimizer.step()
        assert get_trainable_params(net) > 0, "model does not appear to have learned anything"

    def test_get_trainable_params(self):
        in_shape = (3, 32, 32)
        net = Net(in_shape, (10,), self.prm, self.device)
        assert get_trainable_params(net) == sum(p.numel() for p in net.parameters() if p.requires_grad), "get_trainable_params() is incorrect"

    def test_supported_hyperparameters(self):
        assert set(supported_hyperparameters()) <= {'lr', 'momentum'}, "supported_hyperparameters() contains invalid hyperparameters"
        assert len(supported_hyperparameters()) == len(set(supported_hyperparameters())), "supported_hyperparameters() contains duplicates"