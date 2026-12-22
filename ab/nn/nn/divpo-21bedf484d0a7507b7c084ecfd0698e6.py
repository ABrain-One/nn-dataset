import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=1),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=1),
            nn.MaxPool2d(2, 2)
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
                                                        
    def to_device(self, device):
        self.device = device
        self.to(device)
                                                        
    def train(self):
        self.train_mode = True
        self.to(self.device)
                                                        
    def eval(self):
        self.train_mode = False
        self.to(self.device)

# Generate a dummy input to check the model
def make_dummy_input(in_shape):
    B, C, H, W = in_shape
    return torch.randn(B, C, H, W, device='cpu')

def test_model_size(net):
    dummy_input = make_dummy_input((1, 3, 32, 32))
    assert net(dummy_input).shape[0] == 1, 'Network should output tensors of shape (B, num_classes)'
    assert net.count_parameters() <= 500000, 'Total number of parameters should be <= 500000'

def train(net, train_data, prm):
    net.to_device(DEVICE)
    net.train_setup(prm)
    net.to(DEVICE)
    net.learn(train_data)
    test_model_size(net)

def closest_int(x):
    return round(x)

def design_model(in_shape, out_shape, prm):
    in_channels = in_shape[1]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    DEVICE = device

    class_list = []
    for layer_idx in range(6):
        layer_name = 'layer' + str(layer_idx + 1)
        class_list.append(Block(in_channels, closest_int(32 * (2 ** layer_idx))))
        in_channels = closest_int(32 * (2 ** layer_idx))

    net_class_name = 'Model_' + ''.join([layer_name[5:] for layer_name in class_list[::-1]])

    model_dict = {
        'Net': Net,
        'Block': Block,
        net_class_name: type(
            net_class_name,
            (Net,),
            {
                'Block': lambda self: Block(in_channels, closest_int(32 * (2 ** (5 - self.block_idx)))),
                '__init__': lambda self, in_shape, out_shape, prm: None,
                'forward': lambda self, x: x
            }
        )
    }

    class CombinedNet(nn.Module):
        def __init__(self, in_shape, out_shape, prm):
            super().__init__()
            self.features = nn.Sequential(*[
                model_dict[name](in_shape, out_shape, prm)
                for name in reversed(class_list[::-1])
            ])
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
            self.classifier = nn.Linear(in_channels * 6 * 6, out_shape[0])

        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x

    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    combined_net = CombinedNet(in_shape, out_shape, prm)
    combined_net.apply(init_weights)

    def __call__(self, in_shape, out_shape, prm):
        return combined_net(in_shape, out_shape, prm)

    def train_setup(self, prm):
        self.to(DEVICE)
        self.criteria = (nn.CrossEntropyLoss().to(DEVICE),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def to_device(self, device):
        self.device = device
        self.to(device)

    def train(self):
        self.train_mode = True
        self.to(self.device)

    def eval(self):
        self.train_mode = False