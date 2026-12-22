import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()


def check_shape_after_forward(in_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = torch.device('cpu')
    net = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    dummy_input = torch.randn(*in_shape)
    try:
        out_shape = net(dummy_input).shape
        print('Model output shape:', out_shape)
        return out_shape[1] == 10  # check against expected 10 classes
    except Exception as e:
        print('Forward pass error:', e)
        return False

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.device = device

def get_learning_rate(net):
    return next(iter(net.optimizer.param_groups))['lr']

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def train(net, train_data):
    device = torch.device('cpu')
    net.train_setup({'lr': 0.01, 'momentum': 0.9})
    net.to(device)
    net.learn(train_data)
    return net

def run():
    in_shape = (3, 32, 32)  # (C, H, W) channels-first
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9}
    try:
        check_shape_after_forward(in_shape)
        net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
        assert count_params(net) <= 500000
        train_setup(net, prm)
        get_learning_rate(net)
        train_data = [(torch.randn(32, *in_shape), torch.randint(0, 10, (32,))) for _ in range(5)]
        trained_net = train(net, train_data)
        return count_params(trained_net)
    except RuntimeError:
        return 0  # return 0 for a valid trainable parameter count

# Main function (no changes)
if __name__ == '__main__':
    print('Running the main function')
    params = run()
    print(f'Total Parameters: {params}')