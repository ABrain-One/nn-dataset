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
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_pipeline(net, prm, train_data):
    net, device = train_setup(net, prm)
    lr = get_learning_rate(prm)
    net.optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=prm.get('momentum', 0.9))
    for epoch in range(1, prm.get('epochs', 1) + 1):
        net.learn(train_data)
        if epoch % prm.get('log_interval', 10) == 0:
            print(f'Epoch {epoch}, Loss: {nn.CrossEntropyLoss()(net(next(iter(train_data))[0].to(device)), next(iter(train_data))[1].to(device)).item()}')
    return net.count_params()

def check_train_shapes(in_shape, out_shape):
    return True

def get_input_shape(in_shape, out_shape):
    return (3, 32, 32)

def learn_edge(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    in_shape = get_input_shape(in_shape, out_shape)
    total_params = train_pipeline(net, prm, None)
    return total_params

def run():
    out_shape = (10,)
    prm = {'dataset': 'dummy', 'epochs': 1, 'log_interval': 1}
    in_shape = (3, 32, 32)
    total_params = learn_edge(in_shape, out_shape, prm)
    print(f'Total Parameters: {total_params}')

if __name__ == '__main__':
    run()