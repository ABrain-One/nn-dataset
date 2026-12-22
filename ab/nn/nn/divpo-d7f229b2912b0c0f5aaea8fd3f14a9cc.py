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
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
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
        x = self.avgpool(x)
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
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_shape_forward(net, in_shape):
    with torch.no_grad():
        # Create a dummy input tensor (batch size 1 for easy test)
        dummy_input = torch.randn(in_shape)
        output = net(dummy_input)
        assert output is not None, 'Forward method returned None'
        assert len(output.shape) > 0, 'Output tensor is empty'

def simulate_training_loop(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    check_shape_forward(net, (1, 3, 32, 32))  # CIFAR-10 input shape
    train_data = [(torch.randn(1, 3, 32, 32), torch.randint(0, 10, (1,))) for _ in range(2)]
    net.learn(train_data)

def create_network(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    assert count_params(net) <= 500000, 'Total parameters exceed the limit.'
    return net

def get_final_layer_channels(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    try:
        simulate_training_loop(net, prm)
    except Exception as e:
        print(f'Training simulation failed with exception: {e}')
        return None
    return net._classifier.in_features

def run():
    prm = {'lr': 0.01, 'momentum': 0.9}
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)  # number of output classes
    final_channels = get_final_layer_channels(in_shape, out_shape, prm)
    print(f'Final layer channels: {final_channels}')
    if final_channels is not None:
        result = create_network(in_shape, out_shape, prm)
        print(f'Network summary:\n{result}')
    else:
        print('Failed to determine final layer channels.')

if __name__ == "__main__":
    run()