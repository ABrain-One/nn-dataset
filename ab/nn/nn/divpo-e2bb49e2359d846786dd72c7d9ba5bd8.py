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
            self.optimizer.step()


def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net.to(device)

def get_input_shape(dataset):
    # Use dataset[0][0] to get the first sample's input data
    return dataset[0][0].shape

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def compile_model(net, prm):
    in_shape = get_input_shape(None)  # None since we don't have a dataset yet
    total_params = sum(int(o.split('=')[1]) for o in prm.get('o', []))
    actual_params = count_params(net)
    if actual_params > total_params:
        raise RuntimeError(f"The model cannot fit within the parameter limit (is {actual_params}, needs up to {total_params})")
    return train_setup(net, prm)

def run_shape_inference(in_shape):
    out_shape = (10,)  # CIFAR-10 has 10 classes
    prm = {'lr': 0.01, 'momentum': 0.9}
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return net, net.forward(torch.zeros(in_shape)), out_shape

def create_model(dataset, prm):
    in_shape = get_input_shape(dataset)
    net, _, _ = run_shape_inference(in_shape)
    return compile_model(net, prm)