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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(channels, height, width):
    return (1, channels, height, width)  # channels-first

def build_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=None)
    return net
                                                          
def check_shape(in_channels, height, width):
    in_shape = (1, in_channels, height, width)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = build_model(in_shape, out_shape, prm)
    input_tensor = torch.randn(*in_shape)
    output_tensor = model(input_tensor)
    return output_tensor.shape[1] == out_shape[0]

# Entry point for shape inference
def export_onnx(in_channels, height, width, output_path):
    in_shape = get_input_shape(in_channels, height, width)
    channels_first = len(in_shape) == 4
    assert channels_first, "Expected channels-first shape for onnx export"
    assert check_shape(in_channels, height, width), "Output dimension mismatch"
    # Create an empty dummy model to satisfy onnx export requirements
    class DummyModel(nn.Module):
        def __init__(self):
            super(DummyModel, self).__init__()
            self.dummy_linear = nn.Linear(10, 1)

        def forward(self, x):
            return self.dummy_linear(x)

    dummy_model = DummyModel()
    dummy_input = torch.randn(*in_shape)
    torch.onnx.export(dummy_model, dummy_input, output_path, opset_version=11)