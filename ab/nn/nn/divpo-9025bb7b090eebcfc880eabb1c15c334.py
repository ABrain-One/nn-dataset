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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Mock up an image size that would work with the first layer's output size constraint
        # Start with the standard CIFAR-10 size, then adjust for layer constraints
        size = torch.tensor([32, 32], dtype=torch.float)
        for layer in self.stem:
            if isinstance(layer, nn.Conv2d):
                size = self.compute_conv_output(size, layer)
        for layer in self.layer1:
            if isinstance(layer, nn.Conv2d):
                size = self.compute_conv_output(size, layer)
        for layer in self.layer2:
            if isinstance(layer, nn.Conv2d):
                size = self.compute_conv_output(size, layer)
        for layer in self.layer3:
            if isinstance(layer, nn.Conv2d):
                size = self.compute_conv_output(size, layer)
        return size.long().tolist()

    def compute_conv_output(self, size, layer):
        kernel, padding = layer.kernel_size[0], layer.padding[0]
        out_size = (size + 2 * padding - kernel) // layer.stride[0] + 1
        return torch.tensor([out_size[0], out_size[1]], dtype=torch.float)

    def get_output_shape(self, in_shape):
        # Use the mock input to propagate through the model and get the final shape
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        x = torch.zeros(1, in_channels, *self.get_input_resolution(), device=self.device)
        with torch.no_grad():
            x = self.forward(x)
        return x.shape

    def get_structure(self):
        in_channels = 3  # For CIFAR-10, the input channels are always 3
        layers = []
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        layers += self.layer1
        layers += [
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        layers += self.layer2
        layers += [
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        layers += self.layer3
        layers += [
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10)
        ]
        return nn.Sequential(*layers)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def count_params(model):
    return model.count_params()

def get_input_resolution(model):
    return model.get_input_resolution()

def get_output_shape(model, in_shape):
    return model.get_output_shape(in_shape)

def get_structure(model):
    return model.get_structure()

def get_best_channels(choices, in_shape, out_shape, prm):
    min_params, best_channels = float('inf'), None
    for channels in choices:
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        total_channels = in_channels + channels
        if total_channels <= 32:
            layer_cfg = {'in_channels': in_channels, 'out_channels': channels, 'blocks': 2, 'stride': 1}
            model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
            model.layer1 = Net.make_layer(**layer_cfg)
            params = count_params(model)
            if params < min_params:
                min_params, best_channels = params, channels
    return best_channels

in_shape = (3, 32, 32)  # (batch, channels, height, width