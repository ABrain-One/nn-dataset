import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block1 = self._make_layer(64, 64, 2, 1)
        self.block2 = self._make_layer(64, 128, 2, 1)
        self.block3 = self._make_layer(128, 256, 2, 1)
        self.block4 = self._make_layer(256, 512, 2, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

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
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _get_name(self):
        return 'VGG-like'

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return ['lr', 'momentum']

# Calculate the number of parameters
def compute_model_size(model):
    return sum(p.numel() for p in model.parameters())

# Pre-processing to adhere to input shape guidelines
def adapt_to_input_shape(in_shape):
    if len(in_shape) == 4 and in_shape[1] == 3:
        return in_shape
    elif len(in_shape) == 3:
        return (1, *in_shape[1:])
    else:
        return (1, 3, *in_shape[1:])

def supported_hyperparameters():
    return ['lr', 'momentum']

def verify_input_shape(in_shape):
    in_shape = adapt_to_input_shape(in_shape)
    C, H, W = in_shape[1], in_shape[2], in_shape[3]
    return H == W == 32  # Ensure the image size is 32x32

def create_model(in_shape, out_shape, prm, device):
    in_shape = adapt_to_input_shape(in_shape)
    if not verify_input_shape(in_shape):
        raise ValueError("Expected an input shape compatible with 32x32 images (Cx32x32), got: {}".format(in_shape))

    model = Net(in_shape, out_shape, prm, device)
    param_count = compute_model_size(model)
    assert param_count <= 500000, f"The model is over the parameter limit by {param_count - 500000}."
    return model