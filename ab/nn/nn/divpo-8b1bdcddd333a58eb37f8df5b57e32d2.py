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
        num_classes = out_shape[0]  # number of target classes

        self.features = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Generate a unique, efficient network with the following guidelines:
# - Use the given in_shape (C, H, W) for the input data.
# - Produce a statically-defined network definition (no DynamicRNN, Variable, or views that depend on input shape).
# - Achieve the lowest valid parameter count while keeping latency low.
# - All Hyperparameters (lr, momentum) must be present in the supported_hyperparameters() method.
# - The proposed architecture must be original and not copied from the training set.
# - All layers must have stride, padding, and out_channels parameters.
# - Use the given name and scope for the class (no additional namespaces).
# - Dropout and/or attention mechanisms are NOT allowed.
# - Use standard layers only; any equivalent layers provided in the in_shape (e.g. for channels-first) must not be used.
# - No PretrainedWeights.
# - The first (and only) layer instantiated in the Net.__init__() method must be self.features = nn.Sequential(...).
# - The only possible data augmentation is a randomly applied flip (Horizontal_flip=True or False).

# Analyze the input shape and determine the input channel count.
def parse_input_shape(in_shape):
    # This function should return the number of input channels for the first conv layer.
    # The result should be based on the given in_shape and must be a part of the returned class.
    # Do not hardcode the result; derive it from in_shape.
    return None

# The resulting class must be the only one and unique. It should define the entire network
# without any additional functions (e.g., helper classes, get_parameters, etc.).
class train_class(object):
    def __init__(self, in_shape, out_shape, prm):
        self.net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))

    def learn(self, train_data):
        self.net.learn(train_data)

    def get_parameters(self):
        return self.net.parameters()

# The implemented Net class should be the only output of the module.
# Do NOT implement any additional classes or helper classes that are not a part of the Net class.