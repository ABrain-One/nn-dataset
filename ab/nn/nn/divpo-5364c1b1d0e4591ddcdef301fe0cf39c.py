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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define an input size that meets the layer constraints
        # Use (3, 32, 32) as a starting point, adjust for channels-first input shape
        in_channels = 3 if len(in_shape) == 4 else in_shape[0]
        input_size = (in_channels, 32, 32)
        return input_size

    def get_output_shape(self):
        # Define an output shape that is compatible with the classifier
        # Use (num_classes,) for compatibility with CrossEntropyLoss
        num_classes = self.classifier[-1].in_features
        output_shape = (num_classes,)
        return output_shape

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_data(in_shape, size):
    # Generate a batch of dummy input data compatible with in_shape
    # Use torch.randn() to create a tensor with the correct shape and dtype
    # If in_shape is channels-first (C, H, W), generate a tensor of shape (B, C, H, W)
    # If in_shape is channels-last (B, H, W, C), generate a tensor of shape (B, H, W, C)
    if len(in_shape) == 4:
        input_data = torch.randn(*in_shape, size=size)
    else:
        input_data = torch.randn(*size, *in_shape)
    return input_data

def count_params(net):
    return net.count_params()