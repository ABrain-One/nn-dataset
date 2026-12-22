import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        num_classes = out_shape[0]  # Derive number of classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define input resolution for a 32x32 image after possible padding
        # This is the spatial size after the first layer (conv1)
        dummy_input = torch.zeros(1, self.conv1.in_channels, 32, 32)
        with torch.no_grad():
            out = self.conv1(dummy_input)
            spatial_size = out.shape[-2:]
        return spatial_size

    def get_output_shape(self):
        # Define output shape for the classifier
        # This is the shape of the penultimate layer before flattening
        dummy_input = torch.zeros(1, *self.get_input_resolution())
        with torch.no_grad():
            out = self.avgpool(self.maxpool(self.bn1(self.conv1(dummy_input))))
            penultimate_shape = out.shape
        return penultimate_shape

def train_prepare(net, prm):
    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    net.train_setup(prm)
    return net, device

def get_input_shape(input_size):
    # Match input size to CIFAR-10 (32x32 RGB channels-first)
    # This is the shape of the input tensor fed into the model
    return (3, 32, 32) if isinstance(input_size, int) else (32, 32, 3)

def build_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm = dict(lr=0.01, momentum=0.9)  # Default parameters
    net, device = train_prepare(net, prm)
    return net