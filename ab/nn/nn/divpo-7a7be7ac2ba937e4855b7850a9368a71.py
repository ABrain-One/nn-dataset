import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(in_shape):
    # Adhere to the overridden guidance: use (batch, channels, height, width)
    return (in_shape[0], in_shape[1], 32, 32)

def analyze_data(train_data):
    # CIFAR-10 (32x32 RGB, channels-first C x H x W)
    for data, _ in train_data:
        if data.ndim == 4 and data.shape[1] == 3 and data.shape[2] == 32 and data.shape[3] == 32:
            return True
    return False

def train_setup(model, prm):
    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    model.train_setup(prm)
    return model, device

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def validate_data(data_item):
    # Expect (batch, channels, height, width) for CIFAR-10 (C x H x W)
    return isinstance(data_item, tuple) and len(data_item) == 2 and isinstance(data_item[0], torch.Tensor) and data_item[0].ndim == 4 and data_item[0].shape[1] == 3

def process_data(data_item, prm):
    if not validate_data(data_item):
        raise ValueError("Expected a data tuple of (batch, channels, height, width) for CIFAR-10 (C x H x W)")
    return data_item

def get_model_complexity_info(model, input_size):
    input_tensor = torch.zeros(input_size)
    macs, params = profile(model, inputs=(input_tensor,))
    return {'macs': macs, 'params': params}

def profile(model, inputs):
    # This function is a placeholder and should be replaced with a proper profiling implementation
    # It should return the number of multiply-accumulate (MAC) operations and the number of parameters in the model
    # For example, you could use torchinfo.profile to get these metrics
    # Example usage:
    # import torchinfo
    # macs, params = torchinfo.profile(model, inputs=inputs, verbose=False)
    # return macs.total, params.total
    raise NotImplementedError("profile() function is not implemented")