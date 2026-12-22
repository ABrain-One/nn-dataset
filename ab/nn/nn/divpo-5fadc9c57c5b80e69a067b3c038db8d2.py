import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])  # number of target classes
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Generate a unique model with the given hyperparamter
# The following function should be used to return the model after all layers have been defined
# Don't forget to give your model a descriptive name!
def get_model(in_shape, out_shape, prm):
    device = "cpu"  # Do not modify this line. The device is set for you.
    model = Net(in_shape, out_shape, prm, device)
    # Find the maximum number of channels across the model
    max_channels = max(c for c, *_ in model.named_parameters() if c.startswith('conv'))
    # Find the layer with the maximum number of channels
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d) and layer._get_name() == max_channels:
            # Apply the given multiplier to the out_channels of the layer
            layer.out_channels = int(layer.out_channels * prm.get('channels_multiplier', 1.0))
            break
    # Ensure the total number of parameters is at most 500000
    while next(model.parameters()).numel() > 500000:
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d) and layer.out_channels > 1:
                layer.out_channels //= 2
                break
    name_base = 'conv' + max_channels[-1]  # Example: conv3, conv2, conv2d
    for name, _ in reversed(list(model._named_members(lambda module: isinstance(module, nn.Conv2d), recurse=True))):
        if name.startswith(name_base):
            setattr(model, name, getattr(model, name)[:2])
        if name.startswith(name_base + '_'):
            setattr(model, name, getattr(model, name)[:2])
    model_name = name_base + '2'  # Example: conv32, conv22, conv2d2
    setattr(model, model_name, model_name)
    return model.to(device)