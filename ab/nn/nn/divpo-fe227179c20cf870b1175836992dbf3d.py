import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        
        self.features = nn.Sequential(
            Block(self.in_channels, 64),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=2),
            Block(256, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512, stride=2),
            Block(512, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self._init_weights()

    def _init_weights(self):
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
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Size and weight restrictions:
def get_parameter_count(model, exclude_bias_and_bn=False):
    param_count = 0
    for layer in model.modules():
        if exclude_bias_and_bn and isinstance(layer, (nn.BatchNorm2d, nn.BatchNorm1d)):
            continue
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
            param_count += layer.weight.nelement()
    return param_count

# Generate model:
def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    target_param_count = get_parameter_count(model)
    while get_parameter_count(model) > target_param_count:
        for layer in model.modules():
            if isinstance(layer, Block):
                if layer.conv.kernel_size[0] > 1:
                    layer.conv.kernel_size = (layer.conv.kernel_size[0] - 1, layer.conv.kernel_size[1])
                if layer.conv.stride[0] > 1:
                    layer.conv.stride = (layer.conv.stride[0] - 1, layer.conv.stride[1])
                if layer.conv.padding[0] < layer.conv.padding[1]:
                    layer.conv.padding = (layer.conv.padding[0] + 1, layer.conv.padding[1])
                break
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}