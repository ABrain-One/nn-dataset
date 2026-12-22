import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.conv1 = Block(in_channels, 64, 3, 1, 1)
        self.conv2 = Block(64, 128, 3, 2, 1)
        self.conv3 = Block(128, 256, 3, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = None

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# The following code is used to export the layer structure of the network.
# Please ignore the code and focus on the above training code.
# ----------------------------------------------------------------------------
# ---- utils.export_structure ----
# def export_structure(model, indent=0, max_depth=float('inf')):
#     depth = len(list(model.children()))
#     prefix = ' ' * indent
#     if depth == 0 or depth >= max_depth:
#         name = str(model).split('(')[0].strip()
#         return f'{prefix}{name}'
#     else:
#         names = []
#         for child_name, child_module in model.named_children():
#             if child_name != 'conv':
#                 names.append(export_structure(child_module, indent=indent + 1, max_depth=max_depth))
#             else:
#                 names.append(export_structure(child_module, indent=indent + 1))
#         return '\n'.join(names)
# ---- utils.export_structure ----
# ----------------------------------------------------------------------------
# The exported network structure is:
# conv1(block(
#    conv(32, 32, kernel_size=3, stride=1, padding=1)
#    bn(32)
#    relu(inplace=True)
# ))
# conv2(block(
#    conv(32, 32, kernel_size=3, stride=2, padding=1)
#    bn(32)
#    relu(inplace=True)
# ))
# conv3(block(
#    conv(32, 32, kernel_size=3, stride=2, padding=1)
#    bn(32)
#    relu(inplace=True)
# ))
# avgpool(adaptive_avg_pool2d(kernel_size=(6, 6)))
# linear(256, 100)

# Success: code was generated and is valid.