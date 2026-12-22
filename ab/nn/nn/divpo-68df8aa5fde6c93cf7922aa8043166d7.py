import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.features = self._make_layers([
            32, 64, 'M', 64, 128, 'M', 128, 256, 'M',
            256, 512, 'M', 512, 512, 512, 'M'
        ])
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layers(self, cfg):
        layers = []
        in_channels = self.in_channels
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [Block(in_channels, x)]
                in_channels = x
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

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

# This block is REQUIRED for correctness and will be run to compile your model with the given input shape.
# ALL of the code given above MUST be valid and COMPLETE (no '...' or missing code).
# Any layers or hyperparamters NOT used MUST NOT be part of the output definition below.
# The output of this block should be the result of calling .cuda() on your Net instantiated with all hyperparameters.
# For example, if your class is called Net and all hyperparameters are passed, correct result is "net = Net(in_shape, out_shape, prm, device).cuda()"
# The resulting model SHOULD be exactly the same with the hyperparameter 'momentum' being True or False.
# The resulting model's total parameter count MUST NOT exceed 500000.
# The model SHOULD be edge-friendly according to modern best practices (no topk, no SyncBatchNorm, no FPGroups, no GroupNorm, no AType).
# The model SHOULD be smaller at the end of block after the given width budget is applied (total params MUST NOT exceed 500000).
# The model SHOULD be compact and as close to the given size as possible.
# NO extra analysis or print statements of any kind (only the model itself is required).

def train_setup(prm):
    pass

def learn(train_data):
    pass

def target_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(in_shape, out_shape, prm, device)
    for param in model.parameters():
        param.requires_grad = True
    model.train_setup(prm)
    return model.cuda()

def supported_hyperparameters():
    return {'lr', 'momentum'}