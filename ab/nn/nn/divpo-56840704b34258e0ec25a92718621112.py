import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(512, self.num_classes)
        
        self._set_training_attrs(prm)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _set_training_attrs(self, prm):
        self.on_epoch = True
        self.best_accuracy = 0

    def __str__(self):
        return self.__class__.__name__ + '(' + \
            'features=' + str(self.features) + \
            ', classifier=' + str(self.classifier) + ')'

def check_trace_support(m):
  if isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
    return '__trace_support__'
  return m

def validate_model(m):
  if isinstance(m, Block):
    assert m.act is not None
    assert m.bn is not None
    assert m.conv is not None
  elif isinstance(m, nn.Sequential):
    for c in m: validate_model(c)
  elif check_trace_support(m) == '__trace_support__':
    assert '__trace_support__' in str(m)
  else:
    assert isinstance(m, nn.Linear)

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    validate_model(model)
    return model

def check_shape(s):
  assert isinstance(s, (list, tuple))

def validate_shape(s):
  assert len(s) in (2, 4)
  assert isinstance(s[0], (int, torch.Tensor))
  if len(s) == 2 and not isinstance(s[0], torch.Tensor):
    assert isinstance(s[1], (int, torch.Tensor))

def create_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    validate_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device)
    assert isinstance(model, nn.Module)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}