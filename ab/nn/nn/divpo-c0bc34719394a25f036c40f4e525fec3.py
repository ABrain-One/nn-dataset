import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride)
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
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, padding=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=0.5)
        )
        self.classifier = nn.Linear(256 * 6 * 6, self.num_classes)
        
        self._set_training_props(prm)
    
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
        self.criterion = nn.CrossEntropyLoss().to(self.device)
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _set_training_props(self, prm):
        for p in self.features.parameters():
            p.requires_grad = True
        for p in self.classifier.parameters():
            p.requires_grad = True
        self.dropout_rate = prm.get('dropout', 0.5)
    
    def __add_block__(self, name, module):
        setattr(self, name, module)

    def __str__(self):
        return self.__class__.__name__ + '(' + \
            ', '.join([str(mod) for mod in self._modules.values()]) + ')'
    
    def __repr__(self):
        return self.__str__()

def check_shape(shape):
    assert isinstance(shape, (list, tuple)), "shape must be a list or tuple"
    assert len(shape) == 3, "shape must be a list or tuple of length 3"
    assert shape[0] > 0 and shape[1] > 0 and shape[2] > 0, "invalid image shape"

def get_model(model_config):
    check_shape(model_config['in_shape'])
    model_config['in_shape'] = model_config['in_shape'][1:]  # remove batch size

    model = Net(
        in_shape=model_config['in_shape'],
        out_shape=model_config['out_shape'],
        prm=model_config['prm'],
        device=model_config['device']
    )
    model._set_training_props(model_config['prm'])

    # Total parameters
    params = 0
    for p in model.parameters():
        params += p.numel()
    assert params <= 500000, "Total parameters must be <= 500000"

    return model