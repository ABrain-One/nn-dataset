import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, depthwise: bool=False):
        super().__init__()
        self.depthwise = depthwise
        if depthwise:
            self.op = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.op = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
    def forward(self, x):
        return self.op(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 128),
            Block(128, 128, depthwise=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256),
            Block(256, 256, depthwise=True),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, out_shape[0])
        
    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()



def verify_train_setup(device, net_class):
    in_shape = (None, 3, 32, 32)
    out_shape = (100, 32)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}

    net = net_class(in_shape=in_shape, out_shape=out_shape, prm=prm, device=device)
    train_data = [torch.empty((10, *in_shape[1:])), torch.empty((10, out_shape[0]))]
    assert not isinstance(net, torch.nn.ModuleDict), 'no module.ModuleDict allowed'
    assert 'module.' not in str(type(net.features)), 'no module.module.Module allowed (nested)'
    assert 'params.nn.' in str(type(net.features)), 'use params.nn.Module or params.Tensor'
    assert 'params.Tensor' in [str(x) for x in net.__dict__.values()], 'no .backward() (no params.Tensor)'
    assert 'nn.LayerNorm' in str(type(Block(3, 3))), 'check: no _c->_d.grad_fn (no grad, no _d.detach())'

    # Make sure it fails when called with wrong input type
    try:
        net(torch.empty(3))
    except TypeError:
        print('Expected TypeError for wrong input types')
        raise

    # Check .train_setup(prm) and .learn(t_d)
    net.train_setup(prm); assert not net.training, 'no net.training=True at .train_setup'
    for x in (train_data[0], 1, 3.3, [3]):
        try:
            net.learn(x)
            print(f'Expected error for invalid input (not torch.Tensor or not train_data)', x)
        except TypeError:
            pass
    print('** Correctly fails on invalid .learn(x) input types')