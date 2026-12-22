import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.block1 = Block(16, 32)
        self.block2 = Block(32, 64)
        self.block3 = Block(64, 128)
        self.block4 = Block(128, 256)
        self.block5 = Block(256, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))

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
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_trace(model, x, prm):
    model.eval()
    model = torch.jit.trace(model, x)
    model.train()
    return True

def check_script(model, x, prm):
    model.eval()
    model = torch.jit.script(model)
    model.train()
    return True

def check_fwd(model, x, prm):
    model.train()
    model(x)
    return True

def check_train(model, x, prm):
    model.train()
    model(x)
    return True

def check_deploy(model, x, prm):
    model.eval()
    model(x)
    return True

def check_deploy_script(model, x, prm):
    model.eval()
    model = torch.jit.script(model)
    model(x)
    return True

def check_train_fwd(model, x, prm):
    model.train()
    model(x)
    return True

def check_train_trace(model, x, prm):
    model.train()
    model = torch.jit.trace(model, x)
    model(x)
    return True

def check_train_deploy(model, x, prm):
    model.train()
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)
    model.eval()
    model(x)
    return True

def check_train_deploy_script(model, x, prm):
    model.train()
    model = torch.jit.script(model)