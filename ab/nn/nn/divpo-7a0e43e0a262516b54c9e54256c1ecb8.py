import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_error(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    inputs = torch.randn(*in_shape)
    try:
        outputs = model(inputs)
        assert outputs.shape[0] == in_shape[0], 'Batch size mismatch'
        assert outputs.shape[1] == out_shape[0], 'Class count mismatch'
    except Exception as e:
        print(f'Error in Net: {e}')
        raise

def prune_params(model, max_params):
    model_params = list(model.parameters())
    param_count = sum(p.numel() for p in model_params)
    while param_count > max_params:
        for param in model_params:
            if param.requires_grad and param.grad is not None:
                param_norm = param.grad.abs().sum()
                param_scale = param_norm / max(param_norm.item(), 1e-8)
                param.data.mul_(1 - 0.01 * param_scale.item())
                param.grad.data.mul_(1 - 0.01 * param_scale.item())
        param_count = sum(p.numel() for p in model_params)
    return model

def train_setup(model, prm):
    model.train_setup(prm)

def get_model(in_shape, out_shape, prm):
    check_error(in_shape, out_shape, prm)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model = prune_params(model, max_params=500000)
    train_setup(model, prm)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}