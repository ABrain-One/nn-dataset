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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            momentum=prm.get('momentum', 0.9),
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
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_trace_and_export(model, input_tensor):
    assert isinstance(model, nn.Module)
    assert input_tensor.requires_grad, 'input tensor must have requires_grad=True'
    assert input_tensor.is_cuda, 'input tensor must be on CUDA'

    # Tracing
    traceable_model = nn.Sequential(*list(model.children())[:-1])
    traceable_model.eval()
    assert not torch.jit.is_scripting()
    trace_model = torch.jit.trace(traceable_model, input_tensor)
    assert not torch.jit.is_scripting()

    # Export
    tmp_file = '/tmp/trace_module.pt'
    torch.jit.save(trace_model, tmp_file)
    loaded_trace_model = torch.jit.load(tmp_file)
    assert loaded_trace_model(input_tensor).sum().item() > 0

def train_setup(prm):
    device = torch.device('cuda')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    assert model.count_parameters() <= 500000
    check_trace_and_export(model, torch.empty(1, 3, 32, 32, device='cuda').requires_grad_())
    return model

def learn(model, train_data):
    model.learn(train_data)