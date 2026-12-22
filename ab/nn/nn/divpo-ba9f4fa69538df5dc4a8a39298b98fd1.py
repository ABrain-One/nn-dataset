import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_workspace_size(model, input_shape):
    input_tensor = torch.rand(*input_shape)
    tmp_model = torch.nn.Sequential(model)
    torch.cuda.reset_max_memory_allocated()
    with torch.no_grad():
        tmp_model(input_tensor)
    workspace_size = torch.cuda.max_memory_allocated()
    return workspace_size

def check_workspace(model, input_shape, limit):
    workspace_size = get_workspace_size(model, input_shape)
    return workspace_size <= limit

def prm_with_updated_hyperparameters(prm, model, input_shape):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.5)
    updated_prm = {
        'lr': lr,
        'momentum': momentum,
        'dropout': dropout
    }
    return updated_prm

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn_until_convergence(model, train_data, prm):
    model, device = train_setup(model, prm)
    input_shape = (1, 3, 32, 32)
    limit = 1e9  # Large limit to ensure convergence
    for epoch in range(10):
        model.learn(train_data)
        if check_workspace(model, input_shape, limit):
            return model
        prm = prm_with_updated_hyperparameters(prm, model, input_shape)
        model.train_setup(prm)
    return model

def target():
    prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5}
    in_shape = (3, 32, 32)
    out_shape = (10,)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_data = [torch.randn(10, *in_shape), torch.randint(0, 10, (10,))]
    model = learn_until_convergence(model, train_data, prm)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}