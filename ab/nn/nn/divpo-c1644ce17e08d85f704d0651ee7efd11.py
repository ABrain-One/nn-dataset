import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_workspace_size(model, input_shape):
    input_tensor = torch.zeros(*input_shape, device=model.device)
    with torch.no_grad():
        max_size = 0
        for param in model.parameters():
            max_size = max(max_size, param.nelement() * param.element_size())
        for input_tensor in model.children():
            max_size = max(max_size, torch.jit.trace(model, input_tensor).graph_for(input_tensor).size())
    return max_size

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)
    return model, device

def learn(model, train_data, prm):
    model, device = train_setup(model, prm)
    model.learn(train_data)
    return get_workspace_size(model, (1, 3, 32, 32))

def experimental_learning_rate(prm):
    return prm.get('lr', 0.01)

def analyze_impact_of_batch_size(model, train_data, prm):
    model, device = train_setup(model, prm)
    model.train()
    batch_size = len(train_data.dataset) // 100
    input_shape = (batch_size, 3, 32, 32)
    try:
        learn_time = learn(model, train_data, prm)
    except Exception as e:
        learn_time = float('inf')
    return learn_time

def analyze_impact_of_lr(model, train_data, prm):
    impact = {}
    for lr in [0.01, 0.001, 0.0001]:
        prm_copy = prm.copy()
        prm_copy['lr'] = lr
        impact[lr] = analyze_impact_of_batch_size(model, train_data, prm_copy)
    return impact

def find_best_lr(model, train_data, prm):
    lr_impact = analyze_impact_of_lr(model, train_data, prm)
    best_lr = min(lr_impact, key=lr_impact.get)
    prm['lr'] = best_lr
    return prm

def get_best_hyperparameters(in_shape, out_shape, prm):
    prm = prm.copy()
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=128, shuffle=True)
    prm = find_best_lr(model, train_data, prm)
    prm['dropout'] = 0.2
    return prm

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}

def train_setup(in_shape, out_shape, prm):
    prm = get_best_hyperparameters(in_shape, out_shape, prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model, prm

def final_model(in_shape, out_shape, prm):
    model, _ = train_setup(in_shape, out_shape, prm)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, f"Total params {total_params} exceeds limit of 500000"
    return model

def analyze_impact_of_batch_size(prm):
    # This function is not used in the final model, and is included for completeness
    pass