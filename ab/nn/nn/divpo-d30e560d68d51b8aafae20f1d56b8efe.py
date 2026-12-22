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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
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
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )
        
        self.to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self.configure_optimizer(prm)
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = self.criterion
        self.optimizer = self.configure_optimizer(prm)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def configure_optimizer(self, prm):
        return torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0001)
        )

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparameters(train_data, prm_space, device):
    best_params = None
    best_acc = 0.0
    
    for learning_rate in [0.01, 0.001]:
        for momentum in [0.9, 0.8]:
            for weight_decay in [0.0001, 0.0]:
                for dropout in [0.2, 0.3]:
                    if not prm_space.contains({'lr': learning_rate, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout}):
                        continue
                    
                    model = Net(
                        in_shape=train_data.dataset.data.shape[1:],
                        out_shape=(train_data.dataset.num_classes,),
                        prm={'lr': learning_rate, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout},
                        device=device
                    )
                    
                    if count_params(model) <= 500000:
                        train_loader = torch.utils.data.DataLoader(train_data.dataset, batch_size=64, shuffle=True)
                        model.learn(train_loader)
                        accuracy = evaluate(model, train_loader, device)
                        
                        if accuracy > best_acc:
                            best_acc = accuracy
                            best_params = {'lr': learning_rate, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout}
    
    return best_params

def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def run_training(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)
    num_classes = 10
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True), batch_size=64, shuffle=True)
    test_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True), batch_size=64, shuffle=False)
    model_prm_space = torch.nn.parameter.ParameterDict({
        'lr': torch.nn.parameter.Parameter(torch.tensor([0.01, 0.001])),
        'momentum': torch.nn.parameter.Parameter(torch.tensor([0.9, 0.8])),
        'weight_decay': torch.nn.parameter.Parameter(torch.tensor([0.0001, 0.0])),
        'dropout': torch.nn.parameter.Parameter(torch.tensor([0.2, 0.3]))
    })
    
    best_params = get_best_hyperparameters(train_data, model_prm_space, device)
    model = Net(in_shape, (num_classes,), best_params, device)
    train_loader = torch.utils.data.DataLoader(train_data.dataset, batch_size=64, shuffle=True)
    model.learn(train_loader)
    test_accuracy = evaluate(model, test_data, device)
    return model, test_accuracy

def train(prm):
    model, test_accuracy = run_training(prm)
    return model.state_dict(), test_accuracy