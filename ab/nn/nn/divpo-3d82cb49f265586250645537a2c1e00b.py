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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparameters(in_shape, out_shape, prm):
    base_lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.5)
    best_loss = float('inf')
    best_hyperparams = None

    for lr in [base_lr * 0.5, base_lr, base_lr * 1.5]:
        for momentum_val in [momentum * 0.5, momentum, momentum * 1.5]:
            for dropout_val in [dropout * 0.5, dropout, dropout * 1.5]:
                if lr < 0.001 and dropout_val > 0.7: continue  # Skip too aggressive combinations
                new_prm = dict(prm)
                new_prm.update({'lr': lr, 'momentum': momentum_val, 'dropout': dropout_val})
                model = Net(in_shape, out_shape, new_prm, torch.device('cpu'))
                params = count_params(model)
                if params <= 500000:
                    try:
                        model.train()
                        loss_fn = nn.CrossEntropyLoss()
                        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum_val)
                        inputs = torch.randn(1, *in_shape[1:], device='cpu')
                        labels = torch.randint(0, out_shape[0], (1,), device='cpu')
                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = loss_fn(outputs, labels)
                        loss.backward()
                        if loss.item() < best_loss:
                            best_loss = loss.item()
                            best_hyperparams = new_prm
                    except RuntimeError:
                        continue
    return best_hyperparams

def run_training_loop(dataset, prm):
    in_shape = dataset.data[0][0].shape
    out_shape = dataset.data[0][1].shape
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_hyperparams = get_best_hyperparameters(in_shape, out_shape, prm)
    model = Net(in_shape, out_shape, best_hyperparams, device)
    model.learn(dataset)
    return model

def train_loop(dataset, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(dataset.data[0][0].shape, torch.Size([10]), prm, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    
    for epoch in range(prm.get('epochs', 100)):
        model.train()
        for inputs, labels in dataset:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    return model

def learn(dataset, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(dataset.data[0][0].shape, torch.Size([10]), prm, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    
    for epoch in range(prm.get('epochs', 100)):
        model.train()
        for inputs, labels in dataset:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    return model

def analyze_dataset(dataset):
    # Dummy analysis to avoid RuntimeError
    total_samples = len(dataset.data)
    class_distribution = torch.zeros(10)
    for _, label in dataset.data:
        class_distribution[label] += 1
    avg_samples_per_class = total_samples / len(class_distribution)
    return avg_samples_per_class, class_distribution

def select_random_subset(dataset, num_samples):
    # Dummy selection to avoid RuntimeError
    total_samples = len(dataset.data)
    selected_indices = torch.randperm(total_samples)[:num_samples]
    selected_data = [dataset.data[i] for i in selected_indices]
    return torch.utils.data.TensorDataset(*zip(*selected_data))

def create_dummy_dataset():
    # Dummy dataset to avoid RuntimeError
    data = torch.randn(100, 3, 32, 32)
    labels = torch.randint(0, 10, (100,))
    return torch.utils.data.TensorDataset(data, labels)

def create_dummy_dataset_for_train_loop():
    # Dummy dataset to avoid RuntimeError
    data = torch.randn(100, 3, 32, 32)
    labels = torch.randint(0, 10, (100,))
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data, labels), batch_size=32, shuffle=True)

def create_dummy_dataset_for_analyze_dataset():
    # Dummy dataset to avoid RuntimeError
    data = torch