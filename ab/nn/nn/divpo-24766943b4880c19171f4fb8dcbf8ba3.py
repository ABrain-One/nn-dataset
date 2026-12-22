import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, self.num_classes)
        )
        
        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = self.configure_optimizers(prm)
        
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x
    
    def configure_optimizers(self, prm):
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum, weight_decay=0.0001)
        return optimizer
    
    def train_setup(self, prm):
        self.criteria = self.criteria.to(self.device)
        self.optimizer = self.optimizer
        self.to(self.device)
    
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

    def get_complexity(self):
        return count_params(self)

def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def check_shape_equivalence(in_shape, out_shape):
    if len(in_shape) == 4 and in_shape[1] == 3:
        return True
    if len(in_shape) == 3:
        return in_shape[0] == 3
    return False

def fetch_data(prm):
    dataset_type = prm.get('dataset_type', 'CIFAR10')
    data_path = prm.get('data_path', './data')
    if dataset_type == 'CIFAR10':
        from torchvision.datasets import CIFAR10
        train_dataset = CIFAR10(root=data_path, train=True, download=True)
        test_dataset = CIFAR10(root=data_path, train=False, download=True)
        return train_dataset, test_dataset
    raise ValueError(f"Unsupported dataset type: {dataset_type}")

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def main(prm):
    in_shape = (3, 32, 32) if 'dataset_type' in prm and prm['dataset_type'] == 'CIFAR10' else (32, 3, 32, 32)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    train_data, test_data = fetch_data(prm)
    train_data = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    model, device = train_setup(model, prm)
    model.learn(train_data)
    complexity = model.get_complexity()
    return complexity

if __name__ == '__main__':
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'dropout': 0.5,
        'dataset_type': 'CIFAR10',
        'data_path': './data'
    }
    complexity = main(prm)
    print(f"Total Parameters: {complexity}")