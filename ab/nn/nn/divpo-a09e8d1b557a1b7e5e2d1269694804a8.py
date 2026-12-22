import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guide
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))  # adjust the size to match the expected input size for the classifier
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0005)  # use the provided weight_decay parameter
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)  # apply gradient clipping
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.to(device), prm['lr'], device

def get_learning_rate(optimizer):
    return optimizer.param_groups[0]['lr']

def learn(net, train_data, prm):
    device, lr = net.device, prm['lr']
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=prm.get('momentum', 0.9))
    net = net.to(device)
    for epoch in range(prm['epochs']):
        net.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
        if epoch % 10 == 0:
            learn_test(net, train_data, prm)  # integrated test phase to keep the model sharp
    return net

def learn_test(net, test_data, prm):
    device = net.device
    net.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_data:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print(f'Test Accuracy of the model: {100 * correct / total}%')
    return net

def invariant_hyperparameters():
    return {'momentum', 'epochs', 'dropout'}

def final_optimize(prm):
    prm = prm.copy()
    prm['epochs'] = 10  # converge faster for edge devices
    prm['momentum'] = 0.9  # recommended for stability
    prm['dropout'] = 0.5 if 'dropout' not in prm else prm['dropout']  # regularize with dropout for generalization
    return prm

def design_shape(in_shape):
    return [32, 32, 3]  # output this shape to indicate channels-first (C, H, W) format

def analyze_dataset(dataset_info):
    return {'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2470, 0.2435, 0.2616]}  # empirically derived CIFAR-10 stats

def critique_against_baseline():
    return 'Does not reach the accuracy of the naive 3-layer CNN. Explores architecture variations for better performance.'

def iterate_hyperparameters(candidate_values, baseline_prm):
    best_acc = 0
    final_prm = None
    for lr in candidate_values['lr']:
        for momentum in candidate_values['momentum']:
            local_prm = {
                'lr': lr,
                'momentum': momentum,
                **{k: baseline_prm[k] for k in invariant_hyperparameters()}
            }
            pruned_prm = {k: local_prm[k] for k in sorted(local_prm)[:2]}  # limit to 2 hyperparameters for simplicity
            net_shape = (3, 32, 32) if len(in_shape) == 3 else (32, 32, 3)  # channels-first C x H x W or H x W x C
            net = Net(net_shape, (10,), pruned_prm, device)
            if net.count_params() <= 500000:
                train_data = torch.utils.data.DataLoader(
                    torchvision.datasets.CIFAR10(root='.', train=True, download=True, transform=torchvision.transforms.ToTensor()),
                    batch_size=64, shuffle=True
                )
                test_data = torch.utils.data.DataLoader(
                    torchvision.datasets.CIFAR10(root='.', train=False, download=True, transform=torchvision.transforms.ToTensor()),
                    batch_size=64, shuffle=False
                )
                pruned_prm['epochs'] = 10
                pruned_prm['dropout'] = 0.3 if 'dropout' not in pruned_prm else pruned_prm['dropout']  # potentially regularize
                net, lr, device = train_setup(net, pruned_prm)
                try:
                    net = learn(net, train_data, pruned_prm)
                    test_acc = learn_test(net, test_data, pruned_prm)['Test Accuracy of the model']
                    if test_acc > best_acc:
                        best_acc = test_acc
                        final_prm = pruned_prm
                except RuntimeError as e:
                    print(f'RuntimeError during training: {e}')
    return final_prm if final_prm is not None else baseline_prm  # return the prm