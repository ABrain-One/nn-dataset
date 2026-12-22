import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive from in_shape
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.build(in_shape, out_shape, prm)

    def build(self, in_shape, out_shape, prm):
        self.features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.avgpool,
            nn.Flatten(),
            self.dropout,
            self.fc1,
            self.relu,
            self.dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            self.fc2,
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def get_train_batch(dataset, batch_size):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

def train(net, prm, epochs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                 transform=torchvision.transforms.ToTensor())
    net.train_setup(prm)
    for epoch in range(epochs):
        for inputs, labels in get_train_batch(train_dataset, prm.get('batch_size', 32)):
            inputs, labels = inputs.to(device), labels.to(device)
            net.learn((inputs, labels))
        if (epoch + 1) % 5 == 0:
            torch.save(net.state_dict(), f'model_epoch_{epoch + 1}.pth')

def run(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm_copy = prm.copy()
    prm_copy.pop('lr', None)
    prm_copy.pop('momentum', None)
    train_param_space = {k: prm_copy[k] for k in ['batch_size', 'dropout'] if k in prm_copy}
    pruned_prm = {k: prm[k] for k in prm if k not in ['lr', 'momentum', 'batch_size', 'dropout']}
    total_params = sum(p.numel() for p in net.parameters())
    final_params = max(min(total_params, 500000), total_params - (total_params - 500000) * prm.get('budget', 1.0))

    train(net, prm, 1)
    prev_size = total_params
    for size in sorted(train_param_space['batch_size']):
        net_copy = Net(in_shape, out_shape, prm, device=torch.device('cpu')).to(torch.device('cpu'))
        net_copy.load_state_dict(net.state_dict())
        net_copy.train()
        total_params = sum(p.numel() for p in net_copy.parameters())
        if total_params <= final_params:
            prev_size = size
        else:
            break
        net._set_name(f'Net-{prev_size}')
        net = net_copy
        pruned_prm.update({'batch_size': size})
        train(net, prm, 1)
        total_params = sum(p.numel() for p in net.parameters())

    if total_params < final_params:
        for dropout in sorted(train_param_space['dropout']):
            net_copy = Net(in_shape, out_shape, prm, device=torch.device('cpu')).to(torch.device('cpu'))
            net_copy.load_state_dict(net.state_dict())
            net_copy.train()
            total_params = sum(p.numel() for p in net_copy.parameters())
            if total_params <= final_params:
                prev_dropout = dropout
            else:
                break
            net._set_name(f'Net-{prev_dropout}')
            net = net_copy
            pruned_prm.update({'dropout': dropout})
            train(net, prm, 1)
            total_params = sum(p.numel() for p in net.parameters())

    return net, pruned_prm