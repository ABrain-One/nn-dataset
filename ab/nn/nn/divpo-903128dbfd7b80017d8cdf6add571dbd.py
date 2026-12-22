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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparams(in_shape, out_shape, prm):
    base_lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    dropout = prm.get('dropout', 0.5)
    best_loss = float('inf')
    best_prm = None

    for lr in [base_lr * 0.9]:
        for momentum_val in [momentum * 0.9]:
            for dropout_val in [dropout * 0.9, dropout]:
                for weight_decay_val in [weight_decay * 0.9, weight_decay]:
                    prm_copy = prm.copy()
                    prm_copy['lr'] = lr
                    prm_copy['momentum'] = momentum_val
                    prm_copy['weight_decay'] = weight_decay_val
                    prm_copy['dropout'] = dropout_val
                    model = Net(in_shape, out_shape, prm_copy, torch.device('cpu'))
                    params = count_params(model)
                    if params <= 500000:
                        loss = 0
                        try:
                            with torch.no_grad():
                                data_loader = torch.utils.data.DataLoader(
                                    torch.randn(5, *in_shape),
                                    batch_size=5,
                                    num_workers=0
                                )
                                model.learn(data_loader)
                                loss = sum(p.abs().sum() for p in model.parameters() if p.requires_grad)
                        except RuntimeError:
                            loss = float('inf')
                        if loss < best_loss:
                            best_loss = loss
                            best_prm = prm_copy
    return best_prm

def main():
    prm = {'lr': 0.02, 'momentum': 0.8, 'weight_decay': 0.0003, 'dropout': 0.4}
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)
    best_prm = get_best_hyperparams(in_shape, out_shape, prm)
    print(best_prm)
    model = Net(in_shape, out_shape, best_prm, torch.device('cpu'))
    print(f'Total params: {count_params(model)}')

if __name__ == "__main__":
    main()