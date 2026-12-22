import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive channels from input shape
        num_classes = out_shape[0]  # number of classes for classification
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.2)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        if val_data:
            model.eval()
            with torch.no_grad():
                for inputs, labels in val_data:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    accuracy = (predicted == labels).sum().item() / labels.size(0)
                    break  # use the first batch's accuracy
    return model.count_params()

def run(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    train_data = [(torch.randn(in_shape), torch.randint(0, 10, (in_shape[0],))) for _ in range(10)]
    val_data = None
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    target_params = 500000
    try:
        params = train_validate_model(net, train_data, val_data, prm)
        while params > target_params:
            for child_name, child_module in net.features.named_children():
                if isinstance(child_module, nn.Conv2d):
                    child_module.kernel_size = (child_module.kernel_size[0] - 2, child_module.kernel_size[1] - 2)
                    child_module.in_channels //= 2
                    child_module.out_channels //= 2
                    child_module.weight.data.normal_(0, 1)
                    break  # reduce kernel size and channels and continue with the next layer
            params = train_validate_model(net, train_data, val_data, prm)
    except RuntimeError:
        print("Failed to converge with the initial architecture.")
        return None
    return params