import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_valid_split(dataset, prm):
    return dataset.split(prm.get('val_split', 0.2))

def learn_and_infer(net, train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    train_dataset = train_data.dataset
    valid_dataset = train_valid_split(train_dataset, prm)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=prm.get('batch_size', 32), shuffle=False)
    
    for epoch in range(prm.get('epochs', 10)):
        net.learn(train_loader)
        valid_loss = validate(net, valid_loader, device)
        print(f'Epoch {epoch+1}, Validation Loss: {valid_loss}')
    
    # Infer on a dummy input
    dummy_input = torch.randn(1, *net.in_channels, 32, 32)
    dummy_input = dummy_input.to(device)
    with torch.no_grad():
        output = net(dummy_input)
    return output

def validate(net, data_loader, device):
    net.eval()
    total_loss = 0
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = net(data)
            loss = nn.CrossEntropyLoss()(output, target)
            total_loss += loss.item()
    return total_loss / len(data_loader)

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

def make_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    assert model.count_params() <= 500000, 'Total parameter count exceeds limit'
    return model

def analyze_dataset_channel_count(in_shape):
    # This is the only part where we can hardcode channel count
    return in_shape[1]

def run_data_pipeline(dataset, prm):
    # This part is allowed to use dataset.shape or dataset.channels, not both
    in_shape = dataset.shape
    in_channels = analyze_dataset_channel_count(in_shape)
    out_shape = (dataset.num_classes,)
    model = make_model((in_channels, 32, 32), out_shape, prm)
    train_data = torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    learn_and_infer(model, train_data, prm)
    return model