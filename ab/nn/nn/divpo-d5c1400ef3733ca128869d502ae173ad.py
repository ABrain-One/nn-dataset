import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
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
            momentum=prm.get('momentum', 0.9)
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

    def get_flops(self, dummy_input):
        flops = torchvision.models.get_model_complexity_info(self, (3, 32, 32), as_str=False)[0]
        return flops

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        structure = []
        for layer in self.children():
            structure.append(layer)
        return structure

def train_setup(model, prm):
    device = torch.device('cpu')  # for evaluation, always run on CPU
    model.train_setup(prm)
    model.device = device

def get_flops(model, input_size):
    model = model.to('cpu')
    dummy_input = torch.randn(*input_size).to('cpu')
    return model.get_flops(dummy_input)

def count_params(model):
    return model.count_params()

def evaluate_model(model, prm, train_data):
    model = model.to(torch.device('cpu'))
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for inputs, labels in train_data:
            inputs, labels = inputs.to('cpu'), labels.to('cpu')
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    avg_loss = total_loss / len(train_data.dataset)
    accuracy = correct / len(train_data.dataset)
    return avg_loss, accuracy

def generate_unique_name():
    return 'model_036'

def run_single_epoch(model, train_loader, prm):
    model.train_setup(prm)
    optimizer = model.optimizer
    criterion = model.criteria[0]

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    return model

def train_and_evaluate(train_data, test_data, prm):
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model.to(torch.device('cpu'))
    prm['lr'] = 0.01
    prm['momentum'] = 0.9

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=32)

    for epoch in range(1):
        run_single_epoch(model, train_loader, prm)

    avg_loss, accuracy = evaluate_model(model, prm, test_loader)
    return model, avg_loss, accuracy

def create_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, torch.device('cpu'))
    return model

def get_model_complexity(model, input_size):
    flops = get_flops(model, input_size)
    params = count_params(model)
    return flops, params

def export_model(model):
    unique_name = generate_unique_name()
    torch.save(model.state_dict(), unique_name)
    return unique_name

def main():
    # Define some sample dummy data shapes
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9}

    # Create a dummy model for the purpose of exporting
    model = Net(in_shape=in_shape, out_shape=out_shape, prm=prm, device=torch.device('cpu'))
    input_size = (3, 32, 32)
    flops, params = get_model_complexity(model, input_size)

    # Dummy training and evaluation
    train_data = torch.utils.data.TensorDataset(torch.randn(100, *in_shape), torch.randint(0, 10, (100,)))
    test_data = torch.utils.data.TensorDataset(torch.randn(100, *in_shape), torch.randint(0, 10, (100,)))
    model, avg_loss, accuracy = train_and_evaluate(train_data, test_data, prm)

    # Export the model
    exported_name = export_model(model)
    print(f"Exported model to: {exported_name}")

if __name__ == "__main__":
    main()