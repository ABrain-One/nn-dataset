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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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
            self.optimizer.step()

def check_shape(in_shape, prm, device):
    net = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    return next(net.parameters()).shape

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0005)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_max_params():
    return 500000

def analyze_dataset(dataset, rank):
    return len(dataset)

def select_train_data(dataset, rank):
    return dataset[rank]

def run_training_loop(train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    model.learn(train_data)
    return model

def train_on_dataset(dataset, prm):
    # Generate train_data for the current rank (subset of the dataset)
    rank = 0
    train_data = select_train_data(dataset, rank)
    # Run training loop
    return run_training_loop(train_data, prm)

def main(dataset, prm):
    # Analyze dataset to understand its size
    dataset_size = analyze_dataset(dataset, rank=0)
    # Set up learning rate based on dataset size and available parameters
    prm['lr'] = get_learning_rate(prm) * dataset_size / get_max_params()
    # Train the model on the dataset
    model = train_on_dataset(dataset, prm)
    # Evaluate the trained model's accuracy
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in dataset:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return accuracy

# Entry point for the script
if __name__ == '__main__':
    # Example dataset (dummy data for the purpose of this script)
    dataset = [(torch.randn(100, 3, 32, 32), torch.randint(0, 10, (100,))) for _ in range(10)]
    # Example parameter dictionary
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005, 'dropout': 0.2}
    # Run the main function with the provided dataset and parameters
    accuracy = main(dataset, prm)
    print(f'Model accuracy: {accuracy:.4f}')