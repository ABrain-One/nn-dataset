import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # use 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_volume(shape):
    return shape[0] * shape[1] * shape[2] * shape[3]

def train_volume_limit(volume):
    return volume <= 500000

def select_hyperparameters(prm):
    # Add weight_decay if it's not in prm
    if 'weight_decay' not in prm:
        prm['weight_decay'] = 0.001
    return prm

def prune_hyperparameters(prm):
    # Remove weight_decay if it's not used in the model
    return {k: v for k, v in prm.items() if k == 'weight_decay'}

def design_model(in_shape, out_shape, prm):
    prm = select_hyperparameters(prm)
    prm = prune_hyperparameters(prm)
    device = torch.device('cpu')
    prm['dropout'] = 0.2
    volume = get_volume(in_shape)

    while train_volume_limit(volume):
        pruned_shapes = []
        for _ in range(2):  # Limit number of pruning attempts
            pruned_shape = None
            for _ in range(3):  # Try 3 times to select a prunable layer
                layer_id = torch.randint(0, len(pruned_shapes), (1,)).item()
                if layer_id not in pruned_shapes:
                    pruned_shape = pruned_shapes[layer_id]
                    break
            if pruned_shape is None:  # No prunable layers left
                break

            pruned_shapes.remove(pruned_shape)
            pruned_shapes.append((pruned_shape[0], pruned_shape[1] // 2, pruned_shape[2], pruned_shape[3] // 2))
            volume = get_volume(in_shape)

        try:
            model = Net(in_shape, out_shape, prm, device)
            volume_limit = 500000
            while volume > volume_limit:
                pruned_layer_id = torch.randint(0, len(pruned_shapes), (1,)).item()
                pruned_shape = pruned_shapes[pruned_layer_id]
                pruned_shapes.remove(pruned_shape)
                in_shape = pruned_shape
                volume = get_volume(in_shape)
            return model
        except Exception as e:
            print(f"Failed to design a model with the given parameters: {e}")
            continue

    print("Failed to design a model within the volume limit.")
    return None

def analyze_dataset(dataset):
    example_input = next(iter(dataset))[0]
    in_shape = example_input.shape
    out_shape = torch.tensor([len(dataset.classes)])
    return in_shape, out_shape

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def main():
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.001}
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
    in_shape, out_shape = analyze_dataset(dataset)
    model = design_model(in_shape, out_shape, prm)
    model, device = train_setup(model, prm)
    train_data = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model.learn(train_data)

if __name__ == "__main__":
    main()