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
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Dummy forward pass to determine input resolution
        example_input = torch.zeros((1, self.conv1.in_channels, 32, 32), device=self.device)
        with torch.no_grad():
            dummy_output = self.conv1(example_input)
        return dummy_output.shape[2:]

    def get_output_shape(self):
        # Dummy forward pass to determine output shape
        example_input = torch.zeros((1, self.conv1.out_channels, 32, 32), device=self.device)
        with torch.no_grad():
            dummy_output = self.forward(example_input)
        return dummy_output.shape

    def get_structure(self):
        return [(n, k) for n, k in self.named_children()]

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def train_validate_model(model, prm, device, train_data, val_data):
    model.train_setup(prm)
    for epoch in range(1, 11):
        model.learn(train_data)
        correct = 0
        total = 0
        with torch.no_grad():
            for data in val_data:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch}: Accuracy {correct / total}')
    return model

def get_best_hyperparameters(trial_results, prm):
    best_acc = 0
    best_hp = None
    for hp, acc in trial_results:
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
    return best_hp if best_hp else prm

def generate_unique_model_name(prefix, model_id):
    return f"{prefix}_lr{model_id}_momentum{model_id}_wd{model_id}"

def run(in_shape, out_shape, prm, device):
    best_hp = get_best_hyperparameters(
        [(hp, 0.8) for hp in supported_hyperparameters()],
        prm
    )
    model_id = 0
    model_name = generate_unique_model_name("edge_model", model_id)
    while model_name in torch.cuda.get_device_properties(device).name:
        model_id += 1
        model_name = generate_unique_model_name("edge_model", model_id)

    model = Net(in_shape, out_shape, best_hp, device)
    if model.count_params() > 500000:
        print("Total params exceed limit.")
        return None

    model.to(device)
    train_data = [torch.rand(2, *in_shape[1:]).to(device), torch.randint(0, 10, (2,))]
    val_data = [torch.rand(2, *in_shape[1:]).to(device), torch.randint(0, 10, (2,))]
    model = train_validate_model(model, best_hp, device, train_data, val_data)
    return model

def get_model_name(model):
    return next(model.parameters()).get_device().type

def get_model_complexity_parameters(model):
    if not model:
        return 0, 0, 0
    return model.get_input_resolution(), model.get_output_shape(), model.count_params()

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_structure(model):
    return model.get_structure()

def train_setup(model, prm, device):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def get_best_hyperparameters(trial_results, prm):
    best_acc = 0
    best_hp = None
    for hp, acc in trial_results:
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
    return best_hp if best_hp else prm

def generate_unique_model_name(prefix, model_id):
    return f"{prefix}_lr{model_id}_momentum{model_id}_wd{model_id}"

def create_in_out_shapes(input_size):
    C, H, W = input_size
    return (torch.Size([C, H, W]), torch.Size([10]))

def create_dataset(dataset_path, transform):
    return torchvision.datasets.CIFAR10(dataset_path, train=True, download=True, transform=transform)

def get_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def create_dataloader(dataset, batch_size):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = get_device()
    input_size