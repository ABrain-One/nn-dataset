import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — derive from in_shape
        self.num_classes = out_shape[0]  # number of target classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.2)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=self.dropout),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=self.dropout),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, prm, train_data, device):
    model.train_setup(prm)
    model.to(device)
    epoch_loss = []
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
        epoch_loss.append(loss.item())
    return sum(epoch_loss) / len(epoch_loss)

def train(args, model, train_data, device):
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    avg_loss = train_loop(model, prm, train_data, device)
    return model

def get_input_shape(args):
    return (3, 32, 32)  # channels-first (C, H, W) format compatible with torch.nn.Conv2d input

def get_out_shape(args):
    return (10,)

def synthesize_dataset(args):
    return None  # no synthetic dataset; use CIFAR-10 only

def get_equivalent_channels_per_layer(channels_in, channels_out):
    # For compatibility with existing networks, ensure each layer's output channels <= input channels * 2
    return min(channels_in * 2, channels_out)

def get_equivalent_params(in_shape, out_shape, prm):
    in_channels = in_shape[1]  # channels-first (C, H, W)
    num_classes = out_shape[0]

    # Design a dummy model to calculate equivalent parameters
    class EquivalentModel(nn.Module):
        def __init__(self, in_channels, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(p=0.2),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(p=0.2)
            )
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((6, 6)),
                nn.Flatten(),
                nn.Linear(64 * 6 * 6, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(1024, num_classes)
            )

        def forward(self, x):
            return self.classifier(self.features(x))

        def train_setup(self, prm):
            self.to(args.device)
            self.criteria = nn.CrossEntropyLoss().to(args.device)
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=prm.get('lr', 0.01),
                momentum=prm.get('momentum', 0.9)
            )

        def count_params(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    dummy_model = EquivalentModel(in_channels, num_classes)
    return dummy_model.count_params()

def run_training_loop(model, args, train_data):
    return train_loop(model, args.prm, train_data, args.device)

def train_with_prm(args, train_data):
    in_shape = get_input_shape(args)
    out_shape = get_out_shape(args)

    model = Net(in_shape, out_shape, args.prm, args.device)
    run_training_loop(model, args, train_data)
    return model

def train_with_synthetic(args, train_data, synthetic_data):
    in_shape = get_input_shape(args)
    out_shape = get_out_shape(args)

    model = Net(in_shape, out_shape, args.prm, args.device)
    train_data = train_data + synthetic_data
    run_training_loop(model, args, train_data)
    return model

def train_with_prm_and_synthetic(args, train_data, synthetic_data):
    in_shape = get_input_shape(args)
    out_shape = get_out_shape(args)

    model = Net(in_shape, out_shape, args.prm, args.device)
    total_train_data = train_data + synthetic_data
    run_training_loop(model, args, total_train_data)
    return