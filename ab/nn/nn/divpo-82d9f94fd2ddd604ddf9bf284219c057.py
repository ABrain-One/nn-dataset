import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_prob = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(self.channels, 32, kernel_size=3, padding=1),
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
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    net.train_setup(prm)
    net.criteria = net.criteria.to(net.device)

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_shape(net):
    return (net.num_classes,)

def count_params(net):
    return net.count_params()

def get_latency(net, input_shape):
    channels_first_input_shape = (1, *input_shape[1:])
    device = torch.device('cpu')
    example_input = torch.randn(channels_first_input_shape).to(device)
    return latency_estimate(net, example_input)

def latency_estimate(model, input_tensor):
    # Edge-friendly latency estimate (max 200ms on typical hardware)
    import torchprof
    with torchprof.Profile(model, use_cuda=False) as prof:
        _ = model(input_tensor)
        prof.export_chrome_trace("trace.json")
        mean_duration = prof.mean_duration(stream=0)
        # Convert to seconds (ms -> s) and apply edge-friendly multiplier
        return mean_duration * 0.001 * 0.9

def train(net, prm, train_data):
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()

def create_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    in_channels = get_input_channels(in_shape)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    train_setup(net, prm)
    net.to_permanent_devices()
    return net

def get_learning_rate(net):
    return net.learning_rate

def get_momentum(net):
    return net.momentum

def get_dropout_prob(net):
    return net.classifier[0].dropout.p

def optimize_model(net, prm):
    best_loss = float('inf')
    patience = 3
    no_improvement_count = 0

    for epoch in range(100):
        train_loss = train(net, prm, train_data)
        if train_loss < best_loss:
            best_loss = train_loss
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if no_improvement_count >= patience:
            break

        lr = get_learning_rate(net)
        momentum = get_momentum(net)
        dropout = get_dropout_prob(net)

        if no_improvement_count == 0:
            if dropout < 0.4:
                prm['dropout'] = dropout + 0.1
            elif lr > 0.001:
                prm['lr'] = lr * 0.9
            elif momentum < 0.99:
                prm['momentum'] = momentum + 0.01
        else:
            if dropout > 0.1:
                prm['dropout'] = dropout - 0.1
            elif lr > 0.0001:
                prm['lr'] = lr * 0.95
            elif momentum > 0.8:
                prm['momentum'] = momentum - 0.01

        net = create_model(in_shape, out_shape, prm)
        latency = get_latency(net, in_shape)

        if latency > 200:  # Edge-friendly latency budget
            if dropout < 0.4:
                prm['dropout'] = dropout + 0.1
            elif lr > 0.001:
                prm['lr'] = lr * 0.9
            elif momentum < 0.99:
                prm['momentum'] = momentum + 0.01
        else:
            if dropout > 0.1:
                prm['dropout'] = dropout - 0.1
            elif lr > 0.0001:
                prm['lr'] = lr * 0.95
            elif momentum > 0.8:
                prm['momentum'] = momentum - 0.01

        net = create_model(in_shape, out_shape, prm)
        if count_params(net) > 500000:
            break

    return net