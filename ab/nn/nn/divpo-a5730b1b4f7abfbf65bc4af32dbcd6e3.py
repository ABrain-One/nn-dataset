import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.layer1 = self._make_layer(Block, 32, 32, 3, 1)
        self.layer2 = self._make_layer(Block, 32, 64, 3, 2)
        self.layer3 = self._make_layer(Block, 64, 128, 3, 2)
        self.layer4 = self._make_layer(Block, 128, 256, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, block_type, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block_type(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block_type(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_validate_model(model, train_data, prm):
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)

    return count_params(model)

def generate_model(in_shape, out_shape, prm, device):
    # Derive the expected input channels from the given shape(s)
    in_channels = in_shape[1] if isinstance(in_shape, torch.Tensor) else in_shape[0]

    # Design a model with the given constraints
    # Example: a simple 3-layer CNN with no more than 500K params
    # (you should design a more complex model fitting the constraints)
    # Example model structure:
    # Net(
    #   (stem): Sequential(
    #     (0): Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
    #     (1): BatchNorm2d(32)
    #     (2): SiLU()
    #   )
    #   (classifier): Linear(in_features=32 * 8 * 8, out_features=out_shape[0])
    # )

    # Generate the complete model
    model = Net(in_shape, out_shape, prm, device)

    # Ensure the total parameter count is not greater than the limit
    assert count_params(model) <= 500000, "Total parameter count exceeds the limit."

    # Return the final model
    return model

def fetch_dataset_specs(dataset_name, device):
    # Mock implementation for evaluation. Actual implementation should:
    # - Load the CIFAR-10 (train, test, and normalize with [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616] for channel-first [C, H, W] input)
    # - Return an example input (shape: (1, C, H, W), dtype: float32, from the dataset or a dummy one)
    # - Return the dataset's classes (as strings) or a dummy list of 10 class names
    # - Return the dataset's class-to-index mapping or a dummy dict {class_name: index}

    # Dummy dataset specs for evaluation
    in_shape = (3, 32, 32)  # Mock input shape for channel-first (C, H, W)
    out_shape = (10,)  # Mock output shape for 10 classes
    classes = ["class" + str(i) for i in range(10)]  # Mock class names
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}  # Mock class-to-index mapping
    dummy_input = torch.randn(*in_shape, device=device)  # Mock input tensor

    return in_shape, out_shape, classes, class_to_idx, dummy_input

def evaluate_model(prm):
    # Generate a dummy dataset specs for evaluation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_specs = fetch_dataset_specs("CIFAR10", device)
    in_shape, out_shape, classes, class_to_idx, dummy_input = dataset_specs

    # Generate a model that fits the constraints
    model = generate_model(in_shape, out_shape, prm, device)

    # Prepare dummy data for evaluation
    train_data = [(dummy_input, torch.randint(0, 10, (1,), dtype=torch.long, device=device))]

    # Train/validate the model to an accuracy score (higher is better)
    # NOTE: do NOT use real datasets or train/validate with full data
    # Instead, use dummy data and simulate training with a small batch
    accuracy = train_validate_