import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1)
        self.layer1 = nn.Sequential(Block(32, 32), Block(32, 32))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2, dilation=2),
            Block(64, 64)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 128)
        )
        self.layer4 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4
    assert shape[1] in {1, 3}

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'  # for compatibility with the evaluation environment
    learn_eps = 1e-6

    learn_coeff = prm.get('learn_coeff', 0.1)
    learn_coeff = min(max(learn_coeff, 0), 1)

    learn_decay = prm.get('learn_decay', 0.9)
    learn_decay = min(max(learn_decay, 0), 1)

    if learn_coeff == 0:
        learn_eps = 0
    if learn_coeff == 1 or learn_decay == 1:
        learn_eps = 1

    in_channels = in_shape[1]
    if in_shape[1] == 1:
        in_channels = 3
    elif in_channels != 3:
        raise ValueError('Invalid channels count: expected 1 or 3, got %d' % in_channels)

    model_size = learn_coeff * learn_decay

    target_params = sum(p.numel() for p in learn_eps.parameters())
    while model_size > target_params:
        model_size *= learn_decay

    class_count = out_shape[0]

    # ---- generate_model() bounds ----
    min_out_channels = 8
    max_out_channels = 256
    min_layers = 2
    max_layers = 5
    # ----

    params_count = 0

    def pick_out_channels(base):
        nonlocal params_count
        ratio = model_size / (params_count + 1)
        for out_channels in reversed(range(min_out_channels, max_out_channels + 1)):
            params = out_channels * out_channels * base
            if params <= ratio * (params_count + 1):
                return out_channels
        return max_out_channels

    def gen_block():
        in_channels = 32
        out_channels = pick_out_channels(64)
        layers = []
        layers += [Block(in_channels, out_channels, kernel_size=3, padding=1)]
        params_count += out_channels * out_channels * 3 + out_channels

        layers_count = pick_out_channels(8)
        for _ in range(min(layers_count, max_layers)):
            out_channels = pick_out_channels(out_channels)
            layers += [Block(in_channels, out_channels, kernel_size=3, padding=1)]
            params_count += out_channels * out_channels * 3 + out_channels
            in_channels = out_channels
        return nn.Sequential(*layers)

    def choose_classifier():
        if model_size <= params_count + class_count * 32 * 6 * 6:
            return 32 * 6 * 6
        return class_count

    def create_model():
        layers = []
        layers += [Block(in_channels, 32, kernel_size=3, padding=1)]
        params_count += 32 * 32 * 3 + 32

        layers += [gen_block()]

        layers += [nn.AdaptiveAvgPool2d((6, 6))]
        layers += [nn.Flatten()]
        layers += [nn.Linear(32 * 6 * 6, choose_classifier())]
        params_count += class_count * 32 * 6 * 6 + class_count

        model = nn.Sequential(*layers)
        model.to(device)
        return model

    model = create_model()
    model.classifier = nn.Linear(model.classifier[-1].in_features, class_count)

    for p in model.parameters():
        p.requires_grad = True

    for _ in range(3):
        model = nn.Sequential(model, gen_block())

    for module in model:
        if isinstance(module, nn.Linear):
            module.in_features = module.in_features // 2 * 3

    for _ in range(2):
        model = nn.Sequential(model, gen_block())

    model = model.to