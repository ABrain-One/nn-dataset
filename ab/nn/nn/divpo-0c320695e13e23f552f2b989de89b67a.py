import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(1024, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, train_data, prm):
    model.train_setup(prm)
    for inputs, labels in train_data:
        model.learn([(inputs, labels)])
    return model.count_params()

def closest_int_ratio(ratio, max_ratio=5.0):
    for i in range(1, int(max_ratio * 2) + 1):
        for j in range(1, int(max_ratio) + 1):
            if abs(ratio - (i / j)) < 1e-3:
                return i, j
    return 1, 1

def get_input_shape(in_channels, height, width, channels_last=False):
    if channels_last:
        return [height, width, in_channels]
    return [in_channels, height, width]

def generate_name():
    return 'SimpleConv'

def get_best_channels(height, width, within_bounds, prm):
    min_channels = 8
    max_channels = 32
    best_params = {'channels': 0, 'params': 0}

    for channels in range(min_channels, max_channels + 1):
        in_shape = get_input_shape(channels, height, width, channels_last=False)
        model = Net(in_shape, out_shape=[10], prm=prm, device='cpu')
        params = train_loop(model, within_bounds, prm)

        if params > best_params['params']:
            best_params = {'channels': channels, 'params': params}

    return best_params['channels']

def make_model(in_shape, out_shape, prm):
    height, width = in_shape[1], in_shape[2]
    channels_last = len(in_shape) == 4
    channels = get_best_channels(height, width, within_bounds=[(in_shape[1:4], out_shape)], prm=prm)
    in_channels = channels if channels_last else in_shape[0]
    input_size = (height, width) if channels_last else (width, height)
    ratio_i, ratio_j = closest_int_ratio(height / width)

    if channels_last:
        in_shape = [ratio_i, ratio_j, in_shape[3]]
    else:
        in_shape = [in_channels, ratio_i, ratio_j]

    model_name = generate_name()
    model_class = globals()[model_name]
    model_kwargs = {
        'in_shape': in_shape,
        'out_shape': out_shape,
        'prm': prm,
        'input_size': input_size
    }

    model = model_class(**model_kwargs)
    prm['dropout'] = 0.2 if 'dropout' not in prm else prm['dropout']
    total_params = train_loop(model, within_bounds=[(in_shape, out_shape)], prm=prm)

    return model, total_params

def run():
    in_shape = [3, 32, 32]
    out_shape = [10]
    prm = {'lr': 0.01, 'momentum': 0.9}
    model, _ = make_model(in_shape, out_shape, prm)
    return model