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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_prob = prm.get('dropout', 0.3)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(6 * 6 * 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes)
        )

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        in_channels = 32
        layers += [
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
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
            lr=self.learning_rate,
            momentum=self.momentum,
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

def configure_optimizers(model, prm):
    learning_rate = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0005)

def get_dropout(prm):
    return prm.get('dropout', 0.3)

def get_class_weights(num_classes):
    class_weights = torch.tensor([1.0] * num_classes)
    return class_weights.float()

def get_criterion(num_classes, class_weights):
    return nn.CrossEntropyLoss(weight=class_weights)

def get_scheduler(optimizer, prm):
    scheduler_step_size = prm.get('scheduler_step_size', 2)
    scheduler_gamma = prm.get('scheduler_gamma', 0.7)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.device = device
    model.to(device)
    optimizer = configure_optimizers(model, prm)
    criterion = get_criterion(model.num_classes, get_class_weights(model.num_classes))
    scheduler = get_scheduler(optimizer, prm)
    return model, optimizer, criterion, scheduler

def learn(model, train_data, prm):
    model, optimizer, criterion, scheduler = train_setup(model, prm)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
    return model

def get_model_complexity_info(model, input_size):
    flops = torchvision.models.get_model_complexity_info(model, input_size, as_strings=False, print_per_layer_stat=False)[1]
    params_cnt = model.count_params()
    return flops, params_cnt

def make_model_efficient(model, input_size, prm):
    flops, params_cnt = get_model_complexity_info(model, input_size)
    total_flops = flops / 1e6
    max_flops = 25.0
    max_params = 500000
    if total_flops > max_flops:
        pruning_ratio = (total_flops - max_flops) / total_flops
        pruning_ratio = min(pruning_ratio, 0.5)
        pruned_params = int(params_cnt * pruning_ratio)
        pruned_flops = total_flops * pruning_ratio
        model = prune_model(model, pruned_params, pruned_flops, input_size, prm)
    return model

def prune_model(model, target_params, target_flops, input_size, prm):
    flops, params_cnt = get_model_complexity_info(model, input_size)
    total_flops = flops / 1e6
    target_params = min(target_params, params_cnt)
    total_flops = flops / 1e6
    target_flops = target_flops * 1e6
    pruning_ratio = (total_flops - target_flops) / total_flops
    pruning_ratio = min(pruning_ratio, 0.5)
    pruned_params = int(params_cnt * pruning_ratio)
    pruned_flops = total_flops * pruning_ratio
    prune_ratio = pruned_params / params_cnt
    prune_ratio = min(prune_ratio, 0.99)
    pruning_ratio = prune_ratio / (1 - prune_ratio)
    model = apply_pruning(model, pruning_ratio)
    model = apply_global_pruning(model, target_params, target_flops, input_size, prm)
    model = apply_channel_pruning(model, target_params, target_flops, input_size, prm)
    return model

def apply_pruning(model, prune_ratio):
    for module in model.modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            prune.l1_