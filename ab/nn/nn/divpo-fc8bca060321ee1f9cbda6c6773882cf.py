import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]
        layers += [Block(32) for _ in range(2)]
        layers += [
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        in_channels = 32
        layers += [
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        layers += [Block(64) for _ in range(2)]
        layers += [
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        self._last_channels = 64
        return nn.Sequential(*layers)

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_pruning_strategies():
        return {'dim', 'out-channels'}

    def supported_distillation_styles():
        return {'label', 'soft'}

    def supported_knowledge_distillation():
        return {'label', 'soft'}

    def supported_knowledge_distillation_strategies():
        return {'label', 'soft'}

    def supported_quantization_strategies():
        return {'weight-int', 'activation-int'}

    def supported_attention_mechanisms():
        return {'additive', 'scaled-dot-product', 'dot-product'}

    def supported_attention_patterns():
        return {'sequence', 'image'}

    def supported_pooling_strategies():
        return {'adaptive', 'fixed', 'global'}

    def supported_adaptive_pooling_sizes():
        return {'6x6', '7x7', '8x8', '9x9'}

    def supported_normalization_layers():
        return {'batchnorm', 'layernorm'}

    def supported_activations():
        return {'relu', 'sigmoid', 'tanh'}

    def supported_initializers():
        return {'kaiming', 'uniform', 'normal'}

    def supported_regularizers():
        return {'l1', 'l2'}

    def supported_loss_functions():
        return {'cross-entropy', 'mse', 'bce'}

    def supported_optimizers():
        return {'sgd', 'adam', 'rmsprop'}

    def supported_dropout_strategies():
        return {'sequence', 'feature-map'}

    def supported_loss_reduction_methods():
        return {'mean', 'sum'}

    def supported_padding_strategies():
        return {'same', 'valid'}

    def supported_stride_strategies():
        return {'sequence', 'adaptive'}

    def supported_pooling_types():
        return {'max', 'avg'}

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
            self.optimizer.step()

    def __repr__(self):
        return f'Net(in_channels={self.in_channels}, num_classes={self.num_classes}, learning_rate={self.learning_rate}, momentum={self.momentum})'

class Block_Attn(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.qkv = nn.Conv2d(in_channels, in_channels * 3, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x).reshape(b, c * 3, h * w).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=1)
        attn = self.softmax(q @ k.transpose(1, 2) / (c ** 0.5))
        x = (attn @ v).transpose(1, 2).reshape(b, c, h, w)
        return x