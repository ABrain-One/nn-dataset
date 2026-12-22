import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.act = nn.GELU()
        self.proj_2 = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        return x + self.proj_2(self.act(self.proj_1(x.mean(dim=[2, 3], keepdim=True))))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            Attention(32),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64),
            Attention(64),
            Block(64),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self._dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Sequential(
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            self._dropout,
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            self._dropout,
            nn.Linear(4096, num_classes),
        )

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_pruning_techniques():
        return {'unstructured_magnitude'}

    def supported_quantization_strategies():
        return {'per_tensor', 'per_channel'}

    def supported_distillation_schemes():
        return {'soft_target', 'hard_label'}

    def supported_knowledge_distillation_losses():
        return {'ce', 'bce', 'mse'}

    def supported_knowledge_distillation_heads():
        return {'conv_1x1', 'conv_3x3', 'no_head'}

    def supported_attention_mechanisms():
        return {'dot_product', 'scaled_dot_product', 'additive', 'multiplicative'}

    def supported_transformer_components():
        return {'positional_encoding', 'segment_embedding', 'attention_heads', 'layer_norm'}

    def supported_tokenization_strategies():
        return {'word_piece', 'bpe', 'unigram', 'char_level'}

    def supported_embedding_strategies():
        return {'random_embedding', 'learnable_embedding', 'positional_embedding'}

    def supported_regularization_techniques():
        return {'l1', 'l2', 'dropout', 'early_stopping', 'data_augmentation'}

    def supported_reduction_strategies():
        return {'mean', 'sum', 'none'}

    def supported_upsampling_strategies():
        return {'nearest', 'bilinear', 'bicubic'}

    def supported_normalization_types():
        return {'batch_norm', 'instance_norm', 'group_norm'}

    def supported_skip_connections():
        return {'residual', 'dense_block', 'dense_skip', 'bottleneck_block'}

    def supported_initialization_strategies():
        return {'kaiming_normal', 'kaiming_uniform', 'xavier_normal', 'xavier_uniform'}

    def supported_pooling_strategies():
        return {'max_pool', 'avg_pool', 'global_avg_pool', 'global_max_pool'}

    def supported_pooling_types():
        return {'adaptive_avg_pool', 'adaptive_max_pool'}

    def supported_pooling_dimensions():
        return {'1d', '2d', '3d'}

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr: float = prm.get('lr', 0.01)
        momentum: float = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum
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

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_activation_functions():
        return {'relu', 'sigmoid', 'tanh', 'softplus', 'softsign'}

    def supported_loss_functions():
        return {'cross_entropy', 'mse_loss', 'bce_loss', 'l1_loss', 'smooth_l1_loss'}

    def supported_padding_strategies():
        return {'same', 'valid', 'reflect'}

    def supported_padding_types():
        return {'constant', 'edge', 'symmetric'}

    def supported_padding_values():
        return {'zeros', 'ones', 'negative_ones', 'random'}

    def supported_padding_dimensions():
        return {'1d', '2d', '3d'}

    def supported_pooling_layers():
        return {'max_pool', 'avg_pool', 'lp_pool'}

    def supported_upsampling_layers():
        return {'nearest', 'bilinear', 'bicubic'}

    def supported_normalization_layers():
        return {'batch_norm', 'instance_norm', 'group_norm'}

    def supported_skip_connection_types():
        return {'residual', 'dense_block', 'dense_skip', 'bottleneck_block'}

    def supported_initialization_methods():
        return {'kaiming_normal', 'kaiming_uniform', 'xavier_normal', 'xavier_uniform'}

    def supported_regularization_layers():
        return {'dropout', 'early_stopping', 'data_augmentation'}