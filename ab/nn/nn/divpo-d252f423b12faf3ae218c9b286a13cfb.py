import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.dropout1(x)
        x = self.layer1(x)
        x = self.maxpool1(x)
        x = self.layer2(x)
        x = self.maxpool2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

def R4(in_shape, layer_rep, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else 3
    layer_rep = layer_rep.to_dict()
    args_dict = {'in_channels': in_channels, 'out_channels': layer_rep['out_channels']}
    if 'kernel_size' in layer_rep: args_dict['kernel_size'] = layer_rep['kernel_size']
    if 'stride' in layer_rep: args_dict['stride'] = layer_rep['stride']
    if 'padding' in layer_rep: args_dict['padding'] = layer_rep['padding']
    layer_class = globals()[layer_rep['type']]
    return layer_class(**args_dict)

def trainable_params(model):
    return {n for n, _ in model.named_parameters()}

def build_model(in_shape, out_shape, prm):
    in_shape = (3, 32, 32) if len(in_shape) == 2 else in_shape
    self_name = f'self_{id(self) if self else "top"}'
    params = {self_name: {'in_channels': in_shape[1], 'out_channels': 32, 'kernel_size': 3, 'stride': 1, 'padding': 1}}
    while len(params) <= 500000:
        layer_name = f'{len(params)}'
        layer_type = 'Conv2d' if layer_name in params[self_name] else 'MaxPool2d'
        layer_rep = {'type': layer_type, 'out_channels': params[layer_name]['out_channels'] * 2}
        if layer_type == 'Conv2d':
            params[layer_name] = {**params[self_name], **layer_rep}
            params[layer_name]['out_channels'] = min(params[layer_name]['out_channels'], 512)
        else:
            params[layer_name] = {'type': 'MaxPool2d', 'kernel_size': 2}
        params[self_name] = R4(in_shape, layer_rep, prm)
        in_shape = (in_shape[0], params[layer_name]['out_channels'],
                    in_shape[2] // params[layer_name]['kernel_size'] if layer_type == 'MaxPool2d' else in_shape[2],
                    in_shape[3] // params[layer_name]['kernel_size'] if layer_type == 'MaxPool2d' else in_shape[3])
    in_channels = params[list(params.keys())[-1]]['out_channels']
    net_cls = Net if id(Net) not in {id(o) for o in globals().values() if isinstance(o, nn.Module)} else nn.Module
    args = (in_shape, out_shape, prm, prm.get('device', torch.device('cpu')))
    model = net_cls(*args)
    model.load_state_dict({n.replace('layer.', ''): p for n, p in model.state_dict().items() if n in params[self_name] and n not in trainable_params(model)})
    return model

def get_unique_words(text):
    words = text.split()
    return set(words)

def analyze_text_structure(text):
    word_set = get_unique_words(text)
    word_lengths = [len(word) for word in word_set]
    avg_word_length = sum(word_lengths) / len(word_lengths)
    return avg_word_length, len(word_set)

def unique_words_in_structure(text_structure):
    unique_words = set()
    for text in text_structure:
        unique_words.update(get_unique_words(text))
    return len(unique_words)

def process_structure_for_model(text_structure):
    avg_word_lengths = []
    unique_word_counts = []
    
    for text in text_structure:
        avg_length, unique_word_count = analyze_text_structure(text)
        avg_word_lengths.append(avg_length)
        unique_word_counts.append(unique_word_count)
    
    unique_words_in_structure_value = unique_words_in_structure(text_structure)
    
    return {
        'avg_word_length': sum(avg_word_lengths) / len(avg_word_lengths) if avg_word_lengths else 0,
        'unique_word_count': sum(unique_word_counts) / len(unique_word_counts) if unique_word_counts else 0,
        'unique_words_in_structure': unique_words_in_structure_value
    }

def create_text_structure(base_text, word_list, repeat_list):
    text_structure = []
    for i, repeat in enumerate(repeat_list):
        new_text = ''
        for word in word_list:
            new_text += word + ' '