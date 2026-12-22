import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resnet_block = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resnet_block:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        if self.use_resnet_block:
            out = self.conv(x)
            out += self.residual(x)
        else:
            out = self.conv(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1, 6)
        self.layer2 = self._make_layer(32, 64, 3, 2, 6)
        self.layer3 = self._make_layer(64, 128, 3, 2, 6)
        self.layer4 = self._make_layer(128, 256, 3, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.optimizer = None
        self.criteria = None

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            self.optimizer.step()

    def get_complexity(self):
        return self.calculate_flops(self.stem) + self.calculate_flops(self.layer1) + \
               self.calculate_flops(self.layer2) + self.calculate_flops(self.layer3) + \
               self.calculate_flops(self.layer4) + self.calculate_flops(self.classifier)

    def calculate_flops(self, module):
        flops = 0
        for layer in module:
            if isinstance(layer, Block):
                # Assume square kernels and assume stride=1
                kernel_size = layer.conv[0].kernel_size[0]
                filters_in = layer.conv[0].in_channels
                filters_out = layer.conv[3].out_channels
                groups = layer.conv[0].groups
                # https://github.com/miaow1987/depthwise-separable-convolution/blob/master/main.py
                flops += (kernel_size * kernel_size * filters_in * filters_out * groups + filters_out)
            else:
                flops += self.calculate_flops(layer)
        return flops

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_weight_count(self):
        return self.count_parameters()

    def to_deploy(self):
        # Custom ONNX export
        self.eval()
        # Create a dummy input
        dummy_input = torch.randn(1, in_shape[1] if len(in_shape) == 4 else in_shape[0], 32, 32)
        # Export to ONNX
        onnx_path = "model.onnx"
        torch.onnx.export(self, dummy_input, onnx_path, opset_version=11, input_names=["input"], output_names=["output"], dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}})
        # Load the ONNX model
        model_onnx = onnx.load(onnx_path)
        onnx.checker.check_model(model_onnx)
        # Convert to TVM IR
        input_shapes = {"input": [1, in_shape[1] if len(in_shape) == 4 else in_shape[0], 32, 32]}
        mod, params = relay.frontend.from_onnx(model_onnx, shape_dict=input_shapes)
        # Optimize the module
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target="c++", params=params)
        # Return the optimized module and parameters
        return mod, params, lib

    def profile(self, input_shape):
        # warm up
        dummy_input = torch.randn(1, *input_shape[1:])
        self.forward(dummy_input)

        # benchmark
        batch_size = 64
        iterations = 100
        total_time = 0.0
        for _ in range(iterations):
            start_time = time.time()
            self.forward(dummy_input.repeat(batch_size, 1, 1, 1))
            total_time += time.time() - start_time

        avg_time = total_time / iterations
        macs = self.get_complexity() * batch_size
        gflops = macs / (avg_time * 1e9)
        params = self.get_weight