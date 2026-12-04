
import random
from micrograd.engine import Value


class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []


class Neuron(Module):

    def __init__(self, nin, nonlin=True, activation=Value.relu):
        self.w = [
            Value(random.uniform(-1, 1))
            for _ in range(nin)
        ]
        self.b = Value(0)
        self.nonlin = nonlin
        self.activation = activation

    def __call__(self, x):
        act = sum(
            (wi * xi for wi, xi in zip(self.w, x)),
            self.b
        )

        if self.nonlin and self.activation is not None:
            return self.activation(act)

        return act

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        name = (
            self.activation.__name__
            if self.nonlin and self.activation is not None
            else "Linear"
        )

        return f"{name}Neuron({len(self.w)})"


class Layer(Module):

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [
            Neuron(nin, **kwargs)
            for _ in range(nout)
        ]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [
            p
            for n in self.neurons
            for p in n.parameters()
        ]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):

    def __init__(self, nin, nouts, activations=None):
        sz = [nin] + nouts

        if activations is None:
            activations = (
                [Value.relu] * (len(nouts) - 1) + [None]
                if nouts else []
            )

        if len(activations) != len(nouts):
            raise ValueError(
                "Each layer must have an activation specified"
            )

        self.layers = [
            Layer(
                sz[i],
                sz[i + 1],
                nonlin=activations[i] is not None,
                activation=activations[i]
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            if isinstance(x, Value):
                x = [x]

            x = layer(x)

        return x

    def parameters(self):
        return [
            p
            for layer in self.layers
            for p in layer.parameters()
        ]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
