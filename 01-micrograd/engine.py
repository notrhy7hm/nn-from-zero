import math


class Value:
    def __init__(self, value, _children=(), _op=''):
        self.data = value
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data **(other-1)) * out.grad
        out._backward = _backward

        return out
    

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out
    
    def sigmoid(self):
        if self.data >= 0:
            return 1 / (1 + (-self).exp())
        
        e = self.exp()
        return e / (1 + e)
    
    def tanh(self):
        return 2 * (2 * self).sigmoid() - 1
    
    def leaky_relu(self, alpha = 0.01):
        return self if self.data > 0 else alpha * self
    
    def elu(self, alpha=1.0):
        return(self if self.data > 0 else alpha * (self.exp() - 1))
    
    def softplus(self):
        if self.data > 0:
            return self + (1 + (-self).exp()).log()

        return (1 + self.exp()).log()
    
    def silu(self):
        return self * self.sigmoid()
    
    def gelu(self):
        c = math.sqrt(2 / math.pi)

        return 0.5 * self * (1 + (c * (self + 0.044715 * self**3)).tanh())

    def mish(self):
        return self * self.softplus().tanh()

    def softsign(self):
        return self / (1 + abs(self))
    
    @staticmethod
    def softmax(values):
        values = list(values)

        m = max(x.data for x in values)

        exps = [(x - m).exp() for x in values]
        denominator = sum(exps)

        return [e / denominator for e in exps]
    
    @staticmethod
    def log_softmax(values):
        values = list(values)

        m = max(x.data for x in values)

        shifted = [x - m for x in values]
        log_sum = sum(x.exp() for x in shifted).log()

        return [x - log_sum for x in shifted]


    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self):
        return self * -1
    
    def __radd__(self, other):
        return self + other
    
    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)
    
    def __rmul__(self, other):
        return self * other
    
    def __truediv__(self, other):
        return self * other**-1
    
    def __rtruediv__(self, other):
        return other * self**-1
    
    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), 'log')

        def _backward():
            self.grad += (1 / self.data) * out.grad

        out._backward = _backward
        return out

    def sin(self):
        out = Value(math.sin(self.data), (self,), 'sin')

        def _backward():
            self.grad += math.cos(self.data) * out.grad

        out._backward = _backward
        return out

    def cos(self):
        out = Value(math.cos(self.data), (self,), 'cos')

        def _backward():
            self.grad -= math.sin(self.data) * out.grad 

        out._backward = _backward
        return out

    def __abs__(self):
        out = Value(abs(self.data), (self,), 'abs')

        def _backward():
            sign = int(self.data > 0) - int(self.data < 0)
            self.grad += sign * out.grad

        out._backward = _backward
        return out

    def square(self):
        return self**2

    def sqrt(self):
        return self**0.5
    
    def reciprocal(self):
        return self**-1
    
    def tan(self):
        return self.sin() / self.cos()
    
    def log2(self):
        return self.log() / math.log(2)

    def log10(self):
        return self.log() / math.log(10)
    
    def maximum(self, other):
        return other + (self - other).relu()
    
    def minimum(self, other):
        return self - (self - other).relu()
    
    def clamp(self, min_value, max_value):
        return self.maximum(min_value).minimum(max_value)

