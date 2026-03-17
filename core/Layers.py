import numpy as np
from core.Tensor import Tensor
XAVIER_SCALE_FACTOR  = 1.0

class Layer:
    """
    Base class for all neural network layers.

    All layers should inherit from this class and implement:
    - forward(x): Compute layer output
    - parameters(): Return list of trainable parameters

    The __call__ method is provided to make layers callable.
    """

    def forward(self, x):
        """
        Forward pass through the layer.

        Args:
            x: Input tensor

        Returns:
            Output tensor after transformation
        """
        raise NotImplementedError("Subclasses must implement forward()")

    def __call__(self, x, *args, **kwargs):
        """Allow layer to be called like a function."""
        return self.forward(x, *args, **kwargs)

    def parameters(self):
        """
        Return list of trainable parameters.

        Returns:
            List of Tensor objects (weights and biases)
        """
        return []  # Base class has no parameters

    def __repr__(self):
        """String representation of the layer."""
        return f"{self.__class__.__name__}()"
    

class Linear(Layer):

    def __init__(self , in_features , out_features , bias = True):
        self.in_features = in_features
        self.out_features = out_features
        
        
        scale = np.sqrt(XAVIER_SCALE_FACTOR / in_features)
        weight_data = np.random.randn(in_features, out_features) * scale
        self.weight = Tensor(weight_data, requires_grad=True)
        
        if bias:
            bias_data = np.zeros(out_features)
            self.bias = Tensor(bias_data, requires_grad = True)
        else:
            self.bias = None
            
    
    def forward(self, X):
        output = X.matmul(self.weight)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
        
    def parameters(self):
        params = [self.weight]
        
        if self.bias is not None:
            params.append(self.bias)
        
        return params
    
    
    def __repr__(self):
        bias_str = f", bias={self.bias is not None}"
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}{bias_str})"
        
        
class Dropout(Layer):
    
    
    def __init__(self , p = 0.5):
        # P is the probablity of zeroing out the neurons
        if not 0.0 <= p <= 1.0 :
            raise ValueError(f"Dropout probability must be between {0} and {1.0}, got {p}")
        
        self.p = p
        
    
    def forward(self, X , training = True):
        
        if not training or self.p == 0:
            return X
        
        if self.p == 1:
            return Tensor(np.zeros_like(X.data))
        
        # keep probablity 
        keep_prob = 1.0 - self.p
        
        mask = np.random.random(X.data.shape) < keep_prob
        
        mask_tensor = Tensor(mask.astype(np.float32))
        
        scale = Tensor(np.array(1/keep_prob))
        
        output = scale * mask_tensor * X
        
        return output
    
    
    def __call__(self , X , training = True):
        return self.forward(X , training)
    
    def parameters(self):
        return []
    
    def __repr__(self):
        return f"Dropout(p={self.p})"
            
            
            
class Sequential():
    """
        Container that chains layers together sequentially.

        After you understand explicit layer composition, Sequential provides
        a convenient way to bundle layers together.

        Example:
            >>> model = Sequential(
            ...     Linear(784, 128),
            ...     ReLU(),
            ...     Linear(128, 10)
            ... )
            >>> output = model(input_tensor)
            >>> params = model.parameters()  # All parameters from all layers
    """
        
        
    def __init__(self, *layers):
        if len(layers) == 1 and isinstance(layers[0] , (list, tuple)):
            self.layers = list(layers[0])
        else:
            self.layers = list(layers)
        
    def forward(self , X):
        for layer in self.layers:
            X = layer.forward(X)  
        return X
        
    def __call__(self , X):
        return self.forward(X)
        
    def parameters(self):
        params = []
            
        for layer in self.layers:
            params.extend(layer.parameters())
                
        return params
        
    def __repr__(self):
        layer_reprs = ", ".join(repr(layer) for layer in self.layers)
        return f"Sequential({layer_reprs})"
                
            
            