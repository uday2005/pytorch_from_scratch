import numpy as np



class Tensor:
    def __init__(self, data , requires_grad= False):
        
        """These are the core attributes of the Tensor Data structure"""
        self.data = np.array(data , dtype=np.float32)
        self.shape = self.data.shape
        self.size = self.data.size
        self.dtype = self.data.dtype
        self.requires_grad = requires_grad
        self.grad = None # What will be filled during backward 
        self._grad_fn = None # By what operations does that tensor is made 
        
        
    def __repr__(self):
        """String representation of tensor for debugging."""
        return f"Tensor(data={self.data}, shape={self.shape})"
    
    def __str__(self):
        """Human-readable string representation."""
        return f"Tensor({self.data})"
    
    def numpy(self):
        """Return the underlying NumPy array."""
        return self.data
    
    def __add__(self , other):
        if isinstance(other , Tensor):
            return Tensor(self.data + other.data)
        else:
            return Tensor(self.data + other)
        
    def __sub__(self, other):
        if isinstance(other , Tensor):
            return Tensor(self.data - other.data)
        else:
            return Tensor(self.data - other)
        
    def __mul__(self, other):
        if isinstance(other , Tensor):
            return Tensor(self.data * other.data)
        else:
            return Tensor(self.data * other)
        
    def __truediv__(self , other):
        if isinstance(other, Tensor):
            return Tensor(self.data / other.data)
        else:
            return Tensor(self.data / other)
        
    def matmul(self , other):
        if isinstance(other , Tensor):
            return Tensor(np.matmul(self.data,other.data))
        else:
            return Tensor(np.matmul(self.data , other))
        
    def __matmul__(self, other):
        """Enable @ operator for matrix multiplication."""
        return self.matmul(other)
    
    def __getitem__(self , key):
        result_data = self.data[key]
        
        if not isinstance(result_data , np.ndarray):
            result_data = np.array(result_data)

        return Tensor(result_data)

    def __radd__(self , other):
        return Tensor(other + self.data)
    
    def __rsub__(self , other):
        return Tensor(other - self.data)
    
    def __rmul__(self , other):
        return Tensor(other * self.data)
    
    def __neg__(self):
        return Tensor(-self.data)
    
    def __abs__(self):
        return Tensor(np.abs(self.data))
    
    
    def reshape(self , *shape):
        
        if len(shape) == 1 and isinstance(shape[0] , (tuple, list)):
            new_shape = tuple(shape[0])
        else:
            new_shape = shape
            
        
        if -1 in new_shape:
            if new_shape.count(-1) > 1:
                raise ValueError("Can only be specify one unknown dimension witth -1")
            
            known_size = 1
            unknown_idx = new_shape.index(-1)
            for i , dim in enumerate(new_shape):
                if i != unknown_idx:
                    known_size *= dim
                    
            unknown_dim = self.size // known_size
            
            new_shape = list(new_shape)
            new_shape[unknown_idx] = unknown_dim
            new_shape = tuple(new_shape)
            
            if np.prod(new_shape) != self.size:
                target_size = int(np.prod(new_shape))
                raise ValueError(f"Total elements must match: {self.size} ≠ {target_size}")
            
        reshaped_data = np.reshape(self.data, new_shape)
        return Tensor(reshaped_data)
    
    def transpose(self , dim0 = None , dim1 = None):
        
        if dim0 is None and dim1 is None:
            if len(self.shape) < 2:
                return Tensor(self.data.copy())
            else:
                axes = list(range(len(self.shape)))
                axes[-2] , axes[-1] = axes[-1] , axes[-2]
                transposed_data = np.transpose(self.data , axes)
        else:
            if dim0 is None or dim1 is None:
                raise ValueError("Both dim0 and dim1 must be specified")
            axes = list(range(len(self.shape)))
            axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
            transposed_data = np.transpose(self.data, axes)
        return Tensor(transposed_data)
    
    def sum(self, axis=None, keepdims=False):
        result = np.sum(self.data, axis=axis, keepdims=keepdims)
        return Tensor(result)
    
    def mean(self, axis=None, keepdims=False):
        result = np.mean(self.data, axis=axis, keepdims=keepdims)
        return Tensor(result)

    def max(self, axis=None, keepdims=False):
        result = np.max(self.data, axis=axis, keepdims=keepdims)
        return Tensor(result)
        