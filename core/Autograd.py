from core.Tensor import Tensor
from abc import ABC , abstractmethod
import numpy as np
class Function(ABC):
    
    @abstractmethod
    def apply(self, grad_ouput):
        pass
        
     
    def __init__(self, *tensors):
        self.saved_tensors = tensors
        self.next_functions = []
        
        for t in tensors:
            if isinstance(t, Tensor) and t.requires_grad:
                if getattr(t, '_grad_fn', None) is not None:
                    self.next_functions.append(t._grad_fn)
                
            
    
    
class AddBackward(Function):
    
        
    def apply(self , grad_output):
        a , b = self.saved_tensors
        grad_a, grad_b = None, None
        
        if isinstance(a , Tensor) and a.requires_grad:
            grad_a = grad_output
        if isinstance( b, Tensor) and b.requires_grad:
            grad_b = grad_output
            
        return grad_a , grad_b

class SubBackward(Function):
    
    def apply(self , grad_output):
        # a-b
        # grad_ouput is like incoming gradients
        a , b = self.saved_tensors
        grad_a , grad_b = None , None
        
        if isinstance(a, Tensor) and a.requires_grad:
            grad_a = grad_output
        if isinstance(b , Tensor) and b.requires_grad:
            grad_b = -1*grad_output
            
        return grad_a  , grad_b
    
    
class MulBackward(Function):
    
    def apply(self , grad_output):
        a , b = self.saved_tensors
        grad_a , grad_b = None , None
    
        if isinstance(a , Tensor) and a.requires_grad:
            grad_a = b * grad_output
            
        if isinstance(b , Tensor) and b.requires_grad:
            grad_b = a * grad_output
            
        return grad_a , grad_b

class DivBackward(Function):
    
    def apply(self, grad_output):
        # a / b
        a , b = self.saved_tensors
        grad_a , grad_b = None , None
        
        if isinstance(a, Tensor) and a.requires_grad:
            grad_a = grad_output / b          # 1/b * grad_output
            
        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = -a / (b * b) * grad_output   # -a/b² * grad_output
            
        return grad_a , grad_b
        
class MatmulBackward(Function):
    
    def apply(self , grad_outputs):
        a, b = self.saved_tensors
        
        grad_a , grad_b = None , None 
        
        if isinstance(a , Tensor) and a.requires_grad:
            grad_a = np.matmul(grad_outputs , b.data.T)
            
        if isinstance(b, Tensor) and b.requires_grad:
            grad_b = np.matmul(a.data.T ,grad_outputs)
            
        return grad_a , grad_b
        
    
        
        
        