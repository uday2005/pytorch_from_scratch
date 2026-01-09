from py_torch_from_scratch import Tensor
import numpy as np

class Sigmoid:
    def parameters(self):
        return  []

    def forward(self , x:Tensor) -> Tensor:
        z = np.clip(x.data, -500, 500)

        # Use numerically stable sigmoid
        # For positive values: 1 / (1 + exp(-x))
        # For negative values: exp(x) / (1 + exp(x)) = 1 / (1 + exp(-x)) after clipping
        result_data = np.zeros_like(z)

        # Positive values (including zero)
        pos_mask = z >= 0
        result_data[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))

        # Negative values
        neg_mask = z < 0
        exp_z = np.exp(z[neg_mask])
        result_data[neg_mask] = exp_z / (1.0 + exp_z)

        return Tensor(result_data)

    def __call__(self, x:Tensor) -> Tensor :
        return self.forward(x)


    def __backward__(self , grad:Tensor) -> Tensor :
        # will be implemented later during backprop implementation
        pass


class ReLU:
    def parameters(self):
        return []

    def forward(self, x:Tensor) -> Tensor :
        # self.out =  max(0 , x.data)
        # x.data will be like tensor and max is used to compare the tensor so we shoudl use each element wise operations
        self.out = maximum(0 , x.data)
        return Tensor(self.out)

    def __call__(self, x:Tensor) -> Tensor :
        # call is a special magic methods which will allow us to treat the class instance like a function
        return self.forward(x)

    def __backward__(self, grad:Tensor) -> Tensor :
        # will be implemented later during backprop implementation
        pass

class Tanh:
    def parameters(self):
        return []

    def forward(self, data:Tensor) -> Tensor :
        # out  = (np.exp(x.data)-np.exp(-x.data))/(np.exp(x.data)+np.exp(-x.data))
        #If we would have just did this implementation then it can overflow for large number so  using internal numpy imp
        self.out = np.tanh(x.data)
        return Tensor(self.out)

    def __call__(self ,  x:Tensor) -> Tensor :
        return self.forward(x)

    def __backward__(self, grad:Tensor) -> Tensor:
        # will be implemented later during backprop implementation
        pass


class Softmax:
    def parameters(self):
        return []

    def forward(self , x:Tensor) ->  Tensor:
        data = x.data
        max_term = np.max(data , axis= -1, keepdims = True)
        shifted_data =  data - max_term
        exps =  np.exp(shifted_data)
        total = np.sum(exps , axis=-1 , keepdims= True)
        # x.data will be look like [batch_size , classes] so we do axis = -1 to get probablities along classes
        # Lets say we have the [2 ,3 ] -> 2 batch size and 3 classes lets say dog cat flower
        #X.data will be row logits [2.0 1.0 0.1  -> now from raw logits each term will get  exp -> now total -> : [11.1  
        #                           0.5 1.1 2.5]                                                                   16.8]  
        self.out = exps / total
        return Tensor(self.out)

    def __call__(self , x:Tensor) -> Tensor :
        return self.forward(x)

    def __backward__(self , grad:Tensor) -> Tensor :
        # will be implemented later during backprop implementation
        pass



class GeLU:
    def paramters(self):
        return []

    def forward(self, x:Tensor) -> Tensor :
        # [GELU(x) = x * {sigmoid(1.702*x)}] approximate gelu in terms in sigmoid
        sigmoid_part = (1.0 /(1.0+ np.exp(-1.702 * x.data))
        out = x.data * sigmoid_part
        return Tensor(out)

    def __call__(self , x:Tensor) -> Tensor :
        return self.forward(x)

    def __backward__(self , grad: Tensor) -> Tensor :
        # will be implemented later during backprop implementation
        pass







