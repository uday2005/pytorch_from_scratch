from core.Tensor import Tensor
import numpy as np
from abc import ABC , abstractmethod
from typing import Iterator , List  , Tuple

class Dataset(ABC):
    @abstractmethod
    def __len__(self):
        pass
    
    @abstractmethod
    def __getitem__(self , idx : int):
        pass
    

class TensorDataset(Dataset):
    def __init__(self , *tensors):
        self.tensors = list(tensors)
        
    def __len__(self):
        return len(self.tensors[0])
    
    def __getitem__(self, idx):
        ll = []
        for tensor in self.tensors:
            ll.append(tensor[idx])
            
        return tuple(ll)
    
    
class Dataloader:
    
    def __init__(self , dataset , batch_size , shuffle = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        
    def __len__(self):
        return int(np.ceil((len(self.dataset)) / self.batch_size))
    
    def _collate_batch(self, batch: List[Tuple[Tensor, ...]]) -> Tuple[Tensor, ...]:
        
        stacked_tensors = []
        for index in len(batch[0]):
            item = [sample[index].data for sample in batch]
            
            batched_data = np.stack(item , axis=0)
            stacked_tensors.append(Tensor(batched_data))
        return tuple(stacked_tensors)
        
    def __iter__(self) -> Iterator:
        indices = [i for i in range(len(self.dataset))]
        if self.shuffle:
            # np.random.shuffle(self.dataset.data) # it should be still self.datset.tensors[0].data
            # This is wrong as it modifies the dataset permanently
            np.random.shuffle(indices)
            
            
        for i in range (0 , len(indices), self.batch_size):
            batch_indices = indices[i : i + self.batch_size]
            batch = [self.dataset[index] for index in batch_indices]
            
            yield self._collate_batch(batch)
            # yield pauses here and gives one batch to the for loop.
            # Next iteration, it resumes from this point.