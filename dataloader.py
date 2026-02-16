import torch
from torch.utils.data import Dataset, DataLoader

class DataSet(Dataset):
    def __init__(self, X, y):
        #converting numpy arrays into float32 tensors
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)

    def __getitem__(self, id):
        return self.X[id],self.y[id]

def get_data_loader(dataset, batch_size, shuffle=True):
    # crearting pytroch dataloader
    return DataLoader(dataset,batch_size,shuffle)