import torch
'''
        (3, 5)
       [
                [0.4655, 0.8303, 0.9608, 0.9656, 0.6840],
                [0.2583, 0.2198, 0.9334, 0.2995, 0.1722],
                [0.1573, 0.6860, 0.1327, 0.7284, 0.6811],
        ]
        
        (3,)
        [
            .99, .92, .89
        ]
        
        (3, 1)
        [
            [.99],
            [.92],
            [.89]
        ]
'''
def softmax(x: torch.Tensor, i: int) -> torch.Tensor:
    mx = torch.amax(x, i, True)
    
    exp_everything = torch.exp(x - mx)
    simon_sum = torch.sum(exp_everything, i, True)
    
    return exp_everything / simon_sum
    
    
    
    
    
    
    
    
    

    