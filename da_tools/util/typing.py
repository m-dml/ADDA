from typing import List, Union

from tensordict import TensorDict
from torch import Tensor

State = Union[Tensor, TensorDict]
ListOfStates = List[State]
ObservationSet = Union[ListOfStates, Tensor]
