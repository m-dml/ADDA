from adda.system.state import State
from tensordict import TensorDict
from torch import Tensor


class LinearDynamics:
    """This class implements a linear time stepping operator compatible with the call signature of dynamics functions
    used by the da-tools package.

    Instances of this class act as functions that take inputs x, dt, dynamic_inputs and static_inputs.
    """

    def __init__(self, operator: Tensor):
        """Initialize linear dynamics.

        Args:
            operator (Tensor): Matrix describing linear dynamics. Rows are outputs, columns are inputs.
        """
        assert operator.ndim == 2 and operator.shape[-2] == operator.shape[-1], "operator must be a square matrix"
        self.operator = operator

    def __call__(self, x: State, dt: float, dynamic_inputs: State = None, static_inputs: State = None):
        """Call linear dynamics time stepping function.

        Args:
            x (State): state object with a single field "x"
            dt (float): time step, ignored as dynamics are the same for each time step.
            dynamic_inputs (State): ignored.
            static_inputs (State): ignored.

        Returns:
            State: updated system state
        """
        key = list(x.fields.keys())[0]
        v = x.fields[key]
        s = v.shape
        v = v.reshape(s[0] * s[1], -1, 1)
        new_fields = TensorDict({key: (self.operator @ v).reshape(s)}, batch_size=x.fields.batch_size)
        output = State(new_fields, time_axis=x.time_axis + dt)
        return output
