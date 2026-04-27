"""Direct port of CT-BaB/tensor_storage.py.

Fast managed dynamic-sized tensor storage. Used by ``dataset.py`` to hold
the (x_L, x_U) input-box pool that grows during training-time BaB.

Sourced from α,β-CROWN (BSD 3-Clause); upstream:
``CT-BaB/tensor_storage.py``. No behavioural changes — only the file
location moves; this file is identical to the upstream byte-for-byte.
"""
import torch


class TensorStorage(object):
    """
    Fast managed dynamic sized tensor storage.
    """
    def __init__(self, full_shape, initial_size=1024, switching_size=65536,
                 dtype=None, device='cpu', concat_dim=0):
        if isinstance(full_shape, torch.Tensor):
            data = full_shape
            full_shape = data.shape
        else:
            data = None
        if dtype is None:
            dtype = torch.get_default_dtype()
        self.shape = list(full_shape)
        self.dtype = dtype
        self.device = device
        self.concat_dim = concat_dim
        self.num_used = 0
        self.switching_size = switching_size
        self._storage = self._allocate(initial_size)

        if data is not None:
            self.append(data)

    def _allocate(self, new_size):
        allocate_shape = self.shape.copy()
        allocate_shape[self.concat_dim] = new_size
        if self.device == 'cpu' and torch.cuda.is_available():
            return torch.empty(allocate_shape, dtype=self.dtype,
                               device=self.device, pin_memory=True)
        return torch.empty(allocate_shape, dtype=self.dtype, device=self.device)

    def _get_new_size(self, request_size):
        if self._storage.size(self.concat_dim) < self.switching_size:
            return max(self._storage.size(self.concat_dim) * 2,
                       self.num_used + request_size)
        return self._storage.size(self.concat_dim) + request_size * 32

    @torch.no_grad()
    def append(self, appended_tensor):
        if (self.num_used + appended_tensor.size(self.concat_dim)
                > self._storage.size(self.concat_dim)):
            new_size = self._get_new_size(appended_tensor.size(self.concat_dim))
            new_tensor = self._allocate(new_size)
            new_tensor.narrow(
                dim=self.concat_dim, start=0, length=self.num_used,
            ).copy_(
                self._storage.narrow(
                    dim=self.concat_dim, start=0, length=self.num_used,
                )
            )
            del self._storage
            self._storage = new_tensor
        self._storage.narrow(
            self.concat_dim, self.num_used,
            appended_tensor.size(self.concat_dim),
        ).copy_(appended_tensor)
        self.num_used += appended_tensor.size(self.concat_dim)
        return self

    @torch.no_grad()
    def pop(self, size):
        size = max(min(size, self.num_used), 0)
        ret = self._storage.narrow(
            self.concat_dim, self.num_used - size, size,
        )
        self.num_used -= size
        return ret

    def tensor(self):
        return self._storage.narrow(self.concat_dim, 0, self.num_used)

    def __getattr__(self, attr):
        return getattr(self.tensor(), attr)

    def __getitem__(self, idx):
        return self.tensor()[idx]

    def __len__(self):
        return self.num_used

    def __sub__(self, o):
        return (self._storage.narrow(self.concat_dim, 0, self.num_used)
                - o._storage.narrow(o.concat_dim, 0, o.num_used))
