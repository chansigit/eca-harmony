# Slimmed from brisc/cyutils.pyx: only NumaBuffer is needed by Harmony

from cpython.buffer cimport PyBuffer_FillInfo
from .cyutils cimport numa_allocate, numa_free


cdef class NumaBuffer:
    """
    Zeroed memory from `numa_allocate()`, exposed via the buffer protocol so
    `numa_zeros()` in utils.py can wrap it in a NumPy array without copying.
    The memory is freed when the last array referencing it is deleted.
    """
    cdef void* pointer
    cdef size_t num_bytes

    def __cinit__(self, const size_t num_bytes, const unsigned num_threads):
        self.pointer = numa_allocate(num_bytes, num_threads)
        self.num_bytes = num_bytes

    def __dealloc__(self):
        if self.pointer != NULL:
            numa_free(self.pointer, self.num_bytes)

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        PyBuffer_FillInfo(buffer, self, self.pointer, self.num_bytes, 0, flags)
