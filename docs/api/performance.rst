Performance
===========

.. currentmodule:: torchspin

Optional ``torch.compile`` of the inner kernels and thread/process budgets
for running torchspin on many cores.  See also "Running on a workstation" on
the :doc:`/index` page and the threads section of :doc:`/pitfalls`.

Compiled kernels
----------------

The main steps of :func:`pepper` and its gradients run in a small C extension
when it is installed, and in PyTorch otherwise, with the same results.  See
"Compiled kernels" in :doc:`/installation` for how to check and how to switch it
off (``TORCHSPIN_NATIVE=0``).  It needs no settings and is independent of the
``torch.compile`` functions below.

Compilation with torch.compile
------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   maybe_compile
   set_compile_enabled
   is_compile_available

Threads and processes
---------------------

Thread and process budgets live in the :mod:`torchspin.parallel` submodule.
