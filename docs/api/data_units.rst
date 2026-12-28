Data files, units and nuclear data
==================================

.. currentmodule:: torchspin

Reading and writing spectrometer files, unit conversions between field,
frequency and energy, and the nuclear isotope table.

Data files
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   load_cw
   CWData
   eprload
   eprload_info
   save_easyspin
   load_easyspin
   eprsave
   eprsave_info

Units and resonance conditions
------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   eprconvert
   unitconvert
   mhz2mt
   mt2mhz
   larmorfrq

Nuclear data
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   nucspin
   nucgval
   nucabund
   nucqmom
