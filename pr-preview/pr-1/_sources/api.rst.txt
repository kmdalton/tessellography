API reference
=============

.. currentmodule:: tessellography

Symmetry
--------

.. autosummary::
   :toctree: generated
   :template: class.rst

   PlaneGroup
   GroupOps
   Op
   ReciprocalAsu
   WyckoffPosition
   RotationPoint
   ReflectionLine

.. autosummary::
   :toctree: generated

   find_planegroup_by_name
   find_planegroup_by_number
   find_planegroup_by_ops
   planegroup_table

Crystals
--------

.. autosummary::
   :toctree: generated
   :template: class.rst

   UnitCell
   Element
   Site
   Structure

.. autosummary::
   :toctree: generated

   read_structure
   write_structure

Structure factors and maps
--------------------------

.. autosummary::
   :toctree: generated
   :template: class.rst

   StructureFactorCalculator
   DensityCalculator
   ComplexAsuData
   FloatGrid
   ReciprocalComplexGrid

.. autosummary::
   :toctree: generated

   transform_f_phi_grid_to_map
   transform_map_to_f_phi

Plotting
--------

.. automodule:: tessellography.plot
   :no-members:

.. autosummary::
   :toctree: generated

   plot_cell
   plot_structure
   plot_symmetry_elements
   plot_wyckoff_position
   plot_map
   plot_wave
   wave
   plot_diffraction
