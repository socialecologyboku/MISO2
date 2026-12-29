About MISO2
===========

**MISO2** (Material Inputs, Stocks, and Outputs, version 2) is a biophysical model of
country-level material cycles and the dynamics of material stock accumulation and waste
releases. Material cycles are represented via 13 processes, covering extraction,
processing, trade, construction, the use phase, as well as waste collection and
recycling. The derived database traces 23 raw materials through 14 supply chain stages
for 177 countries from 1900 to the present model period.

Why stocks matter
-----------------

Most materials extracted today remain in use for decades, in buildings, infrastructure
and machinery. These in-use stocks are the physical backbone of economies, and they
determine two things that conventional material flow statistics cannot provide: when
today's construction and manufacturing will return as end-of-life flows, and how large
the future supply of secondary materials from recycling could be. MISO2 makes this
forward-looking dimension measurable, country by country and material by material.

A consistent, economy-wide framework
------------------------------------

MISO2 is fully consistent with the system boundaries and definitions of economy-wide
material flow accounting as established in the `Global Manual on Economy-Wide Material
Flow Accounting (UNEP, 2023) <https://wedocs.unep.org/items/7313e62e-d585-4021-8f8c-9742c887982b>`_,
which makes its results directly comparable with official material flow statistics.
The model builds on the open-source `ODYM framework <https://github.com/IndEcol/ODYM>`_
and is implemented in Python, with all source code available under GPL-3.0.

Quality and validation
----------------------

The model design and the global, country-level application are peer-reviewed in the
open-access *Journal of Industrial Ecology* `(Wiedenhofer et al. 2024) <https://onlinelibrary.wiley.com/doi/10.1111/jiec.13575>`_;
the supplementary information provides full technical detail. Ongoing development
includes regular data updates and uncertainty analysis.

The model in detail
-------------------

The following pages document the MISO2 software and its system definition for
technical users:

.. toctree::
   :maxdepth: 1

   software_architecture
   system_definition
   enduses
   data
   uncertainty_parametrisation
