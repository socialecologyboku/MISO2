MISO2: Material Inputs, Stocks, and Outputs
===========================================

.. raw:: html

   <style>
     .hero-buttons { display: flex; flex-wrap: wrap; gap: 12px; margin: 24px 0 20px 0; }
     .btn { display: inline-block; padding: 10px 20px; border-radius: 6px;
            background-color: #f0f0f0; color: #333 !important;
            text-decoration: none !important; font-weight: 600;
            border: 1px solid #d0d0d0; }
     .btn:hover { background-color: #e0e0e0; }
     .btn-primary { background-color: #278420; color: #fff !important; border-color: #278420; }
     .btn-primary:hover { background-color: #1e6a18; }
     .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
                  gap: 16px; margin: 24px 0; }
     .stat-card { border: 1px solid #dcdcdc; border-radius: 8px; padding: 18px 12px;
                  text-align: center; background: #fafafa; }
     .stat-value { font-size: 2em; font-weight: 700; color: #278420; line-height: 1.2; }
     .stat-label { color: #555; margin-top: 6px; }
   </style>

How much material is stored in buildings, infrastructure and machinery in every country
of the world, and when will it become future waste and secondary resources?

.. raw:: html

   <div class="hero-buttons">
     <a class="btn btn-primary" href="https://zenodo.org/records/12794253">Download the data (Zenodo)</a>
     <a class="btn" href="https://onlinelibrary.wiley.com/doi/10.1111/jiec.13575">Read the paper</a>
     <a class="btn" href="database/database.html">Explore the MISO2 database</a>
   </div>

**MISO2** (Material Inputs, Stocks, and Outputs) is a biophysical model of country-level
material cycles and the dynamics of material stock accumulation and waste releases.
Material cycles are represented via 14 processes, covering extraction, processing,
trade, construction, the use phase, as well as waste collection and recycling. The
derived database traces 23 raw materials through 14 supply chain stages for 177
countries from 1900 to present. It is fully consistent with economy-wide material
flow accounting and peer-reviewed in the open-access *Journal of Industrial Ecology*
`(Wiedenhofer et al. 2024) <https://onlinelibrary.wiley.com/doi/10.1111/jiec.13575>`_.

.. image:: figures/Fig_3.svg
   :width: 100%
   :alt: Figure 1: Global material stocks by end use and material

Coverage at a glance
--------------------

.. raw:: html

   <div class="stat-grid">
     <div class="stat-card"><div class="stat-value">23</div><div class="stat-label">raw materials</div></div>
     <div class="stat-card"><div class="stat-value">20</div><div class="stat-label">stock-building materials</div></div>
     <div class="stat-card"><div class="stat-value">177</div><div class="stat-label">countries</div></div>
     <div class="stat-card"><div class="stat-value">1900&ndash;present</div><div class="stat-label">time period (spin-up from 1820)</div></div>
   </div>

* Economy-wide system boundaries consistent with material flow accounting standards
* Full supply chain: extraction, processing, manufacturing, use, in-use stocks, end-of-life and waste
* Open and citable: data on Zenodo, model code under GPL-3.0

What you can do with MISO2
--------------------------

* Economy-wide material flow and stock-flow analysis for any country or world region
* Quantify in-use stocks and their future end-of-life flows as secondary resource potentials
* Assess circular-economy strategies, material efficiency and demand-side mitigation options
* Link material stocks and flows to carbon emissions and climate transition pathways

Researchers who want to go deeper can `run the MISO2 model
themselves <setup/setup.html>`_; the setup guides and example notebooks in the technical
documentation walk through configuration, execution and working with the results.

Access the data
---------------

The country-level application of the MISO2 model is published as the
**MAT_STOCKS database version 1.0** on `Zenodo <https://zenodo.org/records/12794253>`_.
The model source code, setup guides and API reference are documented in this repository.

Collaborate with us
--------------------

MISO2 is under active development, with regular database updates and extensions of the
model in progress. We welcome collaborations on data harmonization, regional and
sectoral extensions, and scenario applications. For domain-related questions and
collaborations, please contact dominik.wiedenhofer@boku.ac.at.

How to cite
-----------

If you use MISO2 or the MISO2 database in your research, please cite:

Wiedenhofer, D., Streeck, J., Wieland, H., Grammer, B., Baumgart, A., Plank, B., Helbig,
C., Pauliuk, S., Haberl, H., & Krausmann, F. (2024). From extraction to end-uses and waste
management: Modeling economy-wide material cycles and stock dynamics around the world.
*Journal of Industrial Ecology*, 1-17. `[DOI: 10.1111/jiec.13575] <https://onlinelibrary.wiley.com/doi/10.1111/jiec.13575>`_

Team
----

The MISO2 model and database were developed by a collaborative team at BOKU University:

* Dominik Wiedenhofer
* Jan Streeck
* Benedikt Grammer
* Hanspeter Wieland

For technical questions and bug reports, please `open a GitHub issue <https://github.com/socialecologyboku/MISO2/issues>`_
or contact benedikt.grammer@boku.ac.at.

License
-------

The MISO2 model code is released under the GNU GPL-3.0 License.

Acknowledgments
----------------

This work was supported by the European Research Council (ERC) under the European Union's
Horizon 2020 research and innovation programme (MAT_STOCKS, grant agreement No 741950),
and the European Union's Horizon Europe programme (CircEUlar, grant agreement No
101056810). Funded by the European Union. Views and opinions expressed are however those
of the author(s) only and do not necessarily reflect those of the European Union or
granting authorities.

.. image:: figures/EU_flag.jpg
   :width: 25%

.. image:: figures/BOKU_Hauptlogo_RGB.png
   :width: 35%

Site navigation
---------------

.. toctree::
   :maxdepth: 2
   :caption: For data users

   MISO2 Database <database/database>
   About MISO2 <background/about>

.. toctree::
   :maxdepth: 2
   :caption: Technical documentation

   Setup <setup/setup>
   Example notebooks <usage/usage>
   API Reference <modules/API_reference>
