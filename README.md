# ProFSea <img width="100" alt="logo" src="https://github.com/user-attachments/assets/cba78630-9965-4b66-8be1-065ae975229e" />

[![DOI](https://zenodo.org/badge/713453340.svg)](https://zenodo.org/doi/10.5281/zenodo.10255467) [![tests](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/pytest.yml?branch=profsea-v3&label=Tests&logo=github&logoColor=white)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/pytest.yml) [![lint](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/ruff.yml?branch=profsea-v3&label=Linting)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/ruff.yml) [![docs](https://img.shields.io/github/actions/workflow/status/MetOffice/ProFSea-tool/deploy-docs.yml?branch=profsea-v3&label=Documentation)](https://github.com/MetOffice/ProFSea-tool/actions/workflows/deploy-docs.yml) [![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&label=Code%20style)](https://github.com/astral-sh/ruff)

The Met Office Projecting Future Sea Level (ProFSea, pronouced “pro-fe-see”) tool is sea level rise simulator based on statistical emulations of physical modelling experiments and lines of evidence from the IPCC and across the literature. It's modular, easy to setup and self-contained - all you need is global mean surface temperature and ocean heat content or thermal expansion forcing anomalies, using any baseline period, start year and end year, and you're good to go.

We simulate sea level change contributions from:

- Antarctic Ice Sheet 🇦🇶
- Greenland Ice Sheet 🧊
- Glacier melt 🏔️
- Thermal expansion 🌡️
- Landwater storage ⛰️

ProFSea can calculate projections of both global mean sea level rise and spatially-resolved sea level change fields:

<p align="center">
  <img width="480" height="273" alt="output" src="https://github.com/user-attachments/assets/82122190-1566-4386-b558-da32b4bee7e7" />
</p>

All the data required to run the regionalisation module can be found here: [![DOI](https://doi.org/badge/10.5281/20427061.svg)](https://doi.org/10.5281/zenodo.20427061)

## Developments

Ongoing developments include:

- [x] 🛠️ Updates to sea level components based on the latest evidence in the literature
- [ ] 🛠️ Observational constraints to projection ensembles

## Documentation
ProFSea's documentation, including guidance on installation and use, can be found here: [ProFSea documentation](https://metoffice.github.io/ProFSea-tool/index.html) 

## UK Climate Projections 2018 (UKCP18) and UK Climate Information (UKCI)
ProFSea v3.0 includes the methodologies used to replicate the UKCP18 sea level projections, however there may be slight differences in the projections due to subsequent improvements in ProFSea's capability. If you wish to fully replicate the UKCP18 methodology, please refer to v1.0 and v2.0. The current version of this tool does not fully represent the methodologies being developed under UKCI. 

## Contributing to ProFSea
If you wish to contribute to ProFSea, please refer to the ProFSea Contributor License Agreement (CLA).

## Acknowledgements
This work has built on the original publication of ProFSea v1.0, which was supported by the UK Research & Innovation (UKRI) Strategic Priorities Fund UK Climate Resilience programme. The programme was co-delivered by the Met Office and NERC on behalf of UKRI partners AHRC, EPSRC and ESRC. Further development of the tool has been supported by the Met Office Hadley Centre Climate Programme, funded by DSIT.

## Licence
ProFSea is licensed under the BSD 3-Clause License.

If you have any queries about this tool please contact: enquiries@metoffice.gov.uk

<h5 align="center">
<img src="https://www.metoffice.gov.uk/binaries/content/gallery/metofficegovuk/images/about-us/website/mo_master_black_mono_for_light_backg_rbg.png" width="200" alt="Met Office"> <br>
&copy; British Crown Copyright 2023, Met Office <br> <br>
<a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/"><img alt="Open Government Licence logo" src="https://www.nationalarchives.gov.uk/images/infoman/ogl-symbol-41px-retina-black.png"></a> 
</h5>
